# minilm/model.py
"""
GPT-style transformer language model, built from scratch.

Architecture choices made here mirror what modern LLMs use:
- RoPE (Rotary Position Embedding) instead of learned positions
- Pre-norm (LayerNorm before attention, not after)
- SwiGLU activation in FFN
- Grouped Query Attention support (GQA)
- No bias in linear layers (modern standard)

Every choice is an ablation target — we'll experimentally
measure whether each one actually helps.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from .config import ModelConfig


# ─────────────────────────────────────────────
# ROTARY POSITION EMBEDDING (RoPE)
# ─────────────────────────────────────────────

class RotaryEmbedding(nn.Module):
    """
    RoPE encodes position by ROTATING the query and key vectors,
    rather than adding learned position vectors.

    Why is can be better than learned positional embeddings?
    1. Generalizes better to longer sequences than seen in training
    2. The relative position between two tokens is encoded directly
       in their dot product — mathematically elegant
    3. Used by LLaMA, Mistral, Claude, GPT-NeoX — the modern standard

    The math: for each pair of dimensions (i, i+1) in the head,
    rotate the vector by angle (position * theta^(-2i/d_head)).
    Different dimension pairs rotate at different frequencies —
    low dimensions capture long-range position, high dimensions
    capture short-range.
    """
    def __init__(self, head_dim: int, max_seq_len: int = 2048, theta: float = 10000.0):
        super().__init__()
        self.head_dim = head_dim

        # Precompute the rotation angles for every position
        # freqs[i] = theta^(-2i/head_dim) — determines rotation speed
        inv_freqs = 1.0 / (theta ** (
            torch.arange(0, head_dim, 2).float() / head_dim
        ))
        self.register_buffer('inv_freqs', inv_freqs)

        # Precompute cos and sin tables for every position up to max_seq_len
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freqs)          # (max_len, head_dim/2)
        emb = torch.cat([freqs, freqs], dim=-1)    # (max_len, head_dim)
        self.register_buffer('cos_table', emb.cos())
        self.register_buffer('sin_table', emb.sin())

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        """Rotate vectors by 90 degrees in pairs of dimensions."""
        x1 = x[..., :x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2:]
        return torch.cat([-x2, x1], dim=-1)

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, seq_len: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Applting rotary position embedding to query and key tensors.
        q, k: shape (batch, n_heads, seq_len, head_dim)
        """
        cos = self.cos_table[:seq_len].unsqueeze(0).unsqueeze(0)
        sin = self.sin_table[:seq_len].unsqueeze(0).unsqueeze(0)

        # Apply rotation: x_rot = x * cos + rotate_half(x) * sin
        q_rot = q * cos + self._rotate_half(q) * sin
        k_rot = k * cos + self._rotate_half(k) * sin

        return q_rot, k_rot


# ─────────────────────────────────────────────
# GROUPED QUERY ATTENTION
# ─────────────────────────────────────────────

class GroupedQueryAttention(nn.Module):
    """
    Attention with optional Grouped Query Attention (GQA).

    When n_kv_heads == n_heads: standard Multi-Head Attention
    When n_kv_heads == 1:       Multi-Query Attention (MQA)
    When 1 < n_kv_heads < n_heads: Grouped Query Attention (GQA)

    GQA is the architecture choice in LLaMA-2/3 and Mistral —
    reduces KV cache size by sharing K,V across groups of Q heads,
    with minimal quality loss relative to full MHA.
    """
    def __init__(self, config: ModelConfig):
        super().__init__()
        assert config.d_model % config.n_heads == 0, \
            "d_model must be divisible by n_heads"
        assert config.n_heads % config.n_kv_heads == 0, \
            "n_heads must be divisible by n_kv_heads"

        self.n_heads    = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.n_groups   = config.n_heads // config.n_kv_heads
        self.head_dim   = config.d_model // config.n_heads
        self.d_model    = config.d_model

        # Query projection: full size
        self.W_q = nn.Linear(config.d_model,
                              config.n_heads * self.head_dim,
                              bias=config.bias)
        # Key/Value projections: smaller (fewer KV heads)
        self.W_k = nn.Linear(config.d_model,
                              config.n_kv_heads * self.head_dim,
                              bias=config.bias)
        self.W_v = nn.Linear(config.d_model,
                              config.n_kv_heads * self.head_dim,
                              bias=config.bias)
        # Output projection: full size
        self.W_o = nn.Linear(config.d_model, config.d_model, bias=config.bias)

        self.dropout = nn.Dropout(config.dropout)

        # RoPE or learned positional embedding
        if config.rope:
            self.rope = RotaryEmbedding(self.head_dim, config.context_len)
        else:
            self.rope = None
            # Learned position embedding alternative
            self.pos_embed = nn.Embedding(config.context_len, config.d_model)

        # Causal mask — prevents attending to future tokens
        # Registered as a buffer so it moves to GPU with .to(device)
        causal_mask = torch.tril(
            torch.ones(config.context_len, config.context_len)
        ).view(1, 1, config.context_len, config.context_len)
        self.register_buffer('causal_mask', causal_mask)

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        x: (batch, seq_len, d_model)
        return_attention: if True, return attention weights for visualization
        """
        B, T, C = x.shape

        # Project to queries, keys, values
        q = self.W_q(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.W_k(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.W_v(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        # q: (B, n_heads, T, head_dim)
        # k: (B, n_kv_heads, T, head_dim)  ← smaller if GQA

        # Apply RoPE to queries and keys
        if self.rope is not None:
            q, k = self.rope(q, k, seq_len=T)

        # Expand K,V across Q groups so dimensions align for matmul
        if self.n_groups > 1:
            k = k.repeat_interleave(self.n_groups, dim=1)
            v = v.repeat_interleave(self.n_groups, dim=1)

        # Scaled dot-product attention
        scale = math.sqrt(self.head_dim)
        scores = (q @ k.transpose(-2, -1)) / scale   # (B, n_heads, T, T)

        # Apply causal mask — set future positions to -inf
        scores = scores.masked_fill(
            self.causal_mask[:, :, :T, :T] == 0, float('-inf')
        )

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights_for_viz = attn_weights.detach() if return_attention else None
        attn_weights = self.dropout(attn_weights)

        # Weighted sum of values
        out = attn_weights @ v        # (B, n_heads, T, head_dim)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.W_o(out)

        return out, attn_weights_for_viz


# ─────────────────────────────────────────────
# FEEDFORWARD BLOCK WITH SWIGLU
# ─────────────────────────────────────────────

class FeedForward(nn.Module):
    """
    Two-layer feedforward network with SwiGLU activation.

    SwiGLU = Swish(xW_gate) * xW_up — a gated activation
    that's been shown to outperform GELU/ReLU in transformers.
    Used in LLaMA, PaLM, and many modern LLMs.

    We'll ablate this: train one model with SwiGLU and one
    with standard GELU to measure the actual difference.
    """
    def __init__(self, config: ModelConfig):
        super().__init__()
        # SwiGLU uses three projections instead of two,
        # but the hidden dimension is adjusted so total params
        # stay comparable to a standard 4*d_model FFN
        hidden = int(config.d_ff * 2 / 3)

        self.W_up   = nn.Linear(config.d_model, hidden, bias=config.bias)
        self.W_gate = nn.Linear(config.d_model, hidden, bias=config.bias)
        self.W_down = nn.Linear(hidden, config.d_model, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SwiGLU: silu(gate) * up
        return self.dropout(
            self.W_down(F.silu(self.W_gate(x)) * self.W_up(x))
        )


# ─────────────────────────────────────────────
# TRANSFORMER BLOCK
# ─────────────────────────────────────────────

class TransformerBlock(nn.Module):
    """
    One transformer block: Attention + FFN, both with pre-norm.

    Pre-norm (LayerNorm BEFORE attention) vs Post-norm (AFTER):
    Pre-norm is more stable during training, especially at large
    scale — this is why all modern LLMs use it.
    We'll ablate this too.
    """
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.d_model)
        self.attn  = GroupedQueryAttention(config)
        self.norm2 = nn.LayerNorm(config.d_model)
        self.ff    = FeedForward(config)

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # Pre-norm attention with residual connection
        attn_out, attn_weights = self.attn(self.norm1(x), return_attention)
        x = x + attn_out

        # Pre-norm feedforward with residual connection
        x = x + self.ff(self.norm2(x))

        return x, attn_weights


# ─────────────────────────────────────────────
# FULL GPT MODEL
# ─────────────────────────────────────────────

class MiniLM(nn.Module):
    """
    Complete GPT-style language model.

    Input:  integer token IDs, shape (batch, seq_len)
    Output: logits over vocabulary, shape (batch, seq_len, vocab_size)

    The model learns to predict the next token at every position
    simultaneously during training — this is why transformers are
    so efficient to train (seq_len independent predictions per pass).
    """
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        self.token_embed  = nn.Embedding(config.vocab_size, config.d_model)
        self.drop         = nn.Dropout(config.dropout)
        self.blocks       = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )
        self.final_norm   = nn.LayerNorm(config.d_model)
        self.lm_head      = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying: share weights between token embedding and LM head
        # This is a standard trick that reduces parameters and often
        # improves performance — the model learns that the output
        # distribution should live in the same space as the input embeddings
        self.lm_head.weight = self.token_embed.weight

        # Initialize weights properly
        self.apply(self._init_weights)

        # Special scaled init for residual projections
        # (from the GPT-2 paper) — prevents explosion at large depth
        for name, param in self.named_parameters():
            if name.endswith('W_o.weight') or name.endswith('W_down.weight'):
                nn.init.normal_(param, mean=0.0,
                                 std=0.02 / math.sqrt(2 * config.n_layers))

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        token_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        token_ids: (batch, seq_len) — input token IDs
        targets:   (batch, seq_len) — target token IDs (for training)
        return_attention: collect attention weights for all layers

        Returns: (logits, loss, all_attention_weights)
        """
        B, T = token_ids.shape
        assert T <= self.config.context_len, \
            f"Sequence length {T} exceeds context window {self.config.context_len}"

        # Embed tokens
        x = self.drop(self.token_embed(token_ids))   # (B, T, d_model)

        # Pass through all transformer blocks
        all_attn_weights = [] if return_attention else None
        for block in self.blocks:
            x, attn_weights = block(x, return_attention)
            if return_attention:
                all_attn_weights.append(attn_weights)

        x = self.final_norm(x)
        logits = self.lm_head(x)   # (B, T, vocab_size)

        # Compute loss if targets are provided (training mode)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.config.vocab_size),
                targets.view(-1),
                ignore_index=-1   # -1 is our padding/ignore label
            )

        return logits, loss, all_attn_weights

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 0.8,
        top_k: int = 40,
    ) -> torch.Tensor:
        """
        Autoregressive text generation with temperature and top-k sampling.

        temperature: controls randomness (1.0 = unchanged, <1.0 = more focused,
                     >1.0 = more random) — we apply it by dividing logits
        top_k: only sample from the top_k most likely tokens at each step —
               prevents the model from generating very unlikely tokens
        """
        self.eval()
        ids = prompt_ids.clone()

        for _ in range(max_new_tokens):
            # Truncate to context window if needed
            ids_ctx = ids[:, -self.config.context_len:]

            logits, _, _ = self.forward(ids_ctx)
            next_logits = logits[:, -1, :]   # only care about last position

            # Apply temperature
            next_logits = next_logits / temperature

            # Apply top-k filtering: zero out all but top_k logits
            if top_k > 0:
                values, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                threshold = values[:, -1].unsqueeze(-1)
                next_logits = next_logits.masked_fill(next_logits < threshold, float('-inf'))

            # Sample from the resulting distribution
            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            ids = torch.cat([ids, next_token], dim=1)

            # Stop if EOS token generated
            if next_token.item() == 3:   # EOS token ID
                break

        return ids

    def n_params(self, exclude_embedding: bool = False) -> int:
        """Count trainable parameters."""
        params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        if exclude_embedding:
            params -= self.token_embed.weight.numel()
        return params

    def __repr__(self) -> str:
        return (f"MiniLM({self.config.n_layers} layers, "
                f"{self.config.n_heads} heads, "
                f"d_model={self.config.d_model}, "
                f"~{self.n_params()/1e6:.1f}M params)")
