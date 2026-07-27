# minilm/config.py


from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelConfig:
    """
    A complete specification of the model architecture.
    """
    # Core architecture
    vocab_size:    int   = 8192    # set by tokenizer after training
    context_len:   int   = 256     # max sequence length (context window)
    n_layers:      int   = 6       # transformer blocks
    n_heads:       int   = 8       # attention heads
    n_kv_heads:    int   = 8       # KV heads (< n_heads = GQA, = n_heads = MHA)
    d_model:       int   = 256     # embedding dimension
    d_ff:          int   = 1024    # feedforward hidden dimension (usually 4 * d_model)
    dropout:       float = 0.1
    bias:          bool  = False   # modern LLMs skip bias in linear layers

    # Positional encoding
    rope:          bool  = True    # use Rotary Position Embedding (modern standard)

    # Training
    batch_size:    int   = 32
    learning_rate: float = 3e-4
    weight_decay:  float = 0.1
    warmup_steps:  int   = 200
    max_steps:     int   = 5000
    grad_clip:     float = 1.0
    grad_accum:    int   = 4       # gradient accumulation steps

    # Logging
    eval_interval: int   = 250
    save_interval: int   = 1000
    log_interval:  int   = 50

    def n_params(self) -> int:
        """Estimate parameter count — useful for Chinchilla calculations."""
        # Token embedding
        emb = self.vocab_size * self.d_model
        # Attention: Q,K,V,O projections per layer
        attn = self.n_layers * (
            self.n_heads * (self.d_model // self.n_heads) * self.d_model * 2 +   # Q, O
            self.n_kv_heads * (self.d_model // self.n_heads) * self.d_model * 2  # K, V
        )
        # Feedforward: two linear layers per block
        ff = self.n_layers * (self.d_model * self.d_ff + self.d_ff * self.d_model)
        # Layer norms: two per layer + final
        ln = self.n_layers * 2 * self.d_model + self.d_model
        return emb + attn + ff + ln

    def __str__(self) -> str:
        return (f"ModelConfig(layers={self.n_layers}, heads={self.n_heads}, "
                f"d_model={self.d_model}, ~{self.n_params()/1e6:.1f}M params)")


# ── Three model sizes — the ones we'll train and compare ──

def small_config(**kwargs) -> ModelConfig:
    """~1M parameters — trains in minutes on CPU"""
    return ModelConfig(
        n_layers=4, n_heads=4, n_kv_heads=4,
        d_model=128, d_ff=512, context_len=128,
        max_steps=3000, **kwargs
    )

def medium_config(**kwargs) -> ModelConfig:
    """~10M parameters — the sweet spot for this project"""
    return ModelConfig(
        n_layers=6, n_heads=8, n_kv_heads=8,
        d_model=256, d_ff=1024, context_len=256,
        max_steps=10000, **kwargs
    )

def large_config(**kwargs) -> ModelConfig:
    """~85M parameters — needs a GPU, shows scaling clearly"""
    return ModelConfig(
        n_layers=12, n_heads=12, n_kv_heads=4,   # GQA: 4 KV heads, 12 Q heads
        d_model=768, d_ff=3072, context_len=512,
        max_steps=20000, **kwargs
    )

# Ablation configs — same as medium but with one thing changed
def medium_no_rope(**kwargs) -> ModelConfig:
    """Medium without RoPE — uses learned positional embeddings instead"""
    return ModelConfig(
        n_layers=6, n_heads=8, n_kv_heads=8,
        d_model=256, d_ff=1024, context_len=256,
        rope=False, max_steps=10000, **kwargs
    )

def medium_gqa(**kwargs) -> ModelConfig:
    """Medium with Grouped Query Attention (2 KV heads)"""
    return ModelConfig(
        n_layers=6, n_heads=8, n_kv_heads=2,   # 4 Q heads share each KV head
        d_model=256, d_ff=1024, context_len=256,
        max_steps=10000, **kwargs
    )
