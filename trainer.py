# minilm/trainer.py
"""
Production-quality training loop with everything a real LLM
Training run uses:
- Gradient accumulation (simulates larger batch size)
- Mixed precision training (2x faster on GPU)
- Cosine LR schedule with warmup
- Gradient clipping
- Checkpoint saving and resuming
- Evaluation on held-out validation set
"""

import os
import time
import math
import json
from typing import Optional

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast

from .model import MiniLM
from .config import ModelConfig


class Trainer:
    def __init__(
        self,
        model: MiniLM,
        config: ModelConfig,
        train_data: torch.Tensor,
        val_data: torch.Tensor,
        save_dir: str = "checkpoints"
    ):
        self.model  = model
        self.config = config
        self.train_data = train_data
        self.val_data   = val_data
        self.save_dir   = save_dir
        os.makedirs(save_dir, exist_ok=True)

        # Detect device
        self.device = (
            'cuda' if torch.cuda.is_available()
            else 'mps' if torch.backends.mps.is_available()
            else 'cpu'
        )
        self.model = self.model.to(self.device)
        print(f"Training on: {self.device}")
        print(f"Model: {self.model}")
        print(f"Parameters: {self.model.n_params()/1e6:.2f}M")

        # AdamW with decoupled weight decay
        self.optimizer = self._build_optimizer()

        # Mixed precision scaler (only meaningful on CUDA)
        self.scaler = GradScaler(enabled=(self.device == 'cuda'))

        # Training state
        self.step = 0
        self.best_val_loss = float('inf')
        self.train_losses  = []
        self.val_losses    = []
        self.lr_history    = []

    def _build_optimizer(self) -> torch.optim.Optimizer:
        """
        AdamW with weight decay applied only to weights (not biases
        or LayerNorm parameters)
        """
        decay_params    = []
        no_decay_params = []

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if param.dim() >= 2:   # weight matrices
                decay_params.append(param)
            else:                  # biases, layer norm, embeddings
                no_decay_params.append(param)

        return torch.optim.AdamW([
            {'params': decay_params,    'weight_decay': self.config.weight_decay},
            {'params': no_decay_params, 'weight_decay': 0.0}
        ], lr=self.config.learning_rate, betas=(0.9, 0.95), eps=1e-8)

    def _cosine_lr(self, step: int) -> float:
        """
        Cosine decay with linear warmup.
        Returns the LR multiplier (0.0 → 1.0 → ~0.1).
        """
        if step < self.config.warmup_steps:
            return step / max(1, self.config.warmup_steps)
        progress = (step - self.config.warmup_steps) / max(
            1, self.config.max_steps - self.config.warmup_steps
        )
        # Cosine decay to 10% of peak LR
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    def _get_batch(self, split: str) -> tuple:
        """
        Sample a random batch of (input, target) sequences.
        Each target is the input shifted by one position —
        next token prediction.
        """
        data = self.train_data if split == 'train' else self.val_data
        # Random start positions for each sequence in the batch
        ix = torch.randint(
            len(data) - self.config.context_len - 1,
            (self.config.batch_size,)
        )
        x = torch.stack([data[i:i + self.config.context_len] for i in ix])
        y = torch.stack([data[i+1:i + self.config.context_len + 1] for i in ix])
        return x.to(self.device), y.to(self.device)

    @torch.no_grad()
    def evaluate(self, n_batches: int = 20) -> float:
        """
        Evaluate validation loss.
        Called periodically during training to track generalization.
        """
        self.model.eval()
        total_loss = 0.0
        for _ in range(n_batches):
            x, y = self._get_batch('val')
            with autocast(enabled=(self.device == 'cuda')):
                _, loss, _ = self.model(x, y)
            total_loss += loss.item()
        self.model.train()
        return total_loss / n_batches

    def train(self) -> dict:
        """
        The main training loop. Returns a dictionary of all
        logged metrics for later analysis.
        """
        self.model.train()
        t0 = time.time()

        # Gradient accumulation: accumulate over N micro-steps
        # then take one optimizer step — simulates N× larger batch
        accumulation_loss = 0.0

        print(f"\nStarting training for {self.config.max_steps} steps...")

        while self.step < self.config.max_steps:
            # Update learning rate via cosine schedule
            lr_scale = self._cosine_lr(self.step)
            for group in self.optimizer.param_groups:
                group['lr'] = self.config.learning_rate * lr_scale
            self.lr_history.append(self.config.learning_rate * lr_scale)

            # Gradient accumulation loop
            self.optimizer.zero_grad(set_to_none=True)

            for micro_step in range(self.config.grad_accum):
                x, y = self._get_batch('train')

                with autocast(enabled=(self.device == 'cuda')):
                    _, loss, _ = self.model(x, y)
                    # Scale loss for accumulation
                    loss = loss / self.config.grad_accum

                self.scaler.scale(loss).backward()
                accumulation_loss += loss.item()

            # Gradient clipping — prevents exploding gradients
            self.scaler.unscale_(self.optimizer)
            grad_norm = nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.grad_clip
            )

            self.scaler.step(self.optimizer)
            self.scaler.update()

            train_loss = accumulation_loss
            accumulation_loss = 0.0
            self.train_losses.append(train_loss)
            self.step += 1

            # Logging
            if self.step % self.config.log_interval == 0:
                elapsed = time.time() - t0
                print(f"Step {self.step:6d}/{self.config.max_steps} | "
                      f"Loss: {train_loss:.4f} | "
                      f"LR: {lr_scale * self.config.learning_rate:.2e} | "
                      f"GradNorm: {grad_norm:.3f} | "
                      f"Time: {elapsed:.1f}s")

            # Evaluation on validation set
            if self.step % self.config.eval_interval == 0:
                val_loss = self.evaluate()
                self.val_losses.append((self.step, val_loss))

                # Perplexity = e^loss — the standard LM metric
                perplexity = math.exp(val_loss)
                print(f"  → Val Loss: {val_loss:.4f} | "
                      f"Perplexity: {perplexity:.2f}")

                # Save best model
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self._save_checkpoint('best')

            # Regular checkpointing
            if self.step % self.config.save_interval == 0:
                self._save_checkpoint(f'step_{self.step}')

        print(f"\nTraining complete. Best val loss: {self.best_val_loss:.4f}")
        return self._training_summary()

    def _save_checkpoint(self, name: str) -> None:
        path = os.path.join(self.save_dir, f'{name}.pt')
        torch.save({
            'step': self.step,
            'model_state': self.model.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'config': self.config,
            'best_val_loss': self.best_val_loss,
        }, path)

    def _training_summary(self) -> dict:
        return {
            'final_train_loss': self.train_losses[-1],
            'best_val_loss': self.best_val_loss,
            'best_perplexity': math.exp(self.best_val_loss),
            'total_steps': self.step,
            'n_params': self.model.n_params(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'lr_history': self.lr_history,
        }
