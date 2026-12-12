import math
import os
import time
import torch
import torch.nn as nn
from dataclasses import asdict
from data.dataset import TextDataset
from model.gpt import GPT


class GPTTrainer:
    def __init__(
        self,
        model: GPT,
        dataset: TextDataset,
        batch_size: int = 32,
        max_iters: int = 2500,
        eval_interval: int = 250,
        eval_iters: int = 25,
        max_lr: float = 3e-4,
        min_lr: float = 3e-5,
        warmup_iters: int = 100,
        weight_decay: float = 1e-2,
        checkpoint_path: str = "checkpoints/gpt_v1.pt",
        device: str = "cpu",
    ):
        self.model = model.to(device)
        self.dataset = dataset
        self.batch_size = batch_size
        self.max_iters = max_iters
        self.eval_interval = eval_interval
        self.eval_iters = eval_iters
        self.max_lr = max_lr
        self.min_lr = min_lr
        self.warmup_iters = warmup_iters
        self.checkpoint_path = checkpoint_path
        self.device = device

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=max_lr, weight_decay=weight_decay
        )
        self.history = {"step": [], "train_loss": [], "val_loss": [], "lr": []}

    def _get_lr(self, step: int) -> float:
        """Linear warmup followed by cosine annealing decay."""
        if step < self.warmup_iters:
            return self.max_lr * (step + 1) / self.warmup_iters
        if step >= self.max_iters:
            return self.min_lr
        decay_ratio = (step - self.warmup_iters) / (self.max_iters - self.warmup_iters)
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return self.min_lr + coeff * (self.max_lr - self.min_lr)

    @torch.no_grad()
    def estimate_loss(self) -> dict[str, float]:
        """Evaluate mean train and validation loss without dropout or gradient tracking."""
        out = {}
        self.model.eval()
        for split in ("train", "val"):
            losses = torch.zeros(self.eval_iters)
            for k in range(self.eval_iters):
                x, y = self.dataset.get_batch(split, batch_size=self.batch_size)
                x, y = x.to(self.device), y.to(self.device)
                _, loss = self.model(x, y)
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        self.model.train()
        return out

    def save_checkpoint(self, step: int, val_loss: float):
        os.makedirs(os.path.dirname(self.checkpoint_path), exist_ok=True)
        torch.save(
            {
                "step": step,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "config": asdict(self.model.config),
                "val_loss": val_loss,
                "history": self.history,
            },
            self.checkpoint_path,
        )

    def train(self) -> dict:
        best_val_loss = float("inf")
        start_time = time.time()

        print(f"Starting training on {self.device.upper()} for {self.max_iters} steps...")
        for step in range(self.max_iters + 1):
            # 1. Update learning rate for current step
            lr = self._get_lr(step)
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = lr

            # 2. Periodic evaluation & best-checkpoint saving
            if step % self.eval_interval == 0 or step == self.max_iters:
                losses = self.estimate_loss()
                elapsed = time.time() - start_time
                self.history["step"].append(step)
                self.history["train_loss"].append(losses["train"])
                self.history["val_loss"].append(losses["val"])
                self.history["lr"].append(lr)

                saved_tag = ""
                if losses["val"] < best_val_loss:
                    best_val_loss = losses["val"]
                    self.save_checkpoint(step, best_val_loss)
                    saved_tag = " [saved best]"

                print(
                    f"Step {step:4d}/{self.max_iters} | "
                    f"Train Loss: {losses['train']:.4f} | "
                    f"Val Loss: {losses['val']:.4f} | "
                    f"LR: {lr:.2e} | "
                    f"Time: {elapsed:.1f}s{saved_tag}"
                )

            if step == self.max_iters:
                break

            # 3. Forward -> Backward -> Clip -> Optimizer Step
            xb, yb = self.dataset.get_batch("train", batch_size=self.batch_size)
            xb, yb = xb.to(self.device), yb.to(self.device)

            _, loss = self.model(xb, yb)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

        print(f"\nTraining complete! Best validation loss: {best_val_loss:.4f}")
        return self.history