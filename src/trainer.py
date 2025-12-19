import os
import json
import logging
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Optional, List, Dict, Any
from pathlib import Path
from datetime import datetime

from diffusion import Diffusion


def get_logger(name: str, log_file: Optional[Path] = None) -> logging.Logger:
    """Create and configure a logger."""
    logger = logging.getLogger(name)
    
    # Avoid adding handlers multiple times
    if logger.handlers:
        return logger
    
    logger.setLevel(logging.DEBUG)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_format = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)
    
    # File handler (if log file specified)
    if log_file is not None:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)
        file_format = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)
    
    return logger


class TrainingConfig:
    """Configuration for training."""
    
    def __init__(
        self,
        num_epochs: int = 100,
        learning_rate: float = 1e-4,
        batch_size: int = 32,
        log_every: int = 100,
        sample_every: int = 1000,
        save_every: int = 5000,
        num_samples: int = 8,
        sample_seq_len: int = 64,
        sample_steps: List[int] = None,
        output_dir: str = "outputs",
        gradient_clip: Optional[float] = 1.0,
    ):
        self.num_epochs = num_epochs
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.log_every = log_every
        self.sample_every = sample_every
        self.save_every = save_every
        self.num_samples = num_samples
        self.sample_seq_len = sample_seq_len
        self.sample_steps = sample_steps or [10, 50, 100, 200]
        self.output_dir = output_dir
        self.gradient_clip = gradient_clip


class Trainer:
    """
    Trainer for discrete diffusion models.
    
    Handles training loop, logging, sampling, and checkpointing.
    """
    
    def __init__(
        self,
        model: nn.Module,
        diffusion: Diffusion,
        train_dataset,
        config: Optional[TrainingConfig] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        device: Optional[torch.device] = None,
    ):
        self.config = config or TrainingConfig()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.model = model.to(self.device)
        self.diffusion = diffusion
        
        # Setup output directories
        self.output_dir = Path(self.config.output_dir)
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.samples_dir = self.output_dir / "samples"
        self.logs_dir = self.output_dir / "logs"
        
        for dir_path in [self.checkpoint_dir, self.samples_dir, self.logs_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # Setup logger
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = self.logs_dir / f"train_{timestamp}.log"
        self.metrics_file = self.logs_dir / f"metrics_{timestamp}.jsonl"
        self.logger = get_logger("trainer", self.log_file)
        
        # Setup data loader
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=True,
            drop_last=True,
        )
        
        # Setup optimizer
        self.optimizer = optimizer or torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            betas=(0.9, 0.999),
            weight_decay=0.01,
        )
        self.scheduler = scheduler
        
        # Training state
        self.global_step = 0
        self.current_epoch = 0
        self.train_losses: List[Dict[str, Any]] = []
    
    def _log_metrics(self, data: Dict[str, Any]):
        """Log metrics to JSONL file."""
        data["timestamp"] = datetime.now().isoformat()
        with open(self.metrics_file, "a") as f:
            f.write(json.dumps(data) + "\n")
    
    def _train_step(self, batch) -> float:
        """Execute a single training step."""
        self.model.train()
        
        # Handle different batch formats
        if isinstance(batch, (list, tuple)):
            x = batch[0]
        else:
            x = batch
        
        x = x.to(self.device)
        self.optimizer.zero_grad()
        
        loss = self.diffusion.train_loss(self.model, x)
        loss.backward()
        
        # Gradient clipping
        if self.config.gradient_clip is not None:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), 
                self.config.gradient_clip
            )
        
        self.optimizer.step()
        
        if self.scheduler is not None:
            self.scheduler.step()
        
        return loss.item()
    
    @torch.inference_mode()
    def generate_samples(self, step: int) -> Dict[int, torch.Tensor]:
        """
        Generate samples with different numbers of diffusion steps.
        
        Returns:
            Dictionary mapping num_steps -> generated samples
        """
        self.model.eval()
        samples = {}
        
        for num_steps in self.config.sample_steps:
            sample = self.diffusion.p_sample_loop(
                num_steps=num_steps,
                num_tokens=self.config.sample_seq_len,
                model=self.model,
                batch_size=self.config.num_samples,
            )
            samples[num_steps] = sample
        
        return samples
    
    def _save_samples(self, samples: Dict[int, torch.Tensor], step: int):
        """Save generated samples to file."""
        sample_data = {
            "step": step,
            "samples": {}
        }
        
        for num_steps, sample_tensor in samples.items():
            sample_data["samples"][num_steps] = sample_tensor.cpu().tolist()
        
        sample_file = self.samples_dir / f"samples_step_{step:08d}.json"
        with open(sample_file, "w") as f:
            json.dump(sample_data, f, indent=2)
        
        # Also save as torch tensor for easy loading
        torch_file = self.samples_dir / f"samples_step_{step:08d}.pt"
        torch.save({k: v.cpu() for k, v in samples.items()}, torch_file)
        
        return sample_file
    
    def save_checkpoint(self, step: int, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            "step": step,
            "epoch": self.current_epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config": vars(self.config),
        }
        
        if self.scheduler is not None:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()
        
        # Save regular checkpoint
        checkpoint_path = self.checkpoint_dir / f"checkpoint_step_{step:08d}.pt"
        torch.save(checkpoint, checkpoint_path)
        
        # Always save latest
        latest_path = self.checkpoint_dir / "checkpoint_latest.pt"
        torch.save(checkpoint, latest_path)
        
        if is_best:
            best_path = self.checkpoint_dir / "checkpoint_best.pt"
            torch.save(checkpoint, best_path)
        
        return checkpoint_path
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.global_step = checkpoint["step"]
        self.current_epoch = checkpoint["epoch"]
        
        if self.scheduler is not None and "scheduler_state_dict" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        
        self.logger.info(f"Loaded checkpoint from step {self.global_step}")
    
    def train(self):
        """Run the full training loop."""
        num_params = sum(p.numel() for p in self.model.parameters())
        
        self.logger.info("=" * 60)
        self.logger.info("Starting training")
        self.logger.info("=" * 60)
        self.logger.info(f"Device: {self.device}")
        self.logger.info(f"Model parameters: {num_params:,}")
        self.logger.info(f"Output directory: {self.output_dir}")
        self.logger.info(f"Batch size: {self.config.batch_size}")
        self.logger.info(f"Learning rate: {self.config.learning_rate}")
        self.logger.info(f"Num epochs: {self.config.num_epochs}")
        self.logger.info("=" * 60)
        
        running_loss = 0.0
        loss_count = 0
        
        for epoch in range(self.config.num_epochs):
            self.current_epoch = epoch
            
            for batch in self.train_loader:
                self.global_step += 1
                
                # Training step
                loss = self._train_step(batch)
                running_loss += loss
                loss_count += 1
                
                # Logging
                if self.global_step % self.config.log_every == 0:
                    avg_loss = running_loss / loss_count
                    lr = self.optimizer.param_groups[0]["lr"]
                    
                    # Log to metrics file
                    self._log_metrics({
                        "step": self.global_step,
                        "epoch": epoch,
                        "loss": avg_loss,
                        "lr": lr,
                    })
                    
                    # Log to console
                    self.logger.info(
                        f"Step {self.global_step:>8d} | "
                        f"Epoch {epoch:>3d} | "
                        f"Loss: {avg_loss:.4f} | "
                        f"LR: {lr:.2e}"
                    )
                    
                    running_loss = 0.0
                    loss_count = 0
                
                # Generate and save samples
                if self.global_step % self.config.sample_every == 0:
                    self.logger.info(f"Generating samples at step {self.global_step}...")
                    samples = self.generate_samples(self.global_step)
                    sample_file = self._save_samples(samples, self.global_step)
                    
                    # Log sample info
                    self._log_metrics({
                        "step": self.global_step,
                        "event": "samples_generated",
                        "sample_steps": self.config.sample_steps,
                        "file": str(sample_file),
                    })
                    
                    for num_steps, sample_tensor in samples.items():
                        self.logger.debug(f"  Steps={num_steps}: Generated {sample_tensor.shape}")
                    
                    self.logger.info(f"Samples saved to {sample_file}")
                
                # Save checkpoint
                if self.global_step % self.config.save_every == 0:
                    checkpoint_path = self.save_checkpoint(self.global_step)
                    self.logger.info(f"Saved checkpoint: {checkpoint_path}")
        
        # Final save
        self.save_checkpoint(self.global_step, is_best=True)
        self.logger.info("=" * 60)
        self.logger.info(f"Training complete! Total steps: {self.global_step}")
        self.logger.info("=" * 60)
        
        return self.model
