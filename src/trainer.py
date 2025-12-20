import os
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from typing import Optional, List, Dict, Any
from pathlib import Path
from datetime import datetime

from diffusion import Diffusion


class TrainingConfig:
    """Configuration for training."""
    def __init__(
        self,
        max_steps: Optional[int] = None,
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
        self.max_steps = max_steps
        self.num_epochs = num_epochs
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.log_every = log_every
        self.sample_every = sample_every
        self.save_every = save_every
        self.num_samples = num_samples
        self.sample_seq_len = sample_seq_len
        self.sample_steps = sample_steps or [1, 2, 4, 8, 16, 32]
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
        collate_fn=None,
        config: Optional[TrainingConfig] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        device: Optional[torch.device] = None,
    ):
        self.config = config or TrainingConfig()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.model = model.to(self.device)
        self.diffusion = diffusion
        
        # Check if dataset is iterable (streaming) or map-style
        self.is_iterable_dataset = hasattr(train_dataset, '__iter__') and not hasattr(train_dataset, '__len__')
        
        # Setup data loader
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=not self.is_iterable_dataset,  # Can't shuffle streaming datasets
            num_workers=0,
            pin_memory=True,
            drop_last=True,
            collate_fn=collate_fn,
        )
        
        # Setup optimizer
        self.optimizer = optimizer or torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            betas=(0.9, 0.999),
            weight_decay=0.01,
        )
        self.scheduler = scheduler
        
        # Setup output directories
        self.output_dir = Path(self.config.output_dir)
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.samples_dir = self.output_dir / "samples"
        self.logs_dir = self.output_dir / "logs"
        
        for dir_path in [self.checkpoint_dir, self.samples_dir, self.logs_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # Training state
        self.global_step = 0
        self.current_epoch = 0
        self.train_losses: List[Dict[str, Any]] = []
        
        # Log file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = self.logs_dir / f"train_log_{timestamp}.jsonl"
        
        # TensorBoard writer
        self.tb_writer = SummaryWriter(log_dir=self.logs_dir / "tensorboard")
    
    def _log(self, data: Dict[str, Any]):
        """Log data to file and print."""
        data["timestamp"] = datetime.now().isoformat()
        with open(self.log_file, "a") as f:
            f.write(json.dumps(data) + "\n")
    
    def save_hyperparameters(self):
        """Save all hyperparameters to a JSON file."""
        hparams = {
            "training": vars(self.config),
            "model": {
                "num_parameters": sum(p.numel() for p in self.model.parameters()),
                "num_trainable_parameters": sum(p.numel() for p in self.model.parameters() if p.requires_grad),
            },
            "optimizer": {
                "type": self.optimizer.__class__.__name__,
                "lr": self.optimizer.param_groups[0]["lr"],
                "betas": self.optimizer.param_groups[0].get("betas"),
                "weight_decay": self.optimizer.param_groups[0].get("weight_decay"),
            },
            "scheduler": self.scheduler.__class__.__name__ if self.scheduler else None,
            "device": str(self.device),
            "timestamp": datetime.now().isoformat(),
        }
        
        hparams_file = self.output_dir / "hparams.json"
        with open(hparams_file, "w") as f:
            json.dump(hparams, f, indent=2)
        
        print(f"Saved hyperparameters to {hparams_file}")
    
    def _train_step(self, batch) -> float:
        """Execute a single training step."""
        self.model.train()
        
        x = batch.to(self.device)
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
        
        print(f"Loaded checkpoint from step {self.global_step}")
    
    def train(self):
        """Run the full training loop."""
        print(f"Starting training on {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"Output directory: {self.output_dir}")
        if self.config.max_steps:
            print(f"Max steps: {self.config.max_steps}")
        else:
            print(f"Num epochs: {self.config.num_epochs}")
        
        self.save_hyperparameters()
        
        running_loss = 0.0
        loss_count = 0
        training_complete = False
        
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
                    
                    log_data = {
                        "step": self.global_step,
                        "epoch": epoch,
                        "loss": avg_loss,
                        "lr": lr,
                    }
                    self._log(log_data)
                    
                    # Log to TensorBoard
                    self.tb_writer.add_scalar("train/loss", avg_loss, self.global_step)
                    self.tb_writer.add_scalar("train/lr", lr, self.global_step)
                    
                    print(
                        f"Step {self.global_step:>8d} | "
                        f"Epoch {epoch:>3d} | "
                        f"Loss: {avg_loss:.4f} | "
                        f"LR: {lr:.2e}"
                    )
                    
                    running_loss = 0.0
                    loss_count = 0
                
                # Generate and save samples
                if self.global_step % self.config.sample_every == 0:
                    print(f"\nGenerating samples at step {self.global_step}")
                    samples = self.generate_samples(self.global_step)
                    sample_file = self._save_samples(samples, self.global_step)
                    
                    # Log sample info
                    sample_log = {
                        "step": self.global_step,
                        "event": "samples_generated",
                        "sample_steps": self.config.sample_steps,
                        "file": str(sample_file),
                    }
                    self._log(sample_log)
                    
                    for num_steps, sample_tensor in samples.items():
                        print(f"  Steps={num_steps}: Generated {sample_tensor.shape}")
                    print()
                
                # Save checkpoint
                if self.global_step % self.config.save_every == 0:
                    checkpoint_path = self.save_checkpoint(self.global_step)
                    print(f"Saved checkpoint: {checkpoint_path}\n")
                
                # Check if we've reached max_steps
                if self.config.max_steps and self.global_step >= self.config.max_steps:
                    training_complete = True
                    break
            
            if training_complete:
                break
        
        self.save_checkpoint(self.global_step)
        self.tb_writer.close()
        print(f"\nTraining complete! Total steps: {self.global_step}")
        
        return self.model
