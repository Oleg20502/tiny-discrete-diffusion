#!/usr/bin/env python3
"""
Training script for discrete diffusion model.

Usage:
    python scripts/train.py --vocab_size 256 --dim 256 --depth 6
    
Or with a bash script:
    #!/bin/bash
    python scripts/train.py \
        --vocab_size 256 \
        --dim 512 \
        --depth 8 \
        --num_heads 8 \
        --batch_size 64 \
        --learning_rate 1e-4 \
        --num_epochs 100 \
        --output_dir outputs/experiment_1
"""

import sys
import logging
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
from torch.utils.data import Dataset

from model import DiffusionBERT
from diffusion import Diffusion
from trainer import Trainer, TrainingConfig


# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


class RandomTokenDataset(Dataset):
    """
    Dummy dataset that generates random tokens.
    Replace this with your actual dataset.
    """
    
    def __init__(self, vocab_size: int, seq_len: int, num_samples: int = 10000):
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.num_samples = num_samples
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        return torch.randint(0, self.vocab_size, (self.seq_len,))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train discrete diffusion model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    # Model architecture
    model_group = parser.add_argument_group("Model")
    model_group.add_argument(
        "--vocab_size", type=int, default=256,
        help="Vocabulary size"
    )
    model_group.add_argument(
        "--dim", type=int, default=256,
        help="Model hidden dimension"
    )
    model_group.add_argument(
        "--depth", type=int, default=6,
        help="Number of transformer layers"
    )
    model_group.add_argument(
        "--num_heads", type=int, default=8,
        help="Number of attention heads"
    )
    model_group.add_argument(
        "--max_seq_len", type=int, default=512,
        help="Maximum sequence length"
    )
    model_group.add_argument(
        "--mlp_ratio", type=float, default=4.0,
        help="MLP expansion ratio"
    )
    model_group.add_argument(
        "--dropout", type=float, default=0.1,
        help="Dropout probability"
    )
    
    # Training
    train_group = parser.add_argument_group("Training")
    train_group.add_argument(
        "--batch_size", type=int, default=32,
        help="Training batch size"
    )
    train_group.add_argument(
        "--learning_rate", type=float, default=1e-4,
        help="Learning rate"
    )
    train_group.add_argument(
        "--num_epochs", type=int, default=100,
        help="Number of training epochs"
    )
    train_group.add_argument(
        "--gradient_clip", type=float, default=1.0,
        help="Gradient clipping value (0 to disable)"
    )
    train_group.add_argument(
        "--weight_decay", type=float, default=0.01,
        help="AdamW weight decay"
    )
    
    # Data
    data_group = parser.add_argument_group("Data")
    data_group.add_argument(
        "--seq_len", type=int, default=64,
        help="Training sequence length"
    )
    data_group.add_argument(
        "--num_train_samples", type=int, default=10000,
        help="Number of training samples (for dummy dataset)"
    )
    
    # Logging and checkpointing
    log_group = parser.add_argument_group("Logging")
    log_group.add_argument(
        "--output_dir", type=str, default="outputs",
        help="Output directory for checkpoints and logs"
    )
    log_group.add_argument(
        "--log_every", type=int, default=100,
        help="Log every N steps"
    )
    log_group.add_argument(
        "--sample_every", type=int, default=1000,
        help="Generate samples every N steps"
    )
    log_group.add_argument(
        "--save_every", type=int, default=5000,
        help="Save checkpoint every N steps"
    )
    
    # Sampling
    sample_group = parser.add_argument_group("Sampling")
    sample_group.add_argument(
        "--num_samples", type=int, default=8,
        help="Number of samples to generate"
    )
    sample_group.add_argument(
        "--sample_steps", type=int, nargs="+", default=[10, 50, 100, 200],
        help="Diffusion steps to use for sampling"
    )
    
    # Misc
    misc_group = parser.add_argument_group("Misc")
    misc_group.add_argument(
        "--seed", type=int, default=42,
        help="Random seed"
    )
    misc_group.add_argument(
        "--device", type=str, default="auto",
        help="Device to use (auto, cuda, cpu)"
    )
    misc_group.add_argument(
        "--resume", type=str, default=None,
        help="Path to checkpoint to resume from"
    )
    
    return parser.parse_args()


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    import random
    import numpy as np
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    args = parse_args()
    
    # Set seed
    set_seed(args.seed)
    
    # Device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    
    logger.info("=" * 60)
    logger.info("Discrete Diffusion Training")
    logger.info("=" * 60)
    logger.info(f"Device: {device}")
    logger.info(f"Seed: {args.seed}")
    
    # Create model
    logger.info("Creating model...")
    model = DiffusionBERT(
        vocab_size=args.vocab_size,
        dim=args.dim,
        depth=args.depth,
        num_heads=args.num_heads,
        max_seq_len=args.max_seq_len,
        mlp_ratio=args.mlp_ratio,
        dropout=args.dropout,
    )
    logger.info(f"  Vocab size: {args.vocab_size}")
    logger.info(f"  Dimension: {args.dim}")
    logger.info(f"  Depth: {args.depth}")
    logger.info(f"  Heads: {args.num_heads}")
    logger.info(f"  Parameters: {model.num_params:,}")
    
    # Create diffusion
    diffusion = Diffusion(
        vocab_length=args.vocab_size,
        seed=args.seed,
        device=device,
    )
    
    # Create dataset
    # NOTE: Replace this with your actual dataset
    logger.info("Creating dataset...")
    train_dataset = RandomTokenDataset(
        vocab_size=args.vocab_size,
        seq_len=args.seq_len,
        num_samples=args.num_train_samples,
    )
    logger.info(f"  Samples: {len(train_dataset)}")
    logger.info(f"  Sequence length: {args.seq_len}")
    
    # Training config
    config = TrainingConfig(
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        log_every=args.log_every,
        sample_every=args.sample_every,
        save_every=args.save_every,
        num_samples=args.num_samples,
        sample_seq_len=args.seq_len,
        sample_steps=args.sample_steps,
        output_dir=args.output_dir,
        gradient_clip=args.gradient_clip if args.gradient_clip > 0 else None,
    )
    
    # Create optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=(0.9, 0.999),
        weight_decay=args.weight_decay,
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        diffusion=diffusion,
        train_dataset=train_dataset,
        config=config,
        optimizer=optimizer,
        device=device,
    )
    
    # Resume from checkpoint if specified
    if args.resume:
        logger.info(f"Resuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)
    
    # Train
    trainer.train()


if __name__ == "__main__":
    main()
