import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
from torch.utils.data import Dataset

from datasets import load_dataset
from transformers import BertTokenizer, BertModel, get_constant_schedule_with_warmup

from model import DiffusionBERT
from diffusion import Diffusion
from trainer import Trainer, TrainingConfig


def parse_args():
    parser = argparse.ArgumentParser()
    
    # Model
    parser.add_argument(
        "--model_name", type=str, default="bert-base-cased",
        help="Hugging Face model name"
    )
    parser.add_argument(
        "--max_seq_len", type=int, default=512,
        help="Maximum sequence length"
    )
    
    # Training
    parser.add_argument(
        "--batch_size", type=int, default=32,
        help="Training batch size"
    )
    parser.add_argument(
        "--learning_rate", type=float, default=1e-4,
        help="Learning rate"
    )
    parser.add_argument(
        "--max_steps", type=int, default=100,
        help="Number of training steps"
    )
    parser.add_argument(
        "--gradient_clip", type=float, default=1.0,
        help="Gradient clipping value (0 to disable)"
    )
    parser.add_argument(
        "--weight_decay", type=float, default=0.01,
        help="AdamW weight decay"
    )
    parser.add_argument(
        "--warmup_steps", type=int, default=0,
        help="Number of warmup steps for learning rate scheduler"
    )
    
    # Logging and checkpointing
    parser.add_argument(
        "--output_dir", type=str, default="outputs",
        help="Output directory for checkpoints and logs"
    )
    parser.add_argument(
        "--log_every", type=int, default=100,
        help="Log every N steps"
    )
    parser.add_argument(
        "--sample_every", type=int, default=1000,
        help="Generate samples every N steps"
    )
    parser.add_argument(
        "--save_every", type=int, default=5000,
        help="Save checkpoint every N steps"
    )
    
    # Sampling
    parser.add_argument(
        "--num_samples", type=int, default=8,
        help="Number of samples to generate"
    )
    parser.add_argument(
        "--sample_steps", type=int, nargs="+", default=[1, 2, 4, 16],
        help="Diffusion steps to use for sampling"
    )
    
    # Misc
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed"
    )
    parser.add_argument(
        "--device", type=str, default="auto",
        help="Device to use (auto, cuda, cpu)"
    )
    parser.add_argument(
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
    
    set_seed(args.seed)
    
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    
    print("=" * 60)
    print("Discrete Diffusion Training")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Seed: {args.seed}")
    print()
    
    # Create model
    print("Loading model")
    tokenizer = BertTokenizer.from_pretrained('bert-base-cased')
    model = BertModel.from_pretrained("bert-base-cased")

    vocab_size = len(tokenizer)
    print(f"  Vocab size: {vocab_size}")
    print()
    
    # Create diffusion
    diffusion = Diffusion(
        vocab_length=vocab_size,
        seed=args.seed,
        device=device,
    )
    
    train_dataset = load_dataset("roneneldan/TinyStories", split="train", streaming=True)

    def tokenize_fn(example):
        """Tokenize a single example and return input_ids as a tensor."""
        tokens = tokenizer(
            example["text"],
            truncation=True,
            max_length=args.max_seq_len,
            padding="max_length",
            return_tensors="pt",
        )
        return {"input_ids": tokens["input_ids"].squeeze(0)}

    train_dataset = train_dataset.map(tokenize_fn, remove_columns=["text"])

    def collate_fn(batch):
        """Collate batch of examples into a single tensor."""
        input_ids = torch.stack([torch.tensor(example["input_ids"]) for example in batch])
        return input_ids

    print(f"  Sequence length: {args.max_seq_len}")
    print(f"  Max steps: {args.max_steps}")
    print()
    
    # Training config
    config = TrainingConfig(
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        log_every=args.log_every,
        sample_every=args.sample_every,
        save_every=args.save_every,
        num_samples=args.num_samples,
        sample_seq_len=args.max_seq_len,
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
    
    # Create scheduler with warmup
    scheduler = get_constant_schedule_with_warmup(
        optimizer,
        num_warmup_steps=args.warmup_steps,
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        diffusion=diffusion,
        train_dataset=train_dataset,
        collate_fn=collate_fn,
        config=config,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
    )
    
    # Resume from checkpoint if specified
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)
        print()
    
    # Train
    trainer.train()


if __name__ == "__main__":
    main()

