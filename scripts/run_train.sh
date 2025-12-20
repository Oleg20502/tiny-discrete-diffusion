#!/bin/bash
# Example training script with hyperparameters
# Usage: bash scripts/run_train.sh

set -e

# Model architecture
MAX_SEQ_LEN=32

# Training
MAX_STEPS=1000000
BATCH_SIZE=128
LEARNING_RATE=1e-4
WARMUP_STEPS=1000
GRADIENT_CLIP=1.0
WEIGHT_DECAY=0.01

# Logging & Checkpointing
OUTPUT_DIR="outputs/run_$(date +%Y%m%d_%H%M%S)"
LOG_EVERY=100
SAMPLE_EVERY=1000
SAVE_EVERY=1000

# Sampling
NUM_SAMPLES=3
SAMPLE_STEPS="1 2 4 8 16 32"

# Misc
SEED=42
DEVICE="cuda:2"

python scripts/train.py \
    --max_steps $MAX_STEPS \
    --max_seq_len $MAX_SEQ_LEN \
    --batch_size $BATCH_SIZE \
    --learning_rate $LEARNING_RATE \
    --warmup_steps $WARMUP_STEPS \
    --gradient_clip $GRADIENT_CLIP \
    --weight_decay $WEIGHT_DECAY \
    --output_dir $OUTPUT_DIR \
    --log_every $LOG_EVERY \
    --sample_every $SAMPLE_EVERY \
    --save_every $SAVE_EVERY \
    --num_samples $NUM_SAMPLES \
    --sample_steps $SAMPLE_STEPS \
    --seed $SEED \
    --device $DEVICE
