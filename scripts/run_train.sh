#!/bin/bash
# Example training script with hyperparameters
# Usage: bash scripts/run_train.sh

set -e

# Model architecture
VOCAB_SIZE=256
DIM=256
DEPTH=6
NUM_HEADS=8
MAX_SEQ_LEN=512
MLP_RATIO=4.0
DROPOUT=0.1

# Training
BATCH_SIZE=32
LEARNING_RATE=1e-4
NUM_EPOCHS=100
GRADIENT_CLIP=1.0
WEIGHT_DECAY=0.01

# Data
SEQ_LEN=64
NUM_TRAIN_SAMPLES=10000

# Logging & Checkpointing
OUTPUT_DIR="outputs/run_$(date +%Y%m%d_%H%M%S)"
LOG_EVERY=100
SAMPLE_EVERY=1000
SAVE_EVERY=5000

# Sampling
NUM_SAMPLES=8
SAMPLE_STEPS="10 50 100 200"

# Misc
SEED=42
DEVICE="auto"

python scripts/train.py \
    --vocab_size $VOCAB_SIZE \
    --dim $DIM \
    --depth $DEPTH \
    --num_heads $NUM_HEADS \
    --max_seq_len $MAX_SEQ_LEN \
    --mlp_ratio $MLP_RATIO \
    --dropout $DROPOUT \
    --batch_size $BATCH_SIZE \
    --learning_rate $LEARNING_RATE \
    --num_epochs $NUM_EPOCHS \
    --gradient_clip $GRADIENT_CLIP \
    --weight_decay $WEIGHT_DECAY \
    --seq_len $SEQ_LEN \
    --num_train_samples $NUM_TRAIN_SAMPLES \
    --output_dir $OUTPUT_DIR \
    --log_every $LOG_EVERY \
    --sample_every $SAMPLE_EVERY \
    --save_every $SAVE_EVERY \
    --num_samples $NUM_SAMPLES \
    --sample_steps $SAMPLE_STEPS \
    --seed $SEED \
    --device $DEVICE

