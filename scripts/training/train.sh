#!/usr/bin/env bash
# Reproduction command for the paper model (mstoic_full+). See docs/TRAINING_GUIDE.md §5.
# Adjust --num-workers / --batch-size to your hardware; use torchrun for multi-GPU.
set -e
export PYTHONPATH=.

python scripts/training/train.py \
    --db data/database/spectraverse.db \
    --config data/configs/dataset_config.json \
    --split train --max-peaks 100 \
    --fragment-cache data/processed/fragment-tree-cache \
    --fingerprint-cache data/processed/cddd-encoding/spectraverse \
    --hidden-dim 256 --num-layers 8 --num-heads 8 \
    --num-soft-bins 256 --num-fourier-freqs 24 --dropout 0.1 \
    --epochs 200 --batch-size 36 --lr 1e-4 --warmup-epochs 1 \
    --adduct-mask-prob 0.3 --ce-mask-prob 0.3 \
    --save-every 1 --eval-every 1 --num-workers 24 \
    --lambda-adduct 0.1 --lambda-mass 0 --lambda-parent 2.0 \
    --lambda-precursor-atom 1.0 --lambda-precursor-mass 0.0 \
    --mz-jitter-ppm 20 --intensity-noise-ratio 0.1 \
    --edge-composition-threshold 20 \
    --best-metric precursor_formula_corrected/exact_match \
    --output-dir outputs/mstoic_full+
