# ECG Denoising with Conditional GAN (cGAN)

This project implements a 1D conditional GAN for ECG denoising. The generator maps noisy ECG segments to clean estimates, and the discriminator distinguishes real clean segments (conditioned on the noisy input) from generated ones.

## Features
- 1D U-Net-like generator with skip connections
- 1D PatchGAN discriminator
- Synthetic ECG data generator (sum of sinusoids with heart-rate modulation + baseline wander + muscle/white noise)
- Training and quick evaluation scripts

## Quickstart

```bash
# 1) Install deps
python3 -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt

# 2) Train (small sanity run)
python scripts/train.py --epochs 3 --num-train 2000 --num-val 200 --batch-size 32

# 3) Evaluate and visualize
python scripts/eval.py --num-samples 4
```

## Notes
- The synthetic generator is for demonstration and sanity checking. Swap in a real ECG dataset (e.g., MIT-BIH) by implementing a compatible `Dataset` in `src/data/`.
- Default parameters assume 256-sample segments (~1–2s at 125–250 Hz). Adjust `segment_length` and transforms as needed.