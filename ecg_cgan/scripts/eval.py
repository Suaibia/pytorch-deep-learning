import argparse
import os
import sys

# Ensure project root is on sys.path
THIS_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(THIS_DIR, os.pardir))
if PROJECT_ROOT not in sys.path:
	sys.path.insert(0, PROJECT_ROOT)

import torch
import matplotlib.pyplot as plt

from src.models import UNet1DGenerator
from src.data import SyntheticECGDataset


def get_args():
	p = argparse.ArgumentParser(description="Evaluate cGAN on synthetic ECG")
	p.add_argument("--checkpoint", type=str, default="runs/exp1/best.pt")
	p.add_argument("--num-samples", type=int, default=4)
	p.add_argument("--segment-length", type=int, default=256)
	p.add_argument("--fs", type=int, default=250)
	p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
	return p.parse_args()


def main():
	args = get_args()
	device = torch.device(args.device)

	gen = UNet1DGenerator(in_channels=1, base_channels=32).to(device)
	if os.path.exists(args.checkpoint):
		ckpt = torch.load(args.checkpoint, map_location=device)
		gen.load_state_dict(ckpt["generator"])
		print(f"Loaded checkpoint: {args.checkpoint}")
	else:
		print("No checkpoint found. Using random initialized generator.")
	gen.eval()

	ds = SyntheticECGDataset(num_samples=args.num_samples, segment_length=args.segment_length, fs=args.fs)

	rows = args.num_samples
	fig, axes = plt.subplots(rows, 1, figsize=(10, 2.5 * rows), sharex=True)
	if rows == 1:
		axes = [axes]

	with torch.no_grad():
		for i in range(args.num_samples):
			noisy, clean = ds[i]
			noisy_b = noisy.unsqueeze(0).to(device)
			fake = gen(noisy_b).cpu().squeeze().numpy()
			ax = axes[i]
			ax.plot(noisy.squeeze().numpy(), label='noisy', alpha=0.7)
			ax.plot(clean.squeeze().numpy(), label='clean', alpha=0.7)
			ax.plot(fake, label='denoised', alpha=0.9)
			ax.legend(loc='upper right')
			ax.set_ylabel('amplitude')

	axes[-1].set_xlabel('samples')
	plt.tight_layout()
	plt.show()


if __name__ == "__main__":
	main()