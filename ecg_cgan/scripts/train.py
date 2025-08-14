import argparse
import os
import sys

# Ensure project root is on sys.path
THIS_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(THIS_DIR, os.pardir))
if PROJECT_ROOT not in sys.path:
	sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.models import UNet1DGenerator, PatchDiscriminator1D
from src.data import SyntheticECGDataset


def get_args():
	p = argparse.ArgumentParser(description="Train cGAN for ECG denoising")
	p.add_argument("--epochs", type=int, default=5)
	p.add_argument("--batch-size", type=int, default=32)
	p.add_argument("--lr", type=float, default=2e-4)
	p.add_argument("--beta1", type=float, default=0.5)
	p.add_argument("--beta2", type=float, default=0.999)
	p.add_argument("--lambda-l1", type=float, default=100.0)
	p.add_argument("--segment-length", type=int, default=256)
	p.add_argument("--train-fs", type=int, default=250)
	p.add_argument("--num-train", type=int, default=10000)
	p.add_argument("--num-val", type=int, default=1000)
	p.add_argument("--num-workers", type=int, default=2)
	p.add_argument("--outdir", type=str, default="runs/exp1")
	p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
	return p.parse_args()


def init_weights(m):
	if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d)):
		nn.init.normal_(m.weight, 0.0, 0.02)
		if m.bias is not None:
			nn.init.zeros_(m.bias)
	elif isinstance(m, (nn.BatchNorm1d,)):
		nn.init.normal_(m.weight, 1.0, 0.02)
		nn.init.zeros_(m.bias)


def train():
	args = get_args()
	os.makedirs(args.outdir, exist_ok=True)

	device = torch.device(args.device)

	gen = UNet1DGenerator(in_channels=1, base_channels=32).to(device)
	disc = PatchDiscriminator1D(in_channels=2, base_channels=32).to(device)
	gen.apply(init_weights)
	disc.apply(init_weights)

	opt_g = torch.optim.Adam(gen.parameters(), lr=args.lr, betas=(args.beta1, args.beta2))
	opt_d = torch.optim.Adam(disc.parameters(), lr=args.lr, betas=(args.beta1, args.beta2))

	bce = nn.BCEWithLogitsLoss()
	l1 = nn.L1Loss()

	train_ds = SyntheticECGDataset(num_samples=args.num_train, segment_length=args.segment_length, fs=args.train_fs)
	val_ds = SyntheticECGDataset(num_samples=args.num_val, segment_length=args.segment_length, fs=args.train_fs)
	train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
	val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

	best_val_l1 = float('inf')

	for epoch in range(1, args.epochs + 1):
		gen.train(); disc.train()
		pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
		loss_g_meter = 0.0
		loss_d_meter = 0.0
		for noisy, clean in pbar:
			noisy = noisy.to(device)
			clean = clean.to(device)

			# Train D
			with torch.no_grad():
				fake = gen(noisy)
			real_pair = torch.cat([noisy, clean], dim=1)
			fake_pair = torch.cat([noisy, fake], dim=1)

			logits_real = disc(real_pair)
			logits_fake = disc(fake_pair)
			labels_real = torch.ones_like(logits_real)
			labels_fake = torch.zeros_like(logits_fake)
			loss_d = bce(logits_real, labels_real) + bce(logits_fake, labels_fake)

			opt_d.zero_grad(set_to_none=True)
			loss_d.backward()
			opt_d.step()

			# Train G
			fake = gen(noisy)
			fake_pair = torch.cat([noisy, fake], dim=1)
			logits_fake = disc(fake_pair)
			labels_real_for_g = torch.ones_like(logits_fake)
			loss_g_gan = bce(logits_fake, labels_real_for_g)
			loss_g_l1 = l1(fake, clean) * args.lambda_l1
			loss_g = loss_g_gan + loss_g_l1

			opt_g.zero_grad(set_to_none=True)
			loss_g.backward()
			opt_g.step()

			loss_g_meter += loss_g.item()
			loss_d_meter += loss_d.item()
			pbar.set_postfix({"loss_g": f"{loss_g_meter / (pbar.n + 1):.3f}",
							"loss_d": f"{loss_d_meter / (pbar.n + 1):.3f}"})

		# Validation L1
		gen.eval()
		val_l1 = 0.0
		with torch.no_grad():
			for noisy, clean in val_loader:
				noisy = noisy.to(device)
				clean = clean.to(device)
				fake = gen(noisy)
				val_l1 += l1(fake, clean).item() * noisy.size(0)
		val_l1 /= len(val_ds)

		print(f"Epoch {epoch}: val L1 = {val_l1:.4f}")
		if val_l1 < best_val_l1:
			best_val_l1 = val_l1
			torch.save({
				"generator": gen.state_dict(),
				"discriminator": disc.state_dict(),
				"epoch": epoch,
				"val_l1": val_l1,
			}, os.path.join(args.outdir, "best.pt"))
			print("Saved best checkpoint")

	# Save final
	torch.save({
		"generator": gen.state_dict(),
		"discriminator": disc.state_dict(),
		"epoch": args.epochs,
		"val_l1": best_val_l1,
	}, os.path.join(args.outdir, "final.pt"))
	print("Training complete")


if __name__ == "__main__":
	train()