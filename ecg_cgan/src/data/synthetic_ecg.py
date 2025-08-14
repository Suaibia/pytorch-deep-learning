import math
import random
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


def generate_clean_ecg_segment(length: int, fs: int, heart_rate_bpm_range: Tuple[int, int] = (55, 90)) -> np.ndarray:
    """Generate a simple synthetic ECG-like waveform by summing sinusoids with modulated frequency and adding sharp QRS-like spikes.

    This is not physiologically perfect but sufficient for sanity checks.
    """
    t = np.arange(length) / fs

    # Heart rate randomization
    hr_bpm = random.uniform(*heart_rate_bpm_range)
    base_freq = hr_bpm / 60.0  # Hz

    # Base ECG-like components
    p_wave = 0.1 * np.sin(2 * np.pi * (base_freq * 5 / 12) * t + np.pi / 6)
    t_wave = 0.15 * np.sin(2 * np.pi * (base_freq * 7 / 12) * t + np.pi / 3)

    # QRS-like spikes placed roughly once per heartbeat
    signal = p_wave + t_wave
    rr_interval = int(fs / base_freq)
    for k in range(0, length, rr_interval):
        if k < length:
            width = max(1, rr_interval // 30)
            amplitude = 1.0
            start = k
            end = min(length, k + width)
            signal[start:end] += amplitude * np.hanning(end - start)

    # Normalize to [-1, 1]
    max_val = np.max(np.abs(signal)) + 1e-8
    signal = signal / max_val
    return signal.astype(np.float32)


def add_ecg_noises(clean: np.ndarray, fs: int, snr_db_range: Tuple[float, float] = (0, 15)) -> np.ndarray:
    length = clean.shape[0]

    # Baseline wander (0.2-0.5 Hz)
    bw_freq = random.uniform(0.2, 0.5)
    t = np.arange(length) / fs
    baseline = 0.2 * np.sin(2 * np.pi * bw_freq * t)

    # Muscle/EMG-like noise: band-limited white noise
    emg = np.random.randn(length)
    # Simple high-pass behavior via difference
    emg = emg - np.concatenate([[emg[0]], emg[:-1]])
    emg = 0.3 * emg / (np.std(emg) + 1e-8)

    # Powerline noise (50/60 Hz)
    pl_freq = 50.0 if random.random() < 0.5 else 60.0
    powerline = 0.05 * np.sin(2 * np.pi * pl_freq * t)

    noise = baseline + emg + powerline

    # Scale to target SNR
    sig_power = np.mean(clean ** 2)
    noise_power = np.mean(noise ** 2) + 1e-8
    snr_db = random.uniform(*snr_db_range)
    target_noise_power = sig_power / (10 ** (snr_db / 10))
    scale = math.sqrt(target_noise_power / noise_power)
    noise = scale * noise

    noisy = clean + noise

    # Clip and normalize to [-1, 1]
    noisy = np.clip(noisy, -1.5, 1.5)
    max_abs = max(np.max(np.abs(noisy)), 1.0)
    noisy = noisy / max_abs

    return noisy.astype(np.float32)


class SyntheticECGDataset(Dataset):
    def __init__(self,
                 num_samples: int,
                 segment_length: int = 256,
                 fs: int = 250,
                 snr_db_range: Tuple[float, float] = (0, 15),
                 seed: int | None = None):
        self.num_samples = num_samples
        self.segment_length = segment_length
        self.fs = fs
        self.snr_db_range = snr_db_range
        self.rng = np.random.RandomState(seed) if seed is not None else None
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        clean = generate_clean_ecg_segment(self.segment_length, self.fs)
        noisy = add_ecg_noises(clean, self.fs, self.snr_db_range)
        clean_t = torch.from_numpy(clean).unsqueeze(0)  # (1, L)
        noisy_t = torch.from_numpy(noisy).unsqueeze(0)  # (1, L)
        return noisy_t, clean_t