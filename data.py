from pathlib import Path
import random

import numpy as np
import scipy.io as sio
import torch
from scipy.signal import butter, filtfilt

BANDS = (
    (0.5, 4.0),
    (4.0, 8.0),
    (8.0, 13.0),
    (13.0, 30.0),
    (30.0, 50.0),
)


def get_band_envelope(data: np.ndarray, low: float, high: float, fs: int = 1000) -> np.ndarray:
    nyquist = 0.5 * fs
    b, a = butter(4, [low / nyquist, high / nyquist], btype="band")
    return np.abs(filtfilt(b, a, data, axis=0))


def calculate_iemg(emg_signal: np.ndarray) -> np.ndarray:
    return np.sum(np.abs(emg_signal), axis=0)


def _load_first_array(path: Path) -> np.ndarray:
    mat = sio.loadmat(path)
    keys = [key for key in mat if not key.startswith("_")]
    if not keys:
        raise ValueError(f"No data array found in {path}")
    return np.asarray(mat[keys[0]])


def _pair_files(eeg_path: Path, emg_path: Path) -> list[tuple[Path, Path]]:
    eeg_files = sorted(eeg_path.glob("*.mat"))
    emg_files = sorted(emg_path.glob("*.mat"))
    if len(eeg_files) != len(emg_files):
        raise ValueError("EEG and EMG file counts do not match")
    if not eeg_files:
        raise ValueError("No MAT files found")
    return list(zip(eeg_files, emg_files))


def process_files(
    file_pairs: list[tuple[Path, Path]],
    window_length: int = 500,
    step: int = 50,
    fs: int = 1000,
) -> tuple[torch.Tensor, torch.Tensor]:
    x_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []

    for eeg_file, emg_file in file_pairs:
        eeg_raw = _load_first_array(eeg_file)
        emg_raw = _load_first_array(emg_file)
        if eeg_raw.ndim != 2 or emg_raw.ndim != 2:
            raise ValueError(f"Expected two-dimensional arrays in {eeg_file} and {emg_file}")

        eeg_bands = np.stack(
            [get_band_envelope(eeg_raw, low, high, fs=fs) for low, high in BANDS],
            axis=0,
        )
        sample_count = min(eeg_raw.shape[0], emg_raw.shape[0])
        window_count = max(0, (sample_count - window_length) // step + 1)

        for index in range(window_count):
            start = index * step
            end = start + window_length
            x_list.append(eeg_bands[:, start:end, :].transpose(0, 2, 1))
            y_list.append(calculate_iemg(emg_raw[start:end, :]))

    if not x_list:
        raise ValueError("No valid windows were generated")

    x_tensor = torch.as_tensor(np.stack(x_list), dtype=torch.float32)
    y_tensor = torch.as_tensor(np.stack(y_list), dtype=torch.float32)
    return x_tensor, y_tensor


def load_data(
    eeg_path: str | Path,
    emg_path: str | Path,
    split_ratio: float = 0.9,
    seed: int = 42,
    window_length: int = 500,
    step: int = 50,
    fs: int = 1000,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    if not 0.0 < split_ratio < 1.0:
        raise ValueError("split_ratio must be between 0 and 1")

    pairs = _pair_files(Path(eeg_path), Path(emg_path))
    random.Random(seed).shuffle(pairs)
    split_index = int(len(pairs) * split_ratio)
    if split_index == 0 or split_index == len(pairs):
        raise ValueError("The split must contain both training and test files")

    train_x, train_y = process_files(pairs[:split_index], window_length, step, fs)
    test_x, test_y = process_files(pairs[split_index:], window_length, step, fs)

    mean = train_x.mean(dim=(0, 2, 3), keepdim=True)
    std = train_x.std(dim=(0, 2, 3), keepdim=True)
    train_x = (train_x - mean) / (std + 1e-8)
    test_x = (test_x - mean) / (std + 1e-8)

    y_min = train_y.min()
    y_max = train_y.max()
    scale = y_max - y_min + 1e-8
    train_y = (train_y - y_min) / scale
    test_y = (test_y - y_min) / scale

    return (train_x, train_y), (test_x, test_y)
