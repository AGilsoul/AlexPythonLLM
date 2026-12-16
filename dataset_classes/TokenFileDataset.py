import numpy as np
import torch
from torch.utils.data import Dataset

class RandomWindowDataset(Dataset):
    """Each item is a random (x, y) window from a uint16 token file."""
    def __init__(self, path, block_size, num_samples):
        self.path = path
        self.block_size = block_size
        self.num_samples = num_samples          # how many windows make up one "epoch"
        self.n_tokens = len(np.memmap(path, dtype=np.uint16, mode='r'))
        self.data = None                        # opened lazily (see below)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):                 # idx is ignored: every item is random
        if self.data is None:
            self.data = np.memmap(self.path, dtype=np.uint16, mode='r')
        i = torch.randint(0, self.n_tokens - self.block_size - 1, (1,)).item()
        chunk = torch.from_numpy(self.data[i : i + self.block_size + 1].astype(np.int64))
        return chunk[:-1], chunk[1:]            # x, y shifted by one


class FixedWindowDataset(Dataset):
    """Non-overlapping windows, always the same ones, for a consistent validation score."""
    def __init__(self, path, block_size, max_windows=None):
        self.path = path
        self.block_size = block_size
        n_tokens = len(np.memmap(path, dtype=np.uint16, mode='r'))
        self.n_windows = (n_tokens - 1) // block_size
        if max_windows is not None:
            self.n_windows = min(self.n_windows, max_windows)
        self.data = None

    def __len__(self):
        return self.n_windows

    def __getitem__(self, idx):
        if self.data is None:
            self.data = np.memmap(self.path, dtype=np.uint16, mode='r')
        i = idx * self.block_size
        chunk = torch.from_numpy(self.data[i : i + self.block_size + 1].astype(np.int64))
        return chunk[:-1], chunk[1:]