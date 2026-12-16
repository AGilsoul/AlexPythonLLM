from torch.utils.data import Dataset

class ShiftedSequenceDataset(Dataset):
    def __init__(self, ids, block_size):
        self.ids = ids 
        self.block_size = block_size

    def __len__(self):
        return len(self.ids) - self.block_size

    def __getitem__(self, idx):
        x = self.ids[idx: idx + self.block_size]
        y = self.ids[idx + 1: idx + self.block_size + 1]
        return x, y