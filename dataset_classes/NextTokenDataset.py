from torch.utils.data import Dataset

class NextTokenDataset(Dataset):
    def __init__(self, ids, block_size):
        self.ids = ids 
        self.block_size = block_size

    def __len__(self):
        return len(self.ids) - self.block_size

    def __getitem__(self, idx):
        x = self.ids[idx: idx + self.block_size]
        y = self.ids[idx + self.block_size]
        return x, y