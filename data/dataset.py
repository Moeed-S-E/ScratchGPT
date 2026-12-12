import torch

class TextDataset:
    def __init__(self, data: torch.Tensor, block_size: int = 128, split_ratio: float = 0.9):
        self.block_size = block_size
        n = int(split_ratio * len(data))
        self.train_data = data[:n]
        self.val_data = data[n:]


    def get_batch(self, split: str, batch_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Sample a batch of inputs (x) and shifted targets (y).
        Shape of both x and y: (batch_size, block_size)
        """
        source = self.train_data if split == "train" else self.val_data
        
        # Pick random starting indices so each window fits inside source
        ix = torch.randint(len(source) - self.block_size, (batch_size,))
        
        # Stack context windows (x) and 1-step shifted targets (y)
        x = torch.stack([source[i : i + self.block_size] for i in ix])
        y = torch.stack([source[i + 1 : i + self.block_size + 1] for i in ix])
        return x, y