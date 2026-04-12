import torch
from torch.utils.data import Dataset

class AcupunctureSequenceDataset(Dataset):
    def __init__(self, data_array):
        seq_data = data_array[:, :210].reshape(-1, 30, 7)
        X_raw = torch.tensor(seq_data[:, :, :6], dtype=torch.float32)

        self.X = torch.zeros_like(X_raw)
        for i in range(6):
            mean_val = X_raw[:, :, i].mean()
            std_val = X_raw[:, :, i].std()
            if std_val > 1e-6:
                self.X[:, :, i] = (X_raw[:, :, i] - mean_val) / std_val
            else:
                self.X[:, :, i] = X_raw[:, :, i] - mean_val

        self.y_reg = torch.tensor(seq_data[:, :, 6], dtype=torch.float32).unsqueeze(-1)
        self.y_cls = torch.tensor(data_array[:, 210], dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y_reg[idx], self.y_cls[idx]