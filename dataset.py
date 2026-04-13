from torch.utils.data import Dataset
\
class DigitDataset(Dataset):
    def __init__(self, data_tensor, labels_tensor, transform=None):
        # We keep the data here, but it could also be a list of file paths
        self.data = data_tensor
        self.labels = labels_tensor
        self.transform = transform

    def __len__(self):
        # Returns the total number of samples
        return len(self.data)

    def __getitem__(self, idx):
        # 1. Grab one sample
        sample = self.data[idx]
        label = self.labels[idx]

        # 2. Apply your 28x28 centering/normalization logic
        if self.transform:
            sample = self.transform(sample)

        # 3. Return as a tuple of tensors
        return sample.float(), label.long()
    
    def __call__(self, X):
        return self.transform(X)