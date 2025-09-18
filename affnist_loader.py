import torch
from torch.utils.data import Dataset
import scipy.io as sio
import numpy as np
import os

class AffNIST(Dataset):
    def __init__(self, path, transform=None):
        super().__init__()
        self.transform = transform

        if os.path.isdir(path):  # e.g. training_batches/
            self.files = sorted([os.path.join(path, f) for f in os.listdir(path) if f.endswith(".mat")])
            self.use_batches = True
            self.batch_idx = 0
            self._load_batch(0)
        else:  # e.g. train.mat
            data = sio.loadmat(path)["affNISTdata"]
            self.images = data["image"][0,0].T.reshape(-1, 40, 40)
            self.labels = data["label_int"][0,0].flatten()
            self.use_batches = False

    def _load_batch(self, idx):
        """Load one .mat batch into memory"""
        data = sio.loadmat(self.files[idx])["affNISTdata"]
        self.images = data["image"][0,0].T.reshape(-1, 40, 40)
        self.labels = data["label_int"][0,0].flatten()
        self.batch_idx = idx

    def __len__(self):
        if self.use_batches:
            return len(self.files) * self.images.shape[0]
        return len(self.labels)

    def __getitem__(self, idx):
        if self.use_batches:
            batch_size = self.images.shape[0]
            batch_idx, in_batch_idx = divmod(idx, batch_size)
            if batch_idx != self.batch_idx:
                self._load_batch(batch_idx)
            img = self.images[in_batch_idx]
            label = int(self.labels[in_batch_idx])
        else:
            img = self.images[idx]
            label = int(self.labels[idx])

        if self.transform:
            img = self.transform(img)

        return img, label
