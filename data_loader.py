import numpy as np
import os
import torch
from torchvision import datasets, transforms
from torch.utils.data.sampler import SubsetRandomSampler
import scipy.io as sio
from torch.utils.data import Dataset
from utils import plot_images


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
            self.images = data["image"][0, 0].T.reshape(-1, 40, 40)
            self.labels = data["label_int"][0, 0].flatten()
            self.use_batches = False

    def _load_batch(self, idx):
        data = sio.loadmat(self.files[idx])["affNISTdata"]
        self.images = data["image"][0, 0].T.reshape(-1, 40, 40)
        self.labels = data["label_int"][0, 0].flatten()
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


def get_train_valid_loader(
    data_dir,
    batch_size,
    random_seed,
    valid_size=0.1,
    shuffle=True,
    show_sample=False,
    num_workers=4,
    pin_memory=False,
    dataset_name="mnist",
):
    """Train and validation data loaders."""
    error_msg = "[!] valid_size should be in the range [0, 1]."
    assert (valid_size >= 0) and (valid_size <= 1), error_msg

    normalize = transforms.Normalize((0.5,), (0.5,))
    trans = transforms.Compose([transforms.ToTensor(), normalize])

    if dataset_name == "mnist":
        dataset = datasets.MNIST(data_dir, train=True, download=True, transform=trans)
    elif dataset_name == "affnist":
        dataset = AffNIST(os.path.join(data_dir, "affNIST", "training_batches"), transform=trans)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    num_train = len(dataset)
    indices = list(range(num_train))
    split = int(np.floor(valid_size * num_train))

    if shuffle:
        np.random.seed(random_seed)
        np.random.shuffle(indices)

    train_idx, valid_idx = indices[split:], indices[:split]

    train_sampler = SubsetRandomSampler(train_idx)
    valid_sampler = SubsetRandomSampler(valid_idx)

    train_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    valid_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=valid_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    if show_sample:
        sample_loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=9,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        data_iter = iter(sample_loader)
        images, labels = data_iter.next()
        X = images.numpy()
        X = np.transpose(X, [0, 2, 3, 1])
        plot_images(X, labels)

    return (train_loader, valid_loader)


def get_test_loader(data_dir, batch_size, num_workers=4, pin_memory=False, dataset_name="mnist"):
    """Test dataloader."""
    normalize = transforms.Normalize((0.5,), (0.5,))
    trans = transforms.Compose([transforms.ToTensor(), normalize])

    if dataset_name == "mnist":
        dataset = datasets.MNIST(data_dir, train=False, download=True, transform=trans)
    elif dataset_name == "affnist":
        dataset = AffNIST(os.path.join(data_dir, "affNIST", "test_batches"), transform=trans)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return data_loader
