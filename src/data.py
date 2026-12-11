import numpy as np
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from .config import Settings

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
CIFAR10_CLASSES = (
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck',
)


def build_transforms():
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    return train_tf, eval_tf


def get_cifar10_loaders(cfg: Settings = Settings):
    train_tf, eval_tf = build_transforms()

    train_full = datasets.CIFAR10(root=cfg.DATA_DIR, train=True, download=True, transform=train_tf)
    val_full = datasets.CIFAR10(root=cfg.DATA_DIR, train=True, download=False, transform=eval_tf)
    test_ds = datasets.CIFAR10(root=cfg.DATA_DIR, train=False, download=True, transform=eval_tf)

    targets = np.array(train_full.targets)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=cfg.VAL_SIZE, random_state=cfg.SEED)
    train_idx, val_idx = next(splitter.split(np.zeros(len(targets)), targets))

    calib_splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=cfg.CALIB_SAMPLES, random_state=cfg.SEED
    )
    _, calib_rel_idx = next(calib_splitter.split(np.zeros(len(val_idx)), targets[val_idx]))
    calib_idx = val_idx[calib_rel_idx]

    train_ds = Subset(train_full, train_idx.tolist())
    val_ds = Subset(val_full, val_idx.tolist())
    calib_ds = Subset(val_full, calib_idx.tolist())

    generator = torch.Generator().manual_seed(cfg.SEED)
    pin = torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.BATCH_SIZE,
        shuffle=True,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=pin,
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=pin,
    )
    calib_loader = DataLoader(
        calib_ds,
        batch_size=64,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=pin,
    )
    return {
        'train': train_loader,
        'val': val_loader,
        'calib': calib_loader,
        'test': test_loader,
        'sizes': {
            'train': len(train_ds),
            'val': len(val_ds),
            'calib': len(calib_ds),
            'test': len(test_ds),
        },
    }
