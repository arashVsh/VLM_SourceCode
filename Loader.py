"""
loaders.py
----------

Dataset loaders for the VLM adversarial detection pipeline.

Supports:
    • CIFAR-10
    • STL-10

All datasets return:
    train_loader, val_loader, test_loader, class_names
"""

import torch
from torch.utils.data import DataLoader, random_split
import torchvision
from Constants import Datasets, DIVIDE_CAP
import os
import zipfile
import urllib.request
from torchvision.datasets import ImageFolder
from torch.utils.data import ConcatDataset


def fix_tiny_imagenet_val(dataset_dir):
    val_dir = os.path.join(dataset_dir, "val")
    images_dir = os.path.join(val_dir, "images")
    annotation_file = os.path.join(val_dir, "val_annotations.txt")

    if not os.path.exists(images_dir):
        return

    with open(annotation_file, "r") as f:
        lines = f.readlines()

    for line in lines:
        img, cls, *_ = line.strip().split("\t")

        cls_dir = os.path.join(val_dir, cls)
        os.makedirs(cls_dir, exist_ok=True)

        src = os.path.join(images_dir, img)
        dst = os.path.join(cls_dir, img)

        if os.path.exists(src):
            os.rename(src, dst)

    os.rmdir(images_dir)


import os
import zipfile
import urllib.request
from tqdm import tqdm


def ensure_tiny_imagenet(data_root: str):
    url = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"
    dataset_dir = os.path.join(data_root, "tiny-imagenet-200")
    zip_path = os.path.join(data_root, "tiny-imagenet-200.zip")

    if os.path.exists(dataset_dir):
        return dataset_dir

    os.makedirs(data_root, exist_ok=True)

    print("📥 Downloading Tiny-ImageNet...")

    class DownloadProgressBar(tqdm):
        def update_to(self, blocks=1, block_size=1, total_size=None):
            if total_size is not None:
                self.total = total_size
            self.update(blocks * block_size - self.n)

    with DownloadProgressBar(
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        miniters=1,
        desc="Tiny-ImageNet",
    ) as t:

        urllib.request.urlretrieve(
            url,
            filename=zip_path,
            reporthook=t.update_to,
        )

    print("📦 Extracting Tiny-ImageNet...")

    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(data_root)

    os.remove(zip_path)

    fix_tiny_imagenet_val(dataset_dir)

    print("✅ Tiny-ImageNet ready")

    return dataset_dir


def load_dataset(
    dataset_name: str,
    preprocess,
    data_root: str = "./data",
    batch_size: int = 64,
    num_workers: int = 0,
    split_seed: int = 42,
):
    """
    Returns:
        train_loader, val_loader, test_loader, class_names
    """

    Datasets.validate(dataset_name=dataset_name)

    generator = torch.Generator().manual_seed(split_seed)

    # =========================================================
    # CIFAR-10
    # =========================================================
    if dataset_name == Datasets.CIFAR_10:

        train_part = torchvision.datasets.CIFAR10(
            root=data_root,
            train=True,
            download=True,
            transform=preprocess,
        )

        test_part = torchvision.datasets.CIFAR10(
            root=data_root,
            train=False,
            download=True,
            transform=preprocess,
        )

        full_ds = torch.utils.data.ConcatDataset([train_part, test_part])
        class_names = train_part.classes

        N = len(full_ds)

        train_size = int(0.70 * N)
        val_size = int(0.15 * N)
        test_size = N - train_size - val_size

        train_ds, val_ds, test_ds = random_split(
            full_ds,
            [train_size, val_size, test_size],
            generator=generator,
        )

    # =========================================================
    # STL-10
    # =========================================================
    elif dataset_name == Datasets.STL_10:

        train_part = torchvision.datasets.STL10(
            root=data_root,
            split="train",
            download=True,
            transform=preprocess,
        )

        test_part = torchvision.datasets.STL10(
            root=data_root,
            split="test",
            download=True,
            transform=preprocess,
        )

        full_ds = torch.utils.data.ConcatDataset([train_part, test_part])

        class_names = [
            "airplane",
            "bird",
            "car",
            "cat",
            "deer",
            "dog",
            "horse",
            "monkey",
            "ship",
            "truck",
        ]

        N = len(full_ds)

        train_size = int(0.70 * N)
        val_size = int(0.15 * N)
        test_size = N - train_size - val_size

        train_ds, val_ds, test_ds = random_split(
            full_ds,
            [train_size, val_size, test_size],
            generator=generator,
        )

    # =========================================================
    # Tiny-ImageNet
    # =========================================================
    elif dataset_name == Datasets.TINY_IMAGENET:

        dataset_dir = ensure_tiny_imagenet(data_root)

        train_dir = os.path.join(dataset_dir, "train")
        val_dir = os.path.join(dataset_dir, "val")

        train_part = ImageFolder(train_dir, transform=preprocess)
        val_part = ImageFolder(val_dir, transform=preprocess)

        full_ds = ConcatDataset([train_part, val_part])
        class_names = train_part.classes

        N = len(full_ds)

        train_size = int((5 / 7) * N)
        val_size = int((1 / 7) * N)
        test_size = N - train_size - val_size

        train_ds, val_ds, test_ds = random_split(
            full_ds,
            [train_size, val_size, test_size],
            generator=generator,
        )

    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    # =========================================================
    # DataLoaders
    # =========================================================
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return train_loader, val_loader, test_loader, class_names
