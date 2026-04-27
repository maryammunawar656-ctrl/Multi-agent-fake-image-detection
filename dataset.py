from pathlib import Path
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import random
import config


def _read_list(txt_path: Path):
    return [line.strip() for line in open(txt_path) if line.strip()]


def _mask_path(img_path: Path):
    stem = img_path.stem
    gt_dir = img_path.parent.parent / "Gt"
    if not gt_dir.exists():
        gt_dir = img_path.parent

    for suf in (".png", "_gt.png", "_mask.png", ".tif"):
        m = gt_dir / (stem + suf)
        if m.exists():
            return m
    return None


class PairedTrainTransforms:
    def __init__(self, size):
        self.size = size
        self.cj = T.ColorJitter(0.2, 0.2, 0.2, 0.1)
        self.blur = T.GaussianBlur(3, sigma=(0.1, 2.0))

    def __call__(self, img: Image.Image, mask: Image.Image):
        i, j, h, w = T.RandomResizedCrop.get_params(
            img, scale=(0.75, 1.25), ratio=(0.8, 1.25)
        )
        img = TF.resized_crop(
            img, i, j, h, w,
            (self.size, self.size),
            interpolation=T.InterpolationMode.BILINEAR
        )
        mask = TF.resized_crop(
            mask, i, j, h, w,
            (self.size, self.size),
            interpolation=T.InterpolationMode.NEAREST
        )

        if random.random() < 0.5:
            img = TF.hflip(img)
            mask = TF.hflip(mask)

        if random.random() < 0.5:
            img = TF.vflip(img)
            mask = TF.vflip(mask)

        angle = random.uniform(-15, 15)
        img = TF.rotate(img, angle, interpolation=T.InterpolationMode.BILINEAR)
        mask = TF.rotate(mask, angle, interpolation=T.InterpolationMode.NEAREST)

        img = self.cj(img)
        if random.random() < 0.4:
            img = self.blur(img)

        img_t = TF.to_tensor(img)
        img_t = TF.normalize(img_t, mean=config.MEAN, std=config.STD)

        mask_t = torch.from_numpy(
            (np.array(mask, dtype=np.uint8) > 0).astype(np.float32)
        )[None, ...]

        return img_t, mask_t


class PairedEvalTransforms:
    def __init__(self, size):
        self.size = size

    def __call__(self, img: Image.Image, mask: Image.Image):
        img = img.resize((self.size, self.size), Image.BILINEAR)
        mask = mask.resize((self.size, self.size), Image.NEAREST)

        img_t = TF.to_tensor(img)
        img_t = TF.normalize(img_t, mean=config.MEAN, std=config.STD)

        mask_t = torch.from_numpy(
            (np.array(mask, dtype=np.uint8) > 0).astype(np.float32)
        )[None, ...]

        return img_t, mask_t


class ForgeryDataset(Dataset):

    def __init__(self, list_txt: Path, is_train: bool):
        self.paths = _read_list(list_txt)
        self.is_train = is_train
        self.t_train = PairedTrainTransforms(config.IMG_SIZE)
        self.t_eval = PairedEvalTransforms(config.IMG_SIZE)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        p = Path(self.paths[idx])
        img = Image.open(p).convert("RGB")

        mpath = _mask_path(p)
        if mpath and mpath.exists():
            m = Image.open(mpath).convert("L")
        else:
            m = Image.fromarray(np.zeros((img.height, img.width), dtype=np.uint8))

        if self.is_train:
            x, mask = self.t_train(img, m)
        else:
            x, mask = self.t_eval(img, m)

        # fake=1, real=0
        y = torch.tensor(1 if "Tp" in str(p) else 0, dtype=torch.long)

        return x, y, mask


def get_dataloaders():
    train_ds = ForgeryDataset(config.TRAIN_LIST_FILE, is_train=True)
    val_ds = ForgeryDataset(config.VAL_LIST_FILE, is_train=False)
    test_ds = ForgeryDataset(config.TEST_LIST_FILE, is_train=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=True,
        drop_last=True
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True
    )

    print(f"Train dataset size: {len(train_ds)}")
    print(f"Validation dataset size: {len(val_ds)}")
    print(f"Test dataset size: {len(test_ds)}")

    return train_loader, val_loader, test_loader


val_test_transforms = T.Compose([
    T.Resize((config.IMG_SIZE, config.IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(config.MEAN, config.STD),
])