import cv2
import numpy as np
import torch
import random

import config


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_system_info():
    print("--- System & Library Information ---")
    print(f"PyTorch Version: {torch.__version__}")
    if torch.cuda.is_available():
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")
    else:
        print("CUDA not available")
    print("------------------------------------")


def show_cam_on_image(img: np.ndarray, mask: np.ndarray, use_rgb: bool = False,
                      colormap: int = cv2.COLORMAP_JET, alpha: float = 0.5) -> np.ndarray:
    img = np.asarray(img, dtype=np.float32)

    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)

    if img.max() > 1.0:
        img = np.clip(img / 255.0, 0.0, 1.0)

    m = np.asarray(mask, dtype=np.float32)
    if m.ndim == 3:
        m = m.squeeze()

    if m.max() > m.min():
        m = (m - m.min()) / (m.max() - m.min() + 1e-8)

    heatmap = cv2.applyColorMap(np.uint8(255 * m), colormap)
    if use_rgb:
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    heatmap = heatmap.astype(np.float32) / 255.0
    overlay = (1 - alpha) * img + alpha * heatmap

    return np.clip(overlay, 0.0, 1.0)


def post_proc(mask_np: np.ndarray, min_area: int = None) -> np.ndarray:
    if min_area is None:
        min_area = config.POST_MIN_AREA

    mask = (mask_np > 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel)

    cnts, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clean = np.zeros_like(opened, dtype=np.uint8)

    for c in cnts:
        if cv2.contourArea(c) >= min_area:
            cv2.drawContours(clean, [c], -1, 1, -1)

    return clean


def tta_predict(model, img_tensor: torch.Tensor, device: torch.device):
    outs = []
    for flip in (None, "h", "v"):
        t = img_tensor
        if flip == "h":
            t = t.flip(-1)
        if flip == "v":
            t = t.flip(-2)

        with torch.no_grad():
            out = torch.sigmoid(model(t.unsqueeze(0).to(device))["mask"])

        if flip == "h":
            out = out.flip(-1)
        if flip == "v":
            out = out.flip(-2)

        outs.append(out.cpu())

    return torch.mean(torch.stack(outs, 0), 0)


def rand_bbox(W, H, lam):
    cut_rat = np.sqrt(1.0 - lam)
    cut_w, cut_h = int(W * cut_rat), int(H * cut_rat)
    cx, cy = np.random.randint(W), np.random.randint(H)

    x1 = np.clip(cx - cut_w // 2, 0, W)
    y1 = np.clip(cy - cut_h // 2, 0, H)
    x2 = np.clip(cx + cut_w // 2, 0, W)
    y2 = np.clip(cy + cut_h // 2, 0, H)

    return x1, y1, x2, y2


def cutmix_batch(images, masks, alpha=1.0):
    B, C, H, W = images.shape
    indices = torch.randperm(B)
    lam = np.random.beta(alpha, alpha)

    x1, y1, x2, y2 = rand_bbox(W, H, lam)

    mixed_imgs = images.clone()
    mixed_masks = masks.clone()

    mixed_imgs[:, :, y1:y2, x1:x2] = images[indices, :, y1:y2, x1:x2]
    mixed_masks[:, :, y1:y2, x1:x2] = masks[indices, :, y1:y2, x1:x2]

    return mixed_imgs, mixed_masks