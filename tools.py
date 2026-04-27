from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image

import config
import utils
from model import SingleSwinUnet
from dataset import val_test_transforms


_model = None
_best_thr = 0.5


def load_detection_model():
    """
    Loads the trained forgery detection model.

    Important:
    best_model.pth must be placed in the same folder as app.py/tools.py.
    """
    global _model, _best_thr

    if _model is None:
        checkpoint_path = Path(__file__).resolve().parent / "best_model.pth"

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Model checkpoint not found: {checkpoint_path}. "
                "Please place best_model.pth in the project folder."
            )

        # pretrained=False prevents automatic internet download of Swin weights.
        # The trained weights are loaded from best_model.pth.
        model = SingleSwinUnet(pretrained=False).to(config.DEVICE)

        checkpoint = torch.load(
            checkpoint_path,
            map_location=config.DEVICE,
            weights_only=False
        )

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
            _best_thr = checkpoint.get("best_threshold", 0.5)
        else:
            model.load_state_dict(checkpoint)
            _best_thr = 0.5

        model.eval()
        _model = model

    return _model, _best_thr


def make_overlay_image(original_rgb, mask):
    mask = (mask > 0).astype(np.uint8)

    overlay = original_rgb.copy()
    color_mask = np.zeros_like(original_rgb)
    color_mask[:, :, 0] = 255

    alpha = 0.35
    overlay = np.where(
        mask[:, :, None] == 1,
        (overlay * (1 - alpha) + color_mask * alpha).astype(np.uint8),
        overlay
    )

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (255, 255, 0), 2)

    return overlay


def run_segmentation_tool(img):
    """
    Tool function called by DetectionAgent.
    It performs image forgery segmentation and returns:
    label, confidence score, tampered pixel count, mask, and overlay.
    """
    model, best_thr = load_detection_model()

    original_rgb = img.copy()
    pil_img = Image.fromarray(img.astype(np.uint8))
    x = val_test_transforms(pil_img).unsqueeze(0).to(config.DEVICE)

    with torch.no_grad():
        outputs = model(x)
        logits = outputs["mask"]
        logits = F.interpolate(
            logits,
            size=(config.IMG_SIZE, config.IMG_SIZE),
            mode="bilinear",
            align_corners=False
        )
        prob = torch.sigmoid(logits)[0, 0].cpu().numpy()

    pred_raw = (prob >= best_thr).astype(np.uint8)
    pred_post = utils.post_proc(pred_raw)

    resized_mask = cv2.resize(
        pred_post.astype(np.uint8),
        (original_rgb.shape[1], original_rgb.shape[0]),
        interpolation=cv2.INTER_NEAREST
    )

    overlay = make_overlay_image(original_rgb, resized_mask)

    tampered_pixels = int(resized_mask.sum())
    fake_score = float(prob.mean())
    label = "FAKE" if tampered_pixels > 0 else "REAL"

    return {
        "label": label,
        "fake_score": fake_score,
        "tampered_pixels": tampered_pixels,
        "mask": resized_mask,
        "overlay": overlay
    }