from pathlib import Path
import torch

# --- Paths ---
BASE_DIR = Path("/scratch/project_2013437/Swin_transformer")
TRAIN_LIST_FILE = BASE_DIR / "train.txt"
VAL_LIST_FILE = BASE_DIR / "val.txt"
TEST_LIST_FILE = BASE_DIR / "test.txt"
OUTPUT_DIR = BASE_DIR / "outputs_dual_swin_unet"

# --- System ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
USE_AMP = True

# --- Image / Data ---
IMG_SIZE = 512
BATCH_SIZE = 4
NUM_WORKERS = 8
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
PATCH_SIZE = 64

# --- Training ---
EPOCHS = 120
LR = 5e-5
ENC_LR = 2e-5
WEIGHT_DECAY = 1e-4
CLIP_GRAD_NORM = 1.0
WARMUP_EPOCHS = 3

# --- Early Stopping ---
ES_PATIENCE = 12
ES_MIN_DELTA = 0.001

# --- Freeze / EMA / CutMix ---
FREEZE_EPOCHS_ENCODER = 2
EMA_DECAY = 0.999
CUTMIX_WARMUP_EPOCHS = 4
CUTMIX_PROB = 0.25
CUTMIX_ALPHA = 1.0

# --- Deep supervision ---
DS_WEIGHTS = [0.4, 0.2, 0.1]

# --- Loss weights ---
CLS_WEIGHT = 0.30
CONSIST_WEIGHT = 0.10
LOVASZ_WEIGHT = 0.15
BOUNDARY_WEIGHT = 0.05
FTL_WEIGHT = 0.20
EDGE_HEAD_WEIGHT = 0.15
TV_WEIGHT = 0.02

# --- Model ---
SWIN_VERSION = "swin_base_patch4_window7_224"
USE_CBAM = True

# --- Inference / Eval ---
USE_TTA = True
TTA_SCALES = [1.0]
POST_MIN_AREA = 400
USE_DCRF = False
DCRF_ITERS = 5
THR_MIN = 0.35
THR_MAX = 0.70
THR_STEPS = 36

# --- Explainability ---
LIME_SAMPLES = 1200
LIME_SEGMENTS = 400
GRADCAM_LAYER = "dec2"

# --- Image-level decision fuse ---
IMG_PRED_ALPHA = 0.60