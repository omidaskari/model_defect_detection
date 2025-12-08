"""
Micro hybrid pipeline: YOLOv8n (detection) + frequency-aware SegFormer-B0 (segmentation)
Expected dataset location (by default):
    ./MicroDefects/train
    ./MicroDefects/train-mask
    ./MicroDefects/val
    ./MicroDefects/val-mask
Run:
    python src/training/train_micro_hybrid.py
"""
import os
import time
import shutil
import math
import glob
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from torchvision.transforms import functional as VF


from ultralytics import YOLO
from transformers import SegformerForSemanticSegmentation

# -------------------------
# config
# -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

pipeline_start_time = time.time()

# experiment / dataset config for metrics + naming
BASE_MICRO = "./MicroDefects"
DATASET_ROOT = BASE_MICRO
DEFECT_SUBFOLDER = ""           # no subset folder in this micro pipeline
SEG_RUN_NAME = "fpn_mitb0_freq_micro"

CHECKPOINT_DIR = "./checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

DATASET_NAME = os.path.basename(DATASET_ROOT.rstrip("/"))
if DEFECT_SUBFOLDER:
    EXP_PREFIX = f"{DATASET_NAME}_{DEFECT_SUBFOLDER}_{SEG_RUN_NAME}"
else:
    EXP_PREFIX = f"{DATASET_NAME}_{SEG_RUN_NAME}"

CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, f"{EXP_PREFIX}.pth")
METRICS_PATH    = os.path.join(CHECKPOINT_DIR, f"{EXP_PREFIX}_metrics.txt")
RUN_PREFIX      = EXP_PREFIX

# -------------------------
# micro dataset
# -------------------------
TRAIN_IMG_DIR  = os.path.join(BASE_MICRO, "train")
TRAIN_MASK_DIR = os.path.join(BASE_MICRO, "train-mask")
VAL_IMG_DIR    = os.path.join(BASE_MICRO, "val")
VAL_MASK_DIR   = os.path.join(BASE_MICRO, "val-mask")

print("Train images:", len(os.listdir(TRAIN_IMG_DIR)))
print("Train masks :", len(os.listdir(TRAIN_MASK_DIR)))
print("Val images  :", len(os.listdir(VAL_IMG_DIR)))
print("Val masks   :", len(os.listdir(VAL_MASK_DIR)))

# ============================================================
# 1)  YOLO dataset
# ============================================================

YOLO_ROOT = "./micro_yolo"
if os.path.exists(YOLO_ROOT):
    shutil.rmtree(YOLO_ROOT)

IMG_TRAIN_YOLO   = os.path.join(YOLO_ROOT, "images", "train")
IMG_VAL_YOLO     = os.path.join(YOLO_ROOT, "images", "val")
LABEL_TRAIN_YOLO = os.path.join(YOLO_ROOT, "labels", "train")
LABEL_VAL_YOLO   = os.path.join(YOLO_ROOT, "labels", "val")

os.makedirs(IMG_TRAIN_YOLO, exist_ok=True)
os.makedirs(IMG_VAL_YOLO,   exist_ok=True)
os.makedirs(LABEL_TRAIN_YOLO, exist_ok=True)
os.makedirs(LABEL_VAL_YOLO,   exist_ok=True)


def mask_to_yolo_boxes(mask_np, class_id=0, min_area=10):
    """
    Convert binary mask to list of YOLO boxes:
      [class_id, cx_norm, cy_norm, w_norm, h_norm]
    Uses connected components, filters very tiny areas.
    """
    import scipy.ndimage as ndi

    h, w = mask_np.shape
    labeled, n = ndi.label(mask_np > 0)
    boxes = []

    for comp_id in range(1, n + 1):
        ys, xs = np.where(labeled == comp_id)
        if ys.size == 0:
            continue
        area = ys.size
        if area < min_area:
            continue
        x_min, x_max = xs.min(), xs.max()
        y_min, y_max = ys.min(), ys.max()
        bw = x_max - x_min + 1
        bh = y_max - y_min + 1

        cx = x_min + bw / 2.0
        cy = y_min + bh / 2.0

        # normalize
        cx /= w
        cy /= h
        bw /= w
        bh /= h

        boxes.append([class_id, cx, cy, bw, bh])

    return boxes


def build_yolo_split(img_dir, mask_dir, out_img_dir, out_label_dir):
    img_files = sorted([
        f for f in os.listdir(img_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])
    for name in img_files:
        img_path = os.path.join(img_dir, name)
        mask_path = os.path.join(mask_dir, name)

        # copy image
        shutil.copy2(img_path, os.path.join(out_img_dir, name))

        # build label
        mask = Image.open(mask_path).convert("L")
        mask_np = np.array(mask, dtype=np.uint8)
        boxes = mask_to_yolo_boxes(mask_np)

        label_path = os.path.join(out_label_dir, os.path.splitext(name)[0] + ".txt")
        with open(label_path, "w") as f:
            for cls, cx, cy, bw, bh in boxes:
                f.write(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")


print("\n=== Building YOLO dataset (micro) ===")
build_yolo_split(TRAIN_IMG_DIR, TRAIN_MASK_DIR, IMG_TRAIN_YOLO, LABEL_TRAIN_YOLO)
build_yolo_split(VAL_IMG_DIR,   VAL_MASK_DIR,   IMG_VAL_YOLO,   LABEL_VAL_YOLO)

# tiny sanity-check
print("YOLO train images:", len(os.listdir(IMG_TRAIN_YOLO)))
print("YOLO val images  :", len(os.listdir(IMG_VAL_YOLO)))

# Create YOLO data yaml
YOLO_YAML = os.path.join(YOLO_ROOT, "micro_cracks.yaml")
with open(YOLO_YAML, "w") as f:
    f.write(f"path: {YOLO_ROOT}\n")
    f.write("train: images/train\n")
    f.write("val: images/val\n")
    f.write("nc: 1\n")
    f.write("names: ['crack']\n")

print("YOLO data yaml:", YOLO_YAML)

# ============================================================
# 2) Train YOLOv8n on micro cracks (Stage 1)
# ============================================================
print("\n=== Training YOLOv8 on micro cracks (Stage 1) ===")

yolo_train_start = time.time()

yolo_model = YOLO("yolov8n.pt")
results = yolo_model.train(
    data=YOLO_YAML,
    epochs=50,
    imgsz=640,
    batch=8,
    project="micro_yolo_runs",
    name="yolov8n_micro",
    exist_ok=True,
    verbose=True
)

yolo_train_end = time.time()
yolo_train_time = yolo_train_end - yolo_train_start
print(f"YOLO training time: {yolo_train_time:.1f} s (~{yolo_train_time/60:.2f} min)")

# Best weights path
yolo_best_weights = os.path.join(
    "/content", "micro_yolo_runs", "yolov8n_micro", "weights", "best.pt"
)
print("YOLO best weights:", yolo_best_weights)

# reload best model
detector = YOLO(yolo_best_weights)

# Optionally: measure YOLO detection FPS on val images
def measure_yolo_fps(model, img_dir, imgsz=640, conf=0.25, iou=0.5):
    img_files = sorted([
        os.path.join(img_dir, f) for f in os.listdir(img_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])
    if len(img_files) == 0:
        return 0.0, 0.0

    t0 = time.time()
    n = 0
    for img_path in img_files:
        _ = model.predict(
            source=img_path,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            verbose=False
        )
        n += 1
    t1 = time.time()
    total = t1 - t0
    fps = n / total if total > 0 else 0.0
    avg_ms = total / n * 1000.0
    return fps, avg_ms

yolo_fps, yolo_avg_ms = measure_yolo_fps(detector, IMG_VAL_YOLO)
print(f"YOLO detection FPS (val): {yolo_fps:.2f} FPS ({yolo_avg_ms:.2f} ms/image)")

# ============================================================
# 3) Create segmentation crops using YOLO detections
# ============================================================

SEG_ROOT = "/content/micro_seg_crops"
if os.path.exists(SEG_ROOT):
    shutil.rmtree(SEG_ROOT)

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path

SEG_TRAIN_IMG_DIR = ensure_dir(os.path.join(SEG_ROOT, "train", "images"))
SEG_TRAIN_MASK_DIR = ensure_dir(os.path.join(SEG_ROOT, "train", "masks"))
SEG_VAL_IMG_DIR   = ensure_dir(os.path.join(SEG_ROOT, "val",   "images"))
SEG_VAL_MASK_DIR  = ensure_dir(os.path.join(SEG_ROOT, "val",   "masks"))


def create_seg_crops_for_split(split_name,
                               src_img_dir,
                               src_mask_dir,
                               out_img_dir,
                               out_mask_dir,
                               margin=32,
                               conf=0.25,
                               iou=0.5):
    img_files = sorted([
        f for f in os.listdir(src_img_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])
    print(f"\nCreating segmentation crops for {split_name} ({len(img_files)} images)...")

    count = 0
    for idx, name in enumerate(img_files):
        base = os.path.splitext(name)[0]
        img_path = os.path.join(src_img_dir, name)
        mask_path = os.path.join(src_mask_dir, name)

        img = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        W, H = img.size

        # YOLO detection
        results = detector.predict(
            source=img_path,
            imgsz=640,
            conf=conf,
            iou=iou,
            verbose=False
        )
        boxes = []
        if len(results) > 0 and results[0].boxes is not None and len(results[0].boxes) > 0:
            xyxy = results[0].boxes.xyxy.cpu().numpy()
            for b in xyxy:
                x1, y1, x2, y2 = b.tolist()
                boxes.append([x1, y1, x2, y2])

        # fallback: if no boxes, use whole image once
        if len(boxes) == 0:
            boxes = [[0, 0, W, H]]

        for j, (x1, y1, x2, y2) in enumerate(boxes):
            x1m = max(0, int(math.floor(x1 - margin)))
            y1m = max(0, int(math.floor(y1 - margin)))
            x2m = min(W, int(math.ceil(x2 + margin)))
            y2m = min(H, int(math.ceil(y2 + margin)))

            crop_img  = img.crop((x1m, y1m, x2m, y2m))
            crop_mask = mask.crop((x1m, y1m, x2m, y2m))

            out_name = f"{base}_det{j}.png"
            crop_img.save(os.path.join(out_img_dir, out_name))
            crop_mask.save(os.path.join(out_mask_dir, out_name))
            count += 1

        if (idx + 1) % 20 == 0 or (idx + 1) == len(img_files):
            print(f"  [{idx+1}/{len(img_files)}] images processed")

    print(f"\nSegmentation crops for {split_name}: {count} saved.")
    return count


train_crops = create_seg_crops_for_split(
    "train", TRAIN_IMG_DIR, TRAIN_MASK_DIR,
    SEG_TRAIN_IMG_DIR, SEG_TRAIN_MASK_DIR
)
val_crops = create_seg_crops_for_split(
    "val", VAL_IMG_DIR, VAL_MASK_DIR,
    SEG_VAL_IMG_DIR, SEG_VAL_MASK_DIR
)

print("\nSegmentation crops:")
print("Train crops:", len(os.listdir(SEG_TRAIN_IMG_DIR)))
print("Val crops  :", len(os.listdir(SEG_VAL_IMG_DIR)))

# ============================================================
# 4) Frequency-domain preprocessing Build 3-channel frequency composite image
# ============================================================

def normalize_01(x, eps=1e-8):
    x_min = x.min()
    x_max = x.max()
    if x_max - x_min < eps:
        return np.zeros_like(x, dtype=np.float32)
    x = (x - x_min) / (x_max - x_min + eps)
    return x.astype(np.float32)


def make_gabor_kernel(ksize=31, sigma=4.0, theta=0.0, lambd=10.0, gamma=0.5):
    half = ksize // 2
    y, x = np.mgrid[-half:half+1, -half:half+1].astype(np.float32)
    # rotation
    x_theta = x * np.cos(theta) + y * np.sin(theta)
    y_theta = -x * np.sin(theta) + y * np.cos(theta)
    gb = np.exp(-0.5 * (x_theta**2 + (gamma**2) * (y_theta**2)) / (sigma**2)) * \
         np.cos(2.0 * np.pi * x_theta / lambd)
    return gb.astype(np.float32)

GABOR_KERNEL = make_gabor_kernel(
    ksize=31, sigma=4.0,
    theta=np.pi/2,  # cracks mostly vertical; 
    lambd=10.0, gamma=0.5
)
GABOR_KERNEL_TORCH = torch.from_numpy(GABOR_KERNEL)[None, None, :, :].to(device=device, dtype=torch.float32)


def fft_highpass(gray_np):
    h, w = gray_np.shape
    f = np.fft.fft2(gray_np)
    fshift = np.fft.fftshift(f)

    crow, ccol = h // 2, w // 2
    r = min(h, w) // 8
    Y, X = np.ogrid[:h, :w]
    mask_area = (X - ccol)**2 + (Y - crow)**2 <= r * r
    fshift[mask_area] = 0

    f_ishift = np.fft.ifftshift(fshift)
    img_back = np.fft.ifft2(f_ishift)
    img_back = np.abs(img_back)
    return normalize_01(img_back)


def gabor_response(gray_np):
    img = torch.from_numpy(gray_np.astype(np.float32))[None, None, :, :].to(device)
    with torch.no_grad():
        resp = F.conv2d(img, GABOR_KERNEL_TORCH, padding=GABOR_KERNEL.shape[0]//2)
    resp_np = resp[0, 0].cpu().numpy()
    resp_np = np.abs(resp_np)
    return normalize_01(resp_np)


def build_freq_composite(rgb_np):
    rgb_f = rgb_np.astype(np.float32) / 255.0
    # luminance
    gray = 0.299 * rgb_f[..., 0] + 0.587 * rgb_f[..., 1] + 0.114 * rgb_f[..., 2]
    gray = normalize_01(gray)

    fft_hp = fft_highpass(gray)
    gabor = gabor_response(gray)

    comp = np.stack([gray, fft_hp, gabor], axis=-1) 
    return comp.astype(np.float32)

# ============================================================
# 5) Segmentation Dataset (frequency-aware)
# ============================================================

class MicroFreqSegDataset(Dataset):
    def __init__(self, img_dir, mask_dir, train=True, out_size=256):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.train = train
        self.out_size = out_size

        self.imgs = sorted([
            f for f in os.listdir(img_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ])

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        name = self.imgs[idx]
        img_path = os.path.join(self.img_dir, name)
        mask_path = os.path.join(self.mask_dir, name)

        img = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        img_np = np.array(img, dtype=np.uint8)
        mask_np = np.array(mask, dtype=np.uint8)
        mask_bin = (mask_np > 0).astype(np.uint8)

        freq_np = build_freq_composite(img_np)  

        freq_pil = Image.fromarray((freq_np * 255).astype(np.uint8))
        mask_pil = Image.fromarray(mask_bin * 255)

        freq_pil = freq_pil.resize((self.out_size, self.out_size), resample=Image.BILINEAR)
        mask_pil = mask_pil.resize((self.out_size, self.out_size), resample=Image.NEAREST)

        freq_t = VF.to_tensor(freq_pil)   
        mask_np_resized = np.array(mask_pil, dtype=np.uint8)
        mask_t = torch.from_numpy((mask_np_resized > 0).astype(np.uint8)).long() 

        # simple augmentation: random horizontal flip
        if self.train:
            if torch.rand(1).item() < 0.5:
                freq_t = torch.flip(freq_t, dims=[2])   # W dimension
                mask_t = torch.flip(mask_t, dims=[1])

        return freq_t, mask_t


seg_train_dataset = MicroFreqSegDataset(
    SEG_TRAIN_IMG_DIR, SEG_TRAIN_MASK_DIR, train=True, out_size=256
)
seg_val_dataset = MicroFreqSegDataset(
    SEG_VAL_IMG_DIR, SEG_VAL_MASK_DIR, train=False, out_size=256
)

print("\nSegmentation train samples:", len(seg_train_dataset))
print("Segmentation val samples  :", len(seg_val_dataset))
seg_batch_size = 8     
seg_epochs = 50         
seg_lr = 1e-4
seg_weight_decay = 1e-4
seg_train_loader = DataLoader(
    seg_train_dataset,
    batch_size=seg_batch_size,
    shuffle=True,
    num_workers=0,   
    pin_memory=False
)

seg_val_loader = DataLoader(
    seg_val_dataset,
    batch_size=seg_batch_size,
    shuffle=False,
    num_workers=0,   
    pin_memory=False
)

# ============================================================
# 6) Segmentation model: transformer backbone + FPN-like head
# ============================================================

class SegFormerB0Freq(nn.Module):
    def __init__(self, num_classes=1):
        super().__init__()
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            "nvidia/segformer-b0-finetuned-ade-512-512",
            num_labels=num_classes,
            ignore_mismatched_sizes=True
        )

    def forward(self, x):
        # x: [B,3,H,W], float, 0..1
        outputs = self.model(pixel_values=x)
        # outputs.logits
        return outputs.logits


seg_model_name = "fpn_mitb0_freq_micro"
model = SegFormerB0Freq(num_classes=1).to(device)

# ============================================================
# 7) Losses, metrics
# ============================================================

bce_seg = nn.BCEWithLogitsLoss()

def dice_loss(seg_logits, target, eps=1e-6):
    """
    seg_logits: [B,1,H,W]
    target: [B,1,H,W] float 0/1
    """
    probs = torch.sigmoid(seg_logits)
    target = target.float()
    intersection = (probs * target).sum(dim=(1, 2, 3))
    union = probs.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = (2. * intersection + eps) / (union + eps)
    return 1 - dice.mean()

def compute_iou(pred_mask, target_mask):
    """
    pred_mask, target_mask: [B,H,W], long or bool
    IoU for defect class (1).
    """
    pred_bin = (pred_mask == 1)
    true_bin = (target_mask == 1)
    inter = (pred_bin & true_bin).sum().item()
    union = (pred_bin | true_bin).sum().item()
    if union == 0:
        return 1.0
    return inter / (union + 1e-6)

optimizer = torch.optim.AdamW(model.parameters(), lr=seg_lr, weight_decay=seg_weight_decay)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

num_epochs = seg_epochs
best_epoch = 0
best_train_iou = 0.0
best_val_iou = 0.0
best_score = -1.0  
best_path = CHECKPOINT_PATH

print(f"\n=== Training segmentation model ({seg_model_name}) ===")

seg_train_start = time.time()
epoch_times = []

for epoch in range(num_epochs):
    epoch_start = time.time()

    # ---- TRAIN ----
    model.train()
    train_loss = 0.0
    train_iou  = 0.0
    train_batches = 0

    for images, masks in seg_train_loader:
        images = images.to(device)  
        masks  = masks.to(device)  

        masks_01 = masks.unsqueeze(1).float() 

        logits = model(images)  
        logits_up = F.interpolate(
            logits,
            size=masks.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        seg_loss = bce_seg(logits_up, masks_01)
        d_loss   = dice_loss(logits_up, masks_01)
        loss     = seg_loss + 0.5 * d_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

        with torch.no_grad():
            preds = (torch.sigmoid(logits_up) > 0.5).long().squeeze(1)
            train_iou += compute_iou(preds, masks)
            train_batches += 1

    train_loss /= max(1, train_batches)
    train_iou  /= max(1, train_batches)

    # ---- VAL ----
    model.eval()
    val_loss = 0.0
    val_iou  = 0.0
    val_batches = 0

    with torch.no_grad():
        for images, masks in seg_val_loader:
            images = images.to(device)
            masks  = masks.to(device)
            masks_01 = masks.unsqueeze(1).float()

            logits = model(images)
            logits_up = F.interpolate(
                logits,
                size=masks.shape[-2:],
                mode="bilinear",
                align_corners=False
            )

            seg_loss = bce_seg(logits_up, masks_01)
            d_loss   = dice_loss(logits_up, masks_01)
            loss     = seg_loss + 0.5 * d_loss

            val_loss += loss.item()

            preds = (torch.sigmoid(logits_up) > 0.5).long().squeeze(1)
            val_iou += compute_iou(preds, masks)
            val_batches += 1

    val_loss /= max(1, val_batches)
    val_iou  /= max(1, val_batches)

    score = 0.5 * (train_iou + val_iou)

    if score > best_score:
        best_score = score
        best_epoch = epoch + 1
        best_train_iou = train_iou
        best_val_iou = val_iou
        torch.save(model.state_dict(), best_path)
        print(f"[{seg_model_name}] New BEST at epoch {best_epoch} "
              f"(train IoU={best_train_iou:.3f}, val IoU={best_val_iou:.3f}, score={best_score:.3f})")

    scheduler.step()

    epoch_time = time.time() - epoch_start
    epoch_times.append(epoch_time)

    print(
        f"[{seg_model_name}] Epoch {epoch+1}/{num_epochs} | "
        f"train loss: {train_loss:.4f}, IoU: {train_iou:.3f} | "
        f"val loss: {val_loss:.4f}, IoU: {val_iou:.3f} | "
        f"epoch time: {epoch_time:.2f} s"
    )

seg_train_end = time.time()
seg_train_time = seg_train_end - seg_train_start

avg_epoch_time = np.mean(epoch_times) if len(epoch_times) > 0 else 0.0

print(f"\n[{seg_model_name}] Training finished.")
print(f"[{seg_model_name}] Best epoch: {best_epoch}, "
      f"best train IoU: {best_train_iou:.3f}, best val IoU: {best_val_iou:.3f}")
print(f"[{seg_model_name}] Average epoch time: {avg_epoch_time:.2f} s")
print(f"[{seg_model_name}] Best weights saved to: {best_path}")

state = torch.load(best_path, map_location=device)
model.load_state_dict(state)
model.eval()
print(f"[{seg_model_name}] Reloaded best model from: {best_path}")

# ============================================================
# 8) Measure (final eval with IoU + Dice + timing/FPS)
# ============================================================

def evaluate_segmentation_model(model, loader):
    model.eval()
    total_iou = 0.0
    total_dice = 0.0
    total_batches = 0
    total_infer_time = 0.0
    n_images = 0

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks  = masks.to(device)
            masks_01 = masks.unsqueeze(1).float()

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            logits = model(images)
            logits_up = F.interpolate(
                logits,
                size=masks.shape[-2:],
                mode="bilinear",
                align_corners=False
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.time()
            total_infer_time += (t1 - t0)

            preds = (torch.sigmoid(logits_up) > 0.5).long().squeeze(1)
            total_iou += compute_iou(preds, masks)
            total_dice += (1.0 - dice_loss(logits_up, masks_01).item())
            total_batches += 1
            n_images += images.shape[0]

    avg_iou = total_iou / max(1, total_batches)
    avg_dice = total_dice / max(1, total_batches)

    if n_images > 0 and total_infer_time > 0:
        avg_time_per_image = total_infer_time / n_images
        avg_ms = avg_time_per_image * 1000.0
        fps = 1.0 / max(avg_time_per_image, 1e-6)
    else:
        avg_ms = 0.0
        fps = 0.0

    return avg_iou, avg_dice, avg_ms, fps


val_iou_eval, val_dice_eval, avg_ms_val, fps_val = evaluate_segmentation_model(model, seg_val_loader)

print(f"\n[{seg_model_name}] Eval on val (best weights):")
print(f"  IoU:  {val_iou_eval:.3f}")
print(f"  Dice: {val_dice_eval:.3f}")
print(f"  Avg inference time / image (val): {avg_ms_val:.2f} ms")
print(f"  FPS (val, segmentation only): {fps_val:.2f}")

# ============================================================
# 8.5) Metrics file (full pipeline + segmentation stage)
# ============================================================

total_train_time_min = seg_train_time / 60.0
avg_epoch_time_s = avg_epoch_time

metrics_str = (
    f"Dataset root: {DATASET_ROOT}\n"
    f"Defect subset: MICRO_HYBRID\n"
    f"Experiment name: {EXP_PREFIX}\n"
    f"Architecture: SegFormerB0_Freq_Hybrid\n"
    f"Train IoU (best epoch {best_epoch}): {best_train_iou:.4f}\n"
    f"Val IoU   (best epoch {best_epoch}): {val_iou_eval:.4f}\n"
    f"Val Dice  (best epoch {best_epoch}): {val_dice_eval:.4f}\n"
    f"Total Train Time (min, seg stage): {total_train_time_min:.4f}\n"
    f"Avg Epoch Time (s, seg stage): {avg_epoch_time_s:.4f}\n"
    f"Inference Time (ms per image, val, seg): {avg_ms_val:.4f}\n"
    f"FPS (val, seg only): {fps_val:.4f}\n"
    f"YOLO Train Time (min): {yolo_train_time/60.0:.4f}\n"
    f"YOLO FPS (val): {yolo_fps:.4f}\n"
    f"YOLO Inference Time (ms/image, val): {yolo_avg_ms:.4f}\n"
)

print("\n===== FINAL EXPERIMENT METRICS (Micro Hybrid) =====")
print(metrics_str)

with open(METRICS_PATH, "w") as f:
    f.write(metrics_str)

print("Metrics saved to:", METRICS_PATH)

# auto-download segmentation checkpoint and metrics
files.download(CHECKPOINT_PATH)
files.download(METRICS_PATH)

# ===================================
# 9) Save predictions for crops
# ===================================

def save_predictions_for_dataset(model, dataset, split_name="train"):
    out_mask_dir = os.path.join(
        BASE_MICRO, f"{RUN_PREFIX}_preds_{split_name}"
    )
    out_vis_dir  = os.path.join(
        BASE_MICRO, f"{RUN_PREFIX}_preds_{split_name}_vis"
    )
    os.makedirs(out_mask_dir, exist_ok=True)
    os.makedirs(out_vis_dir, exist_ok=True)

    n = len(dataset)
    print(f"\nSaving predictions for {split_name} ({n} crops)...")

    for idx in range(n):
        freq_t, mask_t = dataset[idx] 
        img_name = dataset.imgs[idx]

        img_tensor = freq_t.unsqueeze(0).to(device)
        mask = mask_t

        with torch.no_grad():
            logits = model(img_tensor)
        logits_up = F.interpolate(
            logits,
            size=mask.shape[-2:],
            mode="bilinear",
            align_corners=False
        )
        pred_prob = torch.sigmoid(logits_up)[0, 0]  
        pred_np = (pred_prob.cpu().numpy() > 0.5).astype(np.uint8)

        pred_img = Image.fromarray(pred_np * 255)
        pred_img.save(os.path.join(out_mask_dir, img_name))

        orig_img_path = os.path.join(
            SEG_TRAIN_IMG_DIR if split_name == "train" else SEG_VAL_IMG_DIR,
            img_name
        )
        orig_img = Image.open(orig_img_path).convert("RGB")
        orig_np = np.array(orig_img)

        mask_np = mask.cpu().numpy()

        fig, axs = plt.subplots(1, 3, figsize=(11, 4))
        axs[0].set_title("Crop")
        axs[0].imshow(orig_np)
        axs[0].axis("off")

        axs[1].set_title("GT Mask")
        axs[1].imshow(mask_np, cmap="gray")
        axs[1].axis("off")

        axs[2].set_title("Pred Mask")
        axs[2].imshow(pred_np, cmap="gray")
        axs[2].axis("off")

        fig.tight_layout()
        fig.savefig(os.path.join(out_vis_dir, img_name), dpi=150)
        plt.close(fig)

        if (idx + 1) % 20 == 0 or (idx + 1) == n:
            print(f"  [{idx+1}/{n}] done")

    print(f"Finished {split_name}.")
    print("Pred masks  ->", out_mask_dir)
    print("Visuals     ->", out_vis_dir)
    return out_mask_dir, out_vis_dir


train_pred_mask_dir, train_pred_vis_dir = save_predictions_for_dataset(
    model, seg_train_dataset, "train"
)
val_pred_mask_dir, val_pred_vis_dir = save_predictions_for_dataset(
    model, seg_val_dataset, "val"
)


def zip_predictions(folder, zip_base_name):
    """
    Create a .zip archive of `folder` with base name `zip_base_name`
    and print where it was written.
    """
    zip_path = shutil.make_archive(zip_base_name, 'zip', folder)
    print(f"Created zip archive: {zip_path}")
    return zip_path

zip_predictions(train_pred_mask_dir, f"./{RUN_PREFIX}_preds_train")
zip_predictions(train_pred_vis_dir,  f"./{RUN_PREFIX}_preds_train_vis")
zip_predictions(val_pred_mask_dir,   f"./{RUN_PREFIX}_preds_val")
zip_predictions(val_pred_vis_dir,    f"./{RUN_PREFIX}_preds_val_vis")
# ============================================================
# 10) runtime summary
# ============================================================

pipeline_total_time = time.time() - pipeline_start_time

print("\n================= SUMMARY =================")
print(f"YOLOv8 (Stage 1) training time: {yolo_train_time:.1f} s (~{yolo_train_time/60:.2f} min)")
print(f"SegFormer-B0 FPN-like (Stage 2) training time: {seg_train_time:.1f} s (~{seg_train_time/60:.2f} min)")
print(f"Total pipeline runtime (detection + segmentation + crops + eval): "
      f"{pipeline_total_time:.1f} s (~{pipeline_total_time/60:.2f} min)\n")

print(f"YOLO detection FPS (val): {yolo_fps:.2f} FPS ({yolo_avg_ms:.2f} ms/image)")

print(f"\nModel: {seg_model_name}")
print(f"  Best epoch (combined train+val IoU): {best_epoch}")
print(f"  Best train IoU: {best_train_iou:.3f}")
print(f"  Best val IoU  : {best_val_iou:.3f}")
print(f"  Avg epoch time (seg): {avg_epoch_time:.2f} s")
print(f"  Avg inference time / image (val, segmentation): {avg_ms_val:.2f} ms")
print(f"  FPS (val, segmentation only): {fps_val:.2f}")
print(f"  Best weights (seg): {best_path}")
print("===========================================")
