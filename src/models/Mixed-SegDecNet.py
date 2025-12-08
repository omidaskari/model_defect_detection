# =======================================
# official-SegDecNet (COMIND2021) on Macro/Micro Defects
# Train + save best + export predictions + print runtime
# =======================================
import time
start_time = time.time()

# --- Install deps and clone repo ---
!pip install -q torch torchvision
!rm -rf /content/mixed-segdec-net-comind2021
!git clone -q https://github.com/vicoslab/mixed-segdec-net-comind2021.git

import os
import sys
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import shutil

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from torchvision.transforms import functional as VF
import torchvision.transforms as T

from google.colab import files

# Make repo importable and bring in official SegDecNet
sys.path.append("/content/mixed-segdec-net-comind2021")
from models import SegDecNet  # official implementation

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# =======================================
# CONFIG
# =======================================
DATASET_ROOT = "/content/MacroDefects"
DEFECT_SUBFOLDER = "macro_3"                 # e.g. "macro_0", "macro_1", "micro_0", ...
RUN_NAME = "official_segdecnet_comind2021"      # short name for this mixed-SegDecNet run

CHECKPOINT_DIR = "/content/checkpoints"
PREDICTIONS_ROOT = "/content/predictions"

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(PREDICTIONS_ROOT, exist_ok=True)

DATASET_NAME = os.path.basename(DATASET_ROOT.rstrip("/"))
if DEFECT_SUBFOLDER:
    EXP_PREFIX = f"{DATASET_NAME}_{DEFECT_SUBFOLDER}_{RUN_NAME}"
    ROOT_DATA = os.path.join(DATASET_ROOT, DEFECT_SUBFOLDER)
else:
    EXP_PREFIX = f"{DATASET_NAME}_{RUN_NAME}"
    ROOT_DATA = DATASET_ROOT

CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, f"{EXP_PREFIX}.pth")
METRICS_PATH    = os.path.join(CHECKPOINT_DIR, f"{EXP_PREFIX}_metrics.txt")
RUN_PREFIX      = EXP_PREFIX

# =======================================
# Paths
# =======================================
TRAIN_IMG_DIR  = os.path.join(ROOT_DATA, "train")
TRAIN_MASK_DIR = os.path.join(ROOT_DATA, "train-mask")
VAL_IMG_DIR    = os.path.join(ROOT_DATA, "val")
VAL_MASK_DIR   = os.path.join(ROOT_DATA, "val-mask")

print("Using dataset root:", ROOT_DATA)
print("Train images:", len(os.listdir(TRAIN_IMG_DIR)))
print("Train masks:",  len(os.listdir(TRAIN_MASK_DIR)))
print("Val images:",   len(os.listdir(VAL_IMG_DIR)))
print("Val masks:",    len(os.listdir(VAL_MASK_DIR)))

# =======================================
# Determine input size
# =======================================
sample_name = sorted(os.listdir(TRAIN_IMG_DIR))[0]
sample_path = os.path.join(TRAIN_IMG_DIR, sample_name)
sample_img = Image.open(sample_path).convert("RGB")
W, H = sample_img.size
INPUT_W = (W // 8) * 8
INPUT_H = (H // 8) * 8
print(f"Original size: {W}x{H}, using resized: {INPUT_W}x{INPUT_H} (divisible by 8)")

# =======================================
# Joint transforms for image + mask
# =======================================
class SegResize:
    def __init__(self, size):
        self.size = size  # (W,H)
    def __call__(self, image, mask):
        # image, mask are PIL at this point
        image = image.resize(self.size, resample=Image.BILINEAR)
        mask  = mask.resize(self.size,  resample=Image.NEAREST)
        return image, mask

class SegCompose:
    def __init__(self, transforms):
        self.transforms = transforms
    def __call__(self, image, mask):
        for t in self.transforms:
            image, mask = t(image, mask)
        return image, mask

class SegToTensor:
    def __call__(self, image, mask):
        # image: PIL -> float tensor [0,1], [C,H,W]
        image_t = VF.to_tensor(image)
        # mask: PIL -> {0,1} long tensor [H,W]
        mask_np = np.array(mask, dtype=np.uint8)
        mask_bin = (mask_np > 0).astype(np.uint8)
        mask_t = torch.from_numpy(mask_bin).long()
        return image_t, mask_t

class SegRandomHorizontalFlip:
    def __init__(self, p=0.5):
        self.p = p
    def __call__(self, image, mask):
        # image: [C,H,W], mask: [H,W]
        if torch.rand(1) < self.p:
            image = torch.flip(image, dims=[2])  # W
            mask  = torch.flip(mask,  dims=[1])
        return image, mask

class SegColorJitter:
    def __init__(self, brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05):
        self.jitter = T.ColorJitter(
            brightness=brightness,
            contrast=contrast,
            saturation=saturation,
            hue=hue
        )
    def __call__(self, image, mask):
        image = self.jitter(image)
        return image, mask

def get_seg_transform(train: bool):
    base = [
        SegResize((INPUT_W, INPUT_H)),
        SegToTensor(),
    ]
    if train:
        base.insert(2, SegColorJitter(0.3, 0.3, 0.2, 0.05))
        base.append(SegRandomHorizontalFlip(0.5))
    return SegCompose(base)

# =======================================
# Dataset
# =======================================
class MixedSegDefectDataset(Dataset):
    def __init__(self, img_dir, mask_dir, transforms=None):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.transforms = transforms
        self.imgs = sorted([
            f for f in os.listdir(img_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ])
    def __len__(self):
        return len(self.imgs)
    def __getitem__(self, idx):
        img_name  = self.imgs[idx]
        img_path  = os.path.join(self.img_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name)
        image = Image.open(img_path).convert("RGB")
        mask  = Image.open(mask_path).convert("L")
        if self.transforms is not None:
            image_t, mask_t = self.transforms(image, mask)
        else:
            image_t = VF.to_tensor(image)
            mask_np = np.array(mask, dtype=np.uint8)
            mask_t = torch.from_numpy((mask_np > 0).astype(np.uint8)).long()
        return image_t, mask_t

# train/val datasets for training
train_dataset = MixedSegDefectDataset(
    TRAIN_IMG_DIR, TRAIN_MASK_DIR, transforms=get_seg_transform(train=True)
)
val_dataset = MixedSegDefectDataset(
    VAL_IMG_DIR, VAL_MASK_DIR, transforms=get_seg_transform(train=False)
)
print("Train samples:", len(train_dataset))
print("Val samples:",   len(val_dataset))

train_loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=True,
    num_workers=2,
    pin_memory=True
)
val_loader = DataLoader(
    val_dataset,
    batch_size=4,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)

# =======================================
# Mixed-SegDecNet model (official SegDecNet)
# =======================================
model = SegDecNet(
    device=device,
    input_width=INPUT_W,
    input_height=INPUT_H,
    input_channels=3
).to(device)

# Set gradient multipliers (1.0 -> standard learning)
model.set_gradient_multipliers(1.0)

# =======================================
# Losses & metrics
# =======================================
bce_seg = nn.BCEWithLogitsLoss()
bce_cls = nn.BCEWithLogitsLoss()

def dice_loss(seg_logits, target, eps=1e-6):
    """
    seg_logits: [B,1,h,w]
    target: [B,1,H,W] (float 0/1), after upsampling
    """
    probs = torch.sigmoid(seg_logits)
    target = target.float()
    intersection = (probs * target).sum(dim=(1,2,3))
    union = probs.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3))
    dice = (2. * intersection + eps) / (union + eps)
    return 1 - dice.mean()

def compute_iou(pred_mask, target_mask):
    """
    pred_mask, target_mask: [B,H,W], long / bool
    IoU for defect class (1).
    """
    pred_bin = (pred_mask == 1)
    true_bin = (target_mask == 1)
    inter = (pred_bin & true_bin).sum().item()
    union = (pred_bin | true_bin).sum().item()
    if union == 0:
        return 1.0
    return inter / (union + 1e-6)

# =======================================
# Training loop
# =======================================
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

num_epochs = 40
best_score = -1.0
best_train_iou = 0.0
best_val_iou = 0.0
best_epoch = 0
best_path = CHECKPOINT_PATH

train_start_time = time.time()
total_epoch_time = 0.0

for epoch in range(num_epochs):
    epoch_start_time = time.time()

    # ---- TRAIN ----
    model.train()
    train_loss = 0.0
    train_iou  = 0.0
    train_batches = 0

    for images, masks in train_loader:
        images = images.to(device)   # [B,3,H,W]
        masks  = masks.to(device)    # [B,H,W]

        # image-level labels: 1 if any defect pixel
        has_defect = (masks.view(masks.size(0), -1).sum(dim=1) > 0).float().unsqueeze(1)  # [B,1]

        cls_logits, seg_mask = model(images)  # seg_mask: [B,1,h,w]

        # upsample seg logits to mask size
        seg_logits_up = F.interpolate(
            seg_mask,
            size=masks.shape[-2:],
            mode="bilinear",
            align_corners=False
        )  # [B,1,H,W]

        masks_01 = masks.unsqueeze(1).float()

        seg_loss = bce_seg(seg_logits_up, masks_01)
        d_loss   = dice_loss(seg_logits_up, masks_01)
        cls_loss = bce_cls(cls_logits, has_defect)

        # weights can be tuned
        loss = seg_loss + 0.5 * d_loss + 0.1 * cls_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

        with torch.no_grad():
            preds = (torch.sigmoid(seg_logits_up) > 0.5).long().squeeze(1)  # [B,H,W]
            train_iou += compute_iou(preds, masks)
            train_batches += 1

    train_loss /= max(1, len(train_loader))
    train_iou  /= max(1, train_batches)

    # ---- VAL ----
    model.eval()
    val_loss = 0.0
    val_iou  = 0.0
    val_batches = 0

    with torch.no_grad():
        for images, masks in val_loader:
            images = images.to(device)
            masks  = masks.to(device)

            has_defect = (masks.view(masks.size(0), -1).sum(dim=1) > 0).float().unsqueeze(1)

            cls_logits, seg_mask = model(images)
            seg_logits_up = F.interpolate(
                seg_mask,
                size=masks.shape[-2:],
                mode="bilinear",
                align_corners=False
            )
            masks_01 = masks.unsqueeze(1).float()

            seg_loss = bce_seg(seg_logits_up, masks_01)
            d_loss   = dice_loss(seg_logits_up, masks_01)
            cls_loss = bce_cls(cls_logits, has_defect)

            loss = seg_loss + 0.5 * d_loss + 0.1 * cls_loss

            val_loss += loss.item()

            preds = (torch.sigmoid(seg_logits_up) > 0.5).long().squeeze(1)
            val_iou += compute_iou(preds, masks)
            val_batches += 1

    val_loss /= max(1, val_batches)
    val_iou  /= max(1, val_batches)

    # combined score using both train and val IoU
    current_score = (train_iou + val_iou) / 2.0
    if current_score > best_score:
        best_score = current_score
        best_train_iou = train_iou
        best_val_iou = val_iou
        best_epoch = epoch + 1
        torch.save(model.state_dict(), best_path)
        print(
            f"New BEST mixed-SegDecNet at epoch {best_epoch} "
            f"(train IoU={best_train_iou:.3f}, val IoU={best_val_iou:.3f}, combined={best_score:.3f})"
        )

    scheduler.step()

    epoch_time = time.time() - epoch_start_time
    total_epoch_time += epoch_time

    print(
        f"Epoch {epoch+1}/{num_epochs} | "
        f"train loss: {train_loss:.4f}, IoU: {train_iou:.3f} | "
        f"val loss: {val_loss:.4f}, IoU: {val_iou:.3f}"
    )

total_train_time_sec = time.time() - train_start_time
avg_epoch_time_sec = total_epoch_time / num_epochs

print(
    f"Best epoch: {best_epoch}, "
    f"best train IoU: {best_train_iou:.3f}, "
    f"best val IoU: {best_val_iou:.3f}, "
    f"best combined score: {best_score:.3f}"
)
print("Best mixed-SegDecNet model saved to", best_path)

# =======================================
# Reload best model for prediction + final metrics
# =======================================
state = torch.load(best_path, map_location=device)
model.load_state_dict(state)
model.eval()
print("Reloaded best model from:", best_path)

def evaluate_and_time_mixed_segdecnet(model, loader):
    total_iou = 0.0
    total_dice = 0.0
    total_inf_time = 0.0
    total_images = 0
    batches = 0

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks  = masks.to(device)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            cls_logits, seg_mask = model(images)
            seg_logits_up = F.interpolate(
                seg_mask,
                size=masks.shape[-2:],
                mode="bilinear",
                align_corners=False
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.time()

            masks_01 = masks.unsqueeze(1).float()

            total_inf_time += (t1 - t0)
            total_images   += masks.size(0)

            preds = (torch.sigmoid(seg_logits_up) > 0.5).long().squeeze(1)
            total_iou  += compute_iou(preds, masks)
            total_dice += (1.0 - dice_loss(seg_logits_up, masks_01).item())
            batches    += 1

    mean_iou = total_iou / max(1, batches)
    mean_dice = total_dice / max(1, batches)
    inf_time_ms = (total_inf_time / max(1, total_images)) * 1000.0
    fps = total_images / max(total_inf_time, 1e-6)
    return mean_iou, mean_dice, inf_time_ms, fps

final_iou, final_dice, inf_ms, fps = evaluate_and_time_mixed_segdecnet(model, val_loader)

total_train_time_min = total_train_time_sec / 60.0
avg_epoch_time_s = avg_epoch_time_sec

metrics_str = (
    f"Dataset root: {DATASET_ROOT}\n"
    f"Defect subset: {DEFECT_SUBFOLDER if DEFECT_SUBFOLDER else 'NONE'}\n"
    f"Experiment name: {EXP_PREFIX}\n"
    f"Architecture: Mixed-SegDecNet (COMIND2021)\n"
    f"Train IoU (best epoch {best_epoch}): {best_train_iou:.4f}\n"
    f"Val IoU   (best epoch {best_epoch}): {final_iou:.4f}\n"
    f"Val Dice  (best epoch {best_epoch}): {final_dice:.4f}\n"
    f"Total Train Time (min): {total_train_time_min:.4f}\n"
    f"Avg Epoch Time (s): {avg_epoch_time_s:.4f}\n"
    f"Inference Time (ms per image, val): {inf_ms:.4f}\n"
    f"FPS (val): {fps:.4f}\n"
)

print("\n===== FINAL EXPERIMENT METRICS (Mixed-SegDecNet) =====")
print(metrics_str)

with open(METRICS_PATH, "w") as f:
    f.write(metrics_str)

print("Metrics saved to:", METRICS_PATH)

# auto-download best model and metrics
files.download(CHECKPOINT_PATH)
files.download(METRICS_PATH)

# =======================================
# Datasets for prediction (no augmentation)
# =======================================
train_eval_dataset = MixedSegDefectDataset(
    TRAIN_IMG_DIR, TRAIN_MASK_DIR, transforms=get_seg_transform(train=False)
)
val_eval_dataset = MixedSegDefectDataset(
    VAL_IMG_DIR, VAL_MASK_DIR, transforms=get_seg_transform(train=False)
)

# =======================================
# Save predictions (masks + visualizations)
# =======================================
def save_predictions_for_dataset(dataset, split_name="train"):
    out_mask_dir = os.path.join(
        PREDICTIONS_ROOT, f"{RUN_PREFIX}_mixed_segdecnet_preds_{split_name}"
    )
    out_vis_dir  = os.path.join(
        PREDICTIONS_ROOT, f"{RUN_PREFIX}_mixed_segdecnet_preds_{split_name}_vis"
    )
    os.makedirs(out_mask_dir, exist_ok=True)
    os.makedirs(out_vis_dir, exist_ok=True)

    n = len(dataset)
    print(f"Saving predictions for {split_name} ({n} images)...")

    for idx in range(n):
        img_t, mask_t = dataset[idx]  # img_t: [3,H,W], mask_t: [H,W]
        img_name = dataset.imgs[idx]

        img = img_t.unsqueeze(0).to(device)
        mask = mask_t.to(device)

        with torch.no_grad():
            cls_logits, seg_mask = model(img)
        seg_logits_up = F.interpolate(
            seg_mask,
            size=mask.shape[-2:],
            mode="bilinear",
            align_corners=False
        )
        pred_prob = torch.sigmoid(seg_logits_up)[0,0]  # [H,W]
        pred_np = (pred_prob.cpu().numpy() > 0.5).astype(np.uint8)

        # Save predicted mask (0/255)
        pred_img = Image.fromarray(pred_np * 255)
        pred_img.save(os.path.join(out_mask_dir, img_name))

        # Visualization
        img_np  = (img_t.permute(1,2,0).numpy() * 255).astype(np.uint8)
        mask_np = mask_t.cpu().numpy()

        fig, axs = plt.subplots(1, 3, figsize=(11, 4))
        axs[0].set_title("Image")
        axs[0].imshow(img_np)
        axs[0].axis("off")

        axs[1].set_title("GT Mask")
        axs[1].imshow(mask_np, cmap="gray")
        axs[1].axis("off")

        axs[2].set_title("Mixed-SegDecNet Pred")
        axs[2].imshow(pred_np, cmap="gray")
        axs[2].axis("off")

        fig.tight_layout()
        fig.savefig(os.path.join(out_vis_dir, img_name), dpi=150)
        plt.close(fig)

        if (idx + 1) % 20 == 0 or (idx + 1) == n:
            print(f"  [{idx+1}/{n}] done")

    print(f"Finished {split_name}.")
    print("Masks  ->", out_mask_dir)
    print("Visual ->", out_vis_dir)
    return out_mask_dir, out_vis_dir

train_mask_dir, train_vis_dir = save_predictions_for_dataset(train_eval_dataset, "train")
val_mask_dir,   val_vis_dir   = save_predictions_for_dataset(val_eval_dataset,   "val")

# =======================================
# Zip and download predictions
# =======================================
def zip_and_download(folder, zip_base_name):
    zip_path = shutil.make_archive(zip_base_name, 'zip', folder)
    print("Created zip:", zip_path)
    files.download(zip_path)

zip_and_download(train_mask_dir, f"/content/{RUN_PREFIX}_mixed_segdecnet_preds_train")
zip_and_download(train_vis_dir,  f"/content/{RUN_PREFIX}_mixed_segdecnet_preds_train_vis")
zip_and_download(val_mask_dir,   f"/content/{RUN_PREFIX}_mixed_segdecnet_preds_val")
zip_and_download(val_vis_dir,    f"/content/{RUN_PREFIX}_mixed_segdecnet_preds_val_vis")

# =======================================
# Runtime
# =======================================
total_time = time.time() - start_time
print(f"\nTotal runtime: {total_time:.1f} seconds (~{total_time/60:.2f} minutes)")
