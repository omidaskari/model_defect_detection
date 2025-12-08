import time
start_time = time.time()
# =======================================
# SegDecNet-style model on Macro/Micro Defects
# =======================================

!pip install -q torch torchvision

import os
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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# =======================================
# CONFIG
# =======================================
DATASET_ROOT = "/content/MacroDefects"
DEFECT_SUBFOLDER = "macro_1"           # e.g. "macro_2", "macro_1", "micro_0", ...
RUN_NAME = "segdecnet_simplified"     

CHECKPOINT_DIR = "/content/checkpoints"
PREDICTIONS_ROOT = "/content/predictions"

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(PREDICTIONS_ROOT, exist_ok=True)

# unified experiment prefix (dataset + subset + run name)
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
# Determine input size (resize to multiple of 8)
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
        image_t = VF.to_tensor(image)  # [3,H,W]

        # mask: PIL -> {0,1} long tensor [H,W]
        mask_np = np.array(mask, dtype=np.uint8)
        mask_bin = (mask_np > 0).astype(np.uint8)
        mask_t = torch.from_numpy(mask_bin).long()  # [H,W]
        return image_t, mask_t

class SegRandomHorizontalFlip:
    def __init__(self, p=0.5):
        self.p = p
    def __call__(self, image, mask):
        if torch.rand(1) < self.p:
            image = torch.flip(image, dims=[2])   # flip width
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
        # image is tensor here
        image = self.jitter(image)
        return image, mask

def get_seg_transform(train: bool):
    if train:
        return SegCompose([
            SegResize((INPUT_W, INPUT_H)),
            SegToTensor(),
            SegColorJitter(0.3, 0.3, 0.2, 0.05),
            SegRandomHorizontalFlip(0.5),
        ])
    else:
        return SegCompose([
            SegResize((INPUT_W, INPUT_H)),
            SegToTensor(),
        ])

# =======================================
# Dataset
# =======================================

class SegDecDefectDataset(Dataset):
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

# train / val datasets for training (with aug on train only)
train_dataset = SegDecDefectDataset(
    TRAIN_IMG_DIR, TRAIN_MASK_DIR, transforms=get_seg_transform(train=True)
)
val_dataset = SegDecDefectDataset(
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
# SegDecNet-style model (segmentation + image decision)
# =======================================

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k=5, p=2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=p, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.block(x)

class SegDecNet(nn.Module):
    """
    Simplified SegDecNet-like network:
      - shared encoder ("volume")
      - segmentation head -> defect mask
      - classification head -> defect / no-defect score
    """
    def __init__(self, in_channels=3):
        super().__init__()

        # encoder / "volume"
        self.enc = nn.Sequential(
            ConvBlock(in_channels, 32),   # H,W
            nn.MaxPool2d(2),              # /2
            ConvBlock(32, 64),
            nn.MaxPool2d(2),              # /4
            ConvBlock(64, 128),
            ConvBlock(128, 128),
            nn.MaxPool2d(2),              # /8
            ConvBlock(128, 256),
            ConvBlock(256, 256),
        )

        # segmentation head: 1-channel logits
        self.seg_head = nn.Conv2d(256, 1, kernel_size=1)

        # decision head: global pooling + FC
        self.cls_head = nn.Sequential(
            nn.AdaptiveMaxPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        feats = self.enc(x)               # [B,256,h,w]
        seg_logits = self.seg_head(feats) # [B,1,h,w]
        cls_logits = self.cls_head(feats) # [B,1]
        return seg_logits, cls_logits

model = SegDecNet(in_channels=3).to(device)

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

    intersection = (pred_bin & true_bin).sum().item()
    union        = (pred_bin | true_bin).sum().item()
    if union == 0:
        return 1.0
    return intersection / (union + 1e-6)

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

    # -------- TRAIN --------
    model.train()
    train_loss = 0.0
    train_iou  = 0.0
    train_batches = 0

    for images, masks in train_loader:
        images = images.to(device)       # [B,3,H,W]
        masks  = masks.to(device)        # [B,H,W]

        # image-level labels: 1 if any defect pixel
        has_defect = (masks.view(masks.size(0), -1).sum(dim=1) > 0).float().unsqueeze(1)  # [B,1]

        seg_logits, cls_logits = model(images)   # [B,1,h,w], [B,1]

        # upsample seg logits to GT size
        seg_logits_up = F.interpolate(
            seg_logits,
            size=masks.shape[-2:],
            mode="bilinear",
            align_corners=False
        )  # [B,1,H,W]

        masks_01 = masks.unsqueeze(1).float()    # [B,1,H,W]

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

    train_loss /= max(1, train_batches)
    train_iou  /= max(1, train_batches)

    # -------- VAL --------
    model.eval()
    val_loss = 0.0
    val_iou  = 0.0
    val_batches = 0

    with torch.no_grad():
        for images, masks in val_loader:
            images = images.to(device)
            masks  = masks.to(device)

            has_defect = (masks.view(masks.size(0), -1).sum(dim=1) > 0).float().unsqueeze(1)

            seg_logits, cls_logits = model(images)

            seg_logits_up = F.interpolate(
                seg_logits,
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
            f"New best SegDecNet model at epoch {best_epoch} "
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
print("Best SegDecNet-style model saved to", best_path)

# =======================================
# Reload best model and final metrics
# =======================================
best_state = torch.load(best_path, map_location=device)
model.load_state_dict(best_state)
model.eval()
print("Loaded best model from:", best_path)

def evaluate_and_time_segdecnet(model, loader):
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
            seg_logits, cls_logits = model(images)
            seg_logits_up = F.interpolate(
                seg_logits,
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

final_iou, final_dice, inf_ms, fps = evaluate_and_time_segdecnet(model, val_loader)

total_train_time_min = total_train_time_sec / 60.0
avg_epoch_time_s = avg_epoch_time_sec

metrics_str = (
    f"Dataset root: {DATASET_ROOT}\n"
    f"Defect subset: {DEFECT_SUBFOLDER if DEFECT_SUBFOLDER else 'NONE'}\n"
    f"Experiment name: {EXP_PREFIX}\n"
    f"Architecture: SegDecNet_simplified\n"
    f"Train IoU (best epoch {best_epoch}): {best_train_iou:.4f}\n"
    f"Val IoU   (best epoch {best_epoch}): {final_iou:.4f}\n"
    f"Val Dice  (best epoch {best_epoch}): {final_dice:.4f}\n"
    f"Total Train Time (min): {total_train_time_min:.4f}\n"
    f"Avg Epoch Time (s): {avg_epoch_time_s:.4f}\n"
    f"Inference Time (ms per image, val): {inf_ms:.4f}\n"
    f"FPS (val): {fps:.4f}\n"
)

print("\n===== FINAL EXPERIMENT METRICS (SegDecNet_simplified) =====")
print(metrics_str)

with open(METRICS_PATH, "w") as f:
    f.write(metrics_str)

print("Metrics saved to:", METRICS_PATH)

# auto-download checkpoint and metrics
files.download(CHECKPOINT_PATH)
files.download(METRICS_PATH)

# =======================================
# Prediction datasets
# =======================================

train_dataset_eval = SegDecDefectDataset(
    TRAIN_IMG_DIR, TRAIN_MASK_DIR, transforms=get_seg_transform(train=False)
)
val_dataset_eval = SegDecDefectDataset(
    VAL_IMG_DIR, VAL_MASK_DIR, transforms=get_seg_transform(train=False)
)

# =======================================
# Save predictions (masks + visualizations)
# =======================================

def save_predictions_for_dataset(dataset, split_name="train"):
    out_mask_dir = os.path.join(
        PREDICTIONS_ROOT, f"{RUN_PREFIX}_segdecnet_preds_{split_name}"
    )
    out_vis_dir  = os.path.join(
        PREDICTIONS_ROOT, f"{RUN_PREFIX}_segdecnet_preds_{split_name}_vis"
    )

    os.makedirs(out_mask_dir, exist_ok=True)
    os.makedirs(out_vis_dir, exist_ok=True)

    num_samples = len(dataset)
    print(f"Saving predictions for {split_name} ({num_samples} images)...")

    for idx in range(num_samples):
        img_t, mask_t = dataset[idx]   # img_t: [3,H,W], mask_t: [H,W]
        img_name = dataset.imgs[idx]

        img = img_t.unsqueeze(0).to(device)   # [1,3,H,W]
        mask = mask_t.to(device)              # [H,W]

        with torch.no_grad():
            seg_logits, cls_logits = model(img)
        seg_logits_up = F.interpolate(
            seg_logits,
            size=mask.shape[-2:],
            mode="bilinear",
            align_corners=False
        )
        pred_prob = torch.sigmoid(seg_logits_up)[0,0]      # [H,W]
        pred_np = (pred_prob.cpu().numpy() > 0.5).astype(np.uint8)  # 0/1

        # --- save predicted mask as grayscale (0/255) ---
        pred_img = Image.fromarray(pred_np * 255)
        pred_img.save(os.path.join(out_mask_dir, img_name))

        # --- visualization: image / GT / Pred ---
        img_np  = (img_t.permute(1,2,0).numpy() * 255).astype(np.uint8)
        mask_np = mask_t.cpu().numpy()
        fig, axs = plt.subplots(1, 3, figsize=(10, 4))

        axs[0].set_title("Image")
        axs[0].imshow(img_np)
        axs[0].axis("off")

        axs[1].set_title("GT Mask")
        axs[1].imshow(mask_np, cmap="gray")
        axs[1].axis("off")

        axs[2].set_title("SegDecNet Pred")
        axs[2].imshow(pred_np, cmap="gray")
        axs[2].axis("off")

        fig.tight_layout()
        fig.savefig(os.path.join(out_vis_dir, img_name), dpi=150)
        plt.close(fig)

        if (idx + 1) % 20 == 0 or (idx + 1) == num_samples:
            print(f"  [{idx+1}/{num_samples}] done")

    print(f"Finished {split_name}.")
    print("Masks  ->", out_mask_dir)
    print("Visual ->", out_vis_dir)

    return out_mask_dir, out_vis_dir

train_mask_dir, train_vis_dir = save_predictions_for_dataset(train_dataset_eval, split_name="train")
val_mask_dir,   val_vis_dir   = save_predictions_for_dataset(val_dataset_eval,   split_name="val")

# =======================================
# Zip and download
# =======================================

zip_train_vis  = f"/content/{RUN_PREFIX}_segdecnet_preds_train_vis"
zip_val_vis    = f"/content/{RUN_PREFIX}_segdecnet_preds_val_vis"
zip_train_mask = f"/content/{RUN_PREFIX}_segdecnet_preds_train"
zip_val_mask   = f"/content/{RUN_PREFIX}_segdecnet_preds_val"

shutil.make_archive(zip_train_vis,  'zip', train_vis_dir)
shutil.make_archive(zip_val_vis,    'zip', val_vis_dir)
shutil.make_archive(zip_train_mask, 'zip', train_mask_dir)
shutil.make_archive(zip_val_mask,   'zip', val_mask_dir)

files.download(zip_train_vis  + ".zip")
files.download(zip_val_vis    + ".zip")
files.download(zip_train_mask + ".zip")
files.download(zip_val_mask   + ".zip")

# =========================
# Total runtime
# =========================
end_time = time.time()
print(f"Total runtime: {end_time - start_time:.2f} seconds")
