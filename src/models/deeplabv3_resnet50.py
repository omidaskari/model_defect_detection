import time
start_time = time.time()

# =======================================
# 0) Install 
# =======================================
!pip install -q torch torchvision

# =======================================
# 1) Imports & setup
# =======================================
import os
import numpy as np
from PIL import Image

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision.transforms import functional as F
import torchvision.transforms as T
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# =======================================
# CONFIG 
# =======================================
DATASET_ROOT = "/content/MacroDefects"   # parent folder of all macro/micro subsets
DEFECT_SUBFOLDER = "macro_3"             
RUN_NAME = "deeplabv3_resnet50_combo_loss"  

CHECKPOINT_DIR = "/content/checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

PREDICTIONS_ROOT = "/content/predictions"
os.makedirs(PREDICTIONS_ROOT, exist_ok=True)


DATASET_NAME = os.path.basename(DATASET_ROOT.rstrip("/"))  

if DEFECT_SUBFOLDER:
    EXP_PREFIX = f"{DATASET_NAME}_{DEFECT_SUBFOLDER}_{RUN_NAME}"
else:
    EXP_PREFIX = f"{DATASET_NAME}_{RUN_NAME}"

# Derived paths
ROOT_DATA = os.path.join(DATASET_ROOT, DEFECT_SUBFOLDER)
CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, f"{DEFECT_SUBFOLDER}_{RUN_NAME}.pth")
METRICS_PATH = os.path.join(CHECKPOINT_DIR, f"{DEFECT_SUBFOLDER}_{RUN_NAME}_metrics.txt")

# =======================================
# 2) Paths (dataset)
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
# 3) Joint transforms for image + mask
# =======================================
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
        image = F.to_tensor(image)

        # mask: PIL (0/255) -> Long tensor with {0,1}
        mask_np = np.array(mask, dtype=np.uint8)
        mask = torch.from_numpy((mask_np > 0).astype(np.uint8))  # 0/1
        mask = mask.long()
        return image, mask


class SegRandomHorizontalFlip:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, image, mask):
        if torch.rand(1) < self.p:
            image = torch.flip(image, dims=[2])  # width
            mask  = torch.flip(mask,  dims=[1])
        return image, mask


class SegColorJitter:
    """Color jitter that only affects the image."""
    def __init__(self, brightness=0.3, contrast=0.3,
                 saturation=0.2, hue=0.05):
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
    if train:
        return SegCompose([
            SegToTensor(),
            SegColorJitter(0.3, 0.3, 0.2, 0.05),
            SegRandomHorizontalFlip(0.5),
        ])
    else:
        return SegCompose([
            SegToTensor(),
        ])

# =======================================
# 4) Dataset
# =======================================
class DefectSegDataset(Dataset):
    """
    Generic segmentation dataset for a single defect category.
    Expects matching image + mask filenames in the given folders.
    """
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
            image, mask = self.transforms(image, mask)

        return image, mask

# =======================================
# 5) Build datasets & loaders
# =======================================
train_dataset = DefectSegDataset(
    TRAIN_IMG_DIR, TRAIN_MASK_DIR, transforms=get_seg_transform(train=True)
)
val_dataset = DefectSegDataset(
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
# 6) Model: DeepLabv3-ResNet50 (binary)
# =======================================
model = torchvision.models.segmentation.deeplabv3_resnet50(weights="DEFAULT")

num_classes = 2  # background, defect
in_channels = model.classifier[-1].in_channels
model.classifier[-1] = nn.Conv2d(in_channels, num_classes, kernel_size=1)

model.to(device)

# =======================================
# 7) Losses: class-weighted CE + Dice
# =======================================
class_weights = torch.tensor([1.0, 4.0], device=device)  # [bg, defect]
ce_loss_fn = nn.CrossEntropyLoss(weight=class_weights)

def dice_loss(logits, target, eps=1e-6):
    """
    logits: [B,2,H,W]
    target: [B,H,W] (0=bg, 1=defect)
    Dice computed on defect class.
    """
    probs = torch.softmax(logits, dim=1)[:, 1, :, :]  # [B,H,W] defect prob
    target_bin = (target == 1).float()                # [B,H,W]

    intersection = (probs * target_bin).sum(dim=(1, 2))
    union        = probs.sum(dim=(1, 2)) + target_bin.sum(dim=(1, 2))

    dice = (2. * intersection + eps) / (union + eps)
    return 1 - dice.mean()

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

# =======================================
# 8) IoU metric
# =======================================
def compute_iou(pred, target):
    """
    pred: [N,H,W] long
    target: [N,H,W] long
    IoU for defect class (1).
    """
    pred_bin = (pred == 1)
    true_bin = (target == 1)

    intersection = (pred_bin & true_bin).sum().item()
    union        = (pred_bin | true_bin).sum().item()

    if union == 0:
        return 1.0
    return intersection / (union + 1e-6)

# =======================================
# 9) Training loop (CE + 0.5 * Dice)
# =======================================
num_epochs = 40
best_score = -1.0          # combined train+val score
best_train_iou = 0.0
best_val_iou = 0.0
best_epoch = 0
best_path = CHECKPOINT_PATH

train_start_time = time.time()
total_epoch_time = 0.0

for epoch in range(num_epochs):
    epoch_start_time = time.time()

    # ----- TRAIN -----
    model.train()
    train_loss = 0.0
    train_iou  = 0.0
    batches    = 0

    for images, masks in train_loader:
        images = images.to(device)
        masks  = masks.to(device)

        outputs = model(images)["out"]  # [B,2,H,W]

        ce  = ce_loss_fn(outputs, masks)
        dl  = dice_loss(outputs, masks)
        loss = ce + 0.5 * dl

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

        with torch.no_grad():
            preds = torch.argmax(outputs, dim=1)
            train_iou += compute_iou(preds, masks)
            batches += 1

    train_loss /= max(1, len(train_loader))
    train_iou  /= max(1, batches)

    # ----- VAL -----
    model.eval()
    val_loss = 0.0
    val_iou  = 0.0
    val_batches = 0

    with torch.no_grad():
        for images, masks in val_loader:
            images = images.to(device)
            masks  = masks.to(device)

            outputs = model(images)["out"]

            ce  = ce_loss_fn(outputs, masks)
            dl  = dice_loss(outputs, masks)
            loss = ce + 0.5 * dl

            val_loss += loss.item()

            preds = torch.argmax(outputs, dim=1)
            val_iou += compute_iou(preds, masks)
            val_batches += 1

    val_loss /= max(1, len(val_loader))
    val_iou  /= max(1, val_batches)

    scheduler.step()
    current_score = (train_iou + val_iou) / 2.0

    if current_score > best_score:
        best_score = current_score
        best_train_iou = train_iou
        best_val_iou = val_iou
        best_epoch = epoch + 1
        torch.save(model.state_dict(), best_path)
        print(
            f"New best DeepLab model at epoch {best_epoch} "
            f"(train IoU={best_train_iou:.3f}, val IoU={best_val_iou:.3f}, "
            f"combined={best_score:.3f})"
        )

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
print("Best DeepLab model saved to", best_path)

# =======================================
# 9.5) Final metrics on best checkpoint
# =======================================
best_state = torch.load(best_path, map_location=device)
model.load_state_dict(best_state)
model.to(device)
model.eval()

def evaluate_and_time(model, loader):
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
            out = model(images)["out"]
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.time()

            total_inf_time += (t1 - t0)
            total_images   += images.size(0)

            preds = torch.argmax(out, dim=1)
            total_iou  += compute_iou(preds, masks)
            total_dice += (1.0 - dice_loss(out, masks).item())
            batches    += 1

    mean_iou = total_iou / max(1, batches)
    mean_dice = total_dice / max(1, batches)
    inf_time_ms = (total_inf_time / max(1, total_images)) * 1000.0
    fps = total_images / max(total_inf_time, 1e-6)
    return mean_iou, mean_dice, inf_time_ms, fps

final_iou, final_dice, inf_ms, fps = evaluate_and_time(model, val_loader)

total_train_time_min = total_train_time_sec / 60.0
avg_epoch_time_s = avg_epoch_time_sec

metrics_str = (
    f"Dataset root: {DATASET_ROOT}\n"
    f"Defect subset: {DEFECT_SUBFOLDER if DEFECT_SUBFOLDER else 'NONE'}\n"
    f"Experiment name: {EXP_PREFIX}\n"
    f"Architecture: DeepLabv3_ResNet50\n"
    f"Train IoU (best epoch {best_epoch}): {best_train_iou:.4f}\n"
    f"Val IoU   (best epoch {best_epoch}): {final_iou:.4f}\n"
    f"Val Dice  (best epoch {best_epoch}): {final_dice:.4f}\n"
    f"Total Train Time (min): {total_train_time_min:.4f}\n"
    f"Avg Epoch Time (s): {avg_epoch_time_s:.4f}\n"
    f"Inference Time (ms per image, val): {inf_ms:.4f}\n"
    f"FPS (val): {fps:.4f}\n"
)

print("\n===== FINAL EXPERIMENT METRICS =====")
print(metrics_str)

with open(METRICS_PATH, "w") as f:
    f.write(metrics_str)

print("Metrics saved to:", METRICS_PATH)

# =======================================
# 10) Visual check on a positive example
# =======================================
model.eval()

def show_example(idx=None):
    if idx is None:
        idx = None
        for i in range(len(val_dataset)):
            _, m = val_dataset[i]
            if m.sum() > 0:
                idx = i
                break
        if idx is None:
            print("No positive masks in val set.")
            return

    img, mask = val_dataset[idx]
    print("Showing val sample index:", idx, "| defect pixels:", int(mask.sum().item()))

    with torch.no_grad():
        out = model(img.unsqueeze(0).to(device))["out"]
        pred = torch.argmax(out, dim=1)[0].cpu()

    img_np  = img.permute(1, 2, 0).numpy()
    mask_np = mask.numpy()
    pred_np = pred.numpy()

    fig, axs = plt.subplots(1, 3, figsize=(12, 4))

    axs[0].set_title("Image")
    axs[0].imshow(img_np)
    axs[0].axis("off")

    axs[1].set_title("GT Mask")
    axs[1].imshow(mask_np, cmap="gray")
    axs[1].axis("off")

    axs[2].set_title("Predicted Mask")
    axs[2].imshow(pred_np, cmap="gray")
    axs[2].axis("off")

    plt.tight_layout()
    plt.show()

show_example()

# =========================================================
#  Export predictions, load best model, zip
# =========================================================

import shutil
from google.colab import files

print("\n=== EXPORT PREDICTIONS STAGE ===")
print("Using same DATASET_ROOT and DEFECT_SUBFOLDER as training.")
print("Checkpoint path:", CHECKPOINT_PATH)

# Reuse ROOT_DATA and dirs:
TRAIN_IMG_DIR  = os.path.join(ROOT_DATA, "train")
TRAIN_MASK_DIR = os.path.join(ROOT_DATA, "train-mask")
VAL_IMG_DIR    = os.path.join(ROOT_DATA, "val")
VAL_MASK_DIR   = os.path.join(ROOT_DATA, "val-mask")

print("Train images:", len(os.listdir(TRAIN_IMG_DIR)))
print("Train masks:",  len(os.listdir(TRAIN_MASK_DIR)))
print("Val images:",   len(os.listdir(VAL_IMG_DIR)))
print("Val masks:",    len(os.listdir(VAL_MASK_DIR)))

class DefectExportDataset(Dataset):
    """Dataset for exporting predictions without augmentation."""
    def __init__(self, img_dir, mask_dir):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.imgs = sorted([
            f for f in os.listdir(img_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ])

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        img_name = self.imgs[idx]
        img_path = os.path.join(self.img_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name)

        image = Image.open(img_path).convert("RGB")
        mask  = Image.open(mask_path).convert("L")

        # binarize mask
        mask_np = np.array(mask, dtype=np.uint8)
        mask_bin = (mask_np > 0).astype(np.uint8)  # 0/1

        return image, mask_bin, img_name

train_export_ds = DefectExportDataset(TRAIN_IMG_DIR, TRAIN_MASK_DIR)
val_export_ds   = DefectExportDataset(VAL_IMG_DIR,   VAL_MASK_DIR)

print("Export train samples:", len(train_export_ds))
print("Export val samples:",   len(val_export_ds))

# Rebuild model & load best weights
num_classes = 2  # background, defect

export_model = torchvision.models.segmentation.deeplabv3_resnet50(weights=None)
in_channels = export_model.classifier[-1].in_channels
export_model.classifier[-1] = nn.Conv2d(in_channels, num_classes, kernel_size=1)

ckpt_path = CHECKPOINT_PATH
state = torch.load(ckpt_path, map_location=device)

missing, unexpected = export_model.load_state_dict(state, strict=False)
print("Missing keys:", missing)
print("Unexpected keys:", unexpected)

export_model.to(device)
export_model.eval()
print("Loaded best model from:", ckpt_path)

def predict_mask_deeplab(img_pil):
    """
    img_pil: PIL RGB image
    returns: pred_np (H,W) in {0,1}
    """
    img_tensor = F.to_tensor(img_pil).unsqueeze(0).to(device)  # [1,3,H,W]
    with torch.no_grad():
        out = export_model(img_tensor)["out"]  # [1,2,H,W]
        pred = torch.argmax(out, dim=1)[0].cpu().numpy().astype(np.uint8)
    return pred

def save_predictions_for_dataset(dataset, split_name="train"):
    run_prefix = f"{EXP_PREFIX}_deeplab"

    out_mask_dir = os.path.join(
        ROOT_DATA, f"{run_prefix}_preds_{split_name}"
    )
    out_vis_dir  = os.path.join(
        ROOT_DATA, f"{run_prefix}_preds_{split_name}_vis"
    )
    os.makedirs(out_mask_dir, exist_ok=True)
    os.makedirs(out_vis_dir, exist_ok=True)

    n = len(dataset)
    print(f"Saving DeepLab predictions for {split_name} ({n} images)...")

    for idx in range(n):
        img_pil, mask_np, img_name = dataset[idx]
        pred_np = predict_mask_deeplab(img_pil)      # 0/1

        # ---- save predicted mask as 0/255 ----
        pred_img = Image.fromarray(pred_np * 255)
        pred_img.save(os.path.join(out_mask_dir, img_name))

        # ---- save visualization (Image / GT / Pred) ----
        img_np = np.array(img_pil)

        fig, axs = plt.subplots(1, 3, figsize=(11, 4))

        axs[0].set_title("Image")
        axs[0].imshow(img_np)
        axs[0].axis("off")

        axs[1].set_title("GT Mask")
        axs[1].imshow(mask_np, cmap="gray")
        axs[1].axis("off")

        axs[2].set_title("DeepLab Pred")
        axs[2].imshow(pred_np, cmap="gray")
        axs[2].axis("off")

        fig.tight_layout()
        fig.savefig(os.path.join(out_vis_dir, img_name), dpi=150)
        plt.close(fig)

        if (idx + 1) % 20 == 0 or (idx + 1) == n:
            print(f"  [{idx+1}/{n}] done")

    print(f"Finished {split_name}.")
    print("Masks dir:", out_mask_dir)
    print("Visuals dir:", out_vis_dir)
    return out_mask_dir, out_vis_dir

train_mask_dir, train_vis_dir = save_predictions_for_dataset(train_export_ds, "train")
val_mask_dir,   val_vis_dir   = save_predictions_for_dataset(val_export_ds,   "val")

def zip_and_download(folder_path, zip_base_name):
    zip_path = shutil.make_archive(zip_base_name, 'zip', folder_path)
    print("Created zip:", zip_path)
    files.download(zip_path)

run_prefix = f"{EXP_PREFIX}_deeplab"

# visual zips
zip_and_download(train_vis_dir, f"/content/{run_prefix}_preds_train_vis")
zip_and_download(val_vis_dir,   f"/content/{run_prefix}_preds_val_vis")

# raw mask zips 
zip_and_download(train_mask_dir, f"/content/{run_prefix}_preds_train")
zip_and_download(val_mask_dir,   f"/content/{run_prefix}_preds_val")

# =========================
# Total runtime
# =========================
end_time = time.time()
print(f"Total runtime: {end_time - start_time:.2f} seconds")
