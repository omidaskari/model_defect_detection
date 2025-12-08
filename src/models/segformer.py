import time
start_time = time.time()
# =======================================
# 0) Install deps 
# =======================================
!pip install -q torch torchvision transformers

# =======================================
# 1) Imports & setup
# =======================================
import os
import random
import numpy as np
from PIL import Image, ImageEnhance
import matplotlib.pyplot as plt

import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as Fnn

from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# =======================================
# CONFIG 
# =======================================
DATASET_ROOT = "/content/MacroDefects"    # parent folder of all macro/micro subsets
DEFECT_SUBFOLDER = "macro_2"             # e.g. "macro_0", "macro_1", "macro_2", "micro_0", ...
RUN_NAME = "segformer_b0_binary"         # short name for this model/run

CHECKPOINT_DIR = "/content/checkpoints"   # where to save model weights
PREDICTIONS_ROOT = "/content/predictions" # where to save prediction masks & visualizations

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
# 2) Paths 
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
# 3) Dataset with augmentation (binary masks)
# =======================================
class SegFormerDefectDataset(Dataset):
    def __init__(self, img_dir, mask_dir, train=True):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.train = train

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

        # binarize mask
        mask_np = np.array(mask, dtype=np.uint8)
        mask_bin = (mask_np > 0).astype(np.uint8)
        mask = Image.fromarray(mask_bin)

        if self.train:
            if random.random() < 0.5:
                image = image.transpose(Image.FLIP_LEFT_RIGHT)
                mask  = mask.transpose(Image.FLIP_LEFT_RIGHT)

            if random.random() < 0.5:
                angle = random.uniform(-5, 5)
                image = image.rotate(angle, resample=Image.BILINEAR)
                mask  = mask.rotate(angle, resample=Image.NEAREST)

            if random.random() < 0.8:
                factor = random.uniform(0.7, 1.3)
                image = ImageEnhance.Brightness(image).enhance(factor)
                factor = random.uniform(0.7, 1.3)
                image = ImageEnhance.Contrast(image).enhance(factor)

        return image, mask

train_dataset = SegFormerDefectDataset(TRAIN_IMG_DIR, TRAIN_MASK_DIR, train=True)
val_dataset   = SegFormerDefectDataset(VAL_IMG_DIR,   VAL_MASK_DIR,   train=False)

print("Train samples:", len(train_dataset))
print("Val samples:",   len(val_dataset))

# =======================================
# 4) SegFormer processor & model 
# =======================================
checkpoint = "nvidia/segformer-b0-finetuned-ade-512-512"

id2label = {0: "background", 1: "defect"}
label2id = {v: k for k, v in id2label.items()}

processor = AutoImageProcessor.from_pretrained(checkpoint)

model = SegformerForSemanticSegmentation.from_pretrained(
    checkpoint,
    num_labels=2,
    id2label=id2label,
    label2id=label2id,
    ignore_mismatched_sizes=True,
)

model.to(device)

# =======================================
# 5) Dataloaders
# =======================================
def segformer_collate_fn(batch):
    images = [b[0] for b in batch]
    masks  = [np.array(b[1], dtype=np.int64) for b in batch]

    inputs = processor(
        images=images,
        segmentation_maps=masks,
        return_tensors="pt",
    )
    return inputs

train_loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=True,
    num_workers=2,
    collate_fn=segformer_collate_fn
)
val_loader   = DataLoader(
    val_dataset,
    batch_size=4,
    shuffle=False,
    num_workers=2,
    collate_fn=segformer_collate_fn
)

# =======================================
# 6) Optimizer & metrics
# =======================================
optimizer = torch.optim.AdamW(model.parameters(), lr=6e-5, weight_decay=1e-4)

def compute_iou_segformer(logits, labels):
    logits_up = Fnn.interpolate(
        logits, size=labels.shape[-2:], mode="bilinear", align_corners=False
    )
    preds = logits_up.argmax(dim=1)

    pred_bin = (preds == 1)
    true_bin = (labels == 1)

    inter = (pred_bin & true_bin).sum().item()
    union = (pred_bin | true_bin).sum().item()
    if union == 0:
        return 1.0
    return inter / (union + 1e-6)

def compute_dice_segformer(logits, labels, eps=1e-6):
    logits_up = Fnn.interpolate(
        logits, size=labels.shape[-2:], mode="bilinear", align_corners=False
    )
    probs = torch.softmax(logits_up, dim=1)[:, 1, :, :]
    target_bin = (labels == 1).float()

    intersection = (probs * target_bin).sum(dim=(1, 2))
    union = probs.sum(dim=(1, 2)) + target_bin.sum(dim=(1, 2))
    dice = (2.0 * intersection + eps) / (union + eps)
    return dice.mean().item()

# =======================================
# 7) Training loop
# =======================================
num_epochs = 25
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
    batches = 0

    for batch in train_loader:
        pixel_values = batch["pixel_values"].to(device)
        labels       = batch["labels"].to(device)

        outputs = model(pixel_values=pixel_values, labels=labels)
        loss = outputs.loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        train_iou += compute_iou_segformer(outputs.logits, labels)
        batches += 1

    train_loss /= max(1, batches)
    train_iou  /= max(1, batches)

    # ---- VAL ----
    model.eval()
    val_loss = 0.0
    val_iou  = 0.0
    val_batches = 0

    with torch.no_grad():
        for batch in val_loader:
            pixel_values = batch["pixel_values"].to(device)
            labels       = batch["labels"].to(device)

            outputs = model(pixel_values=pixel_values, labels=labels)

            val_loss += outputs.loss.item()
            val_iou  += compute_iou_segformer(outputs.logits, labels)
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
            f"New BEST SegFormer at epoch {best_epoch} — "
            f"train IoU={best_train_iou:.3f}, val IoU={best_val_iou:.3f}, "
            f"combined={best_score:.3f}"
        )

    epoch_time = time.time() - epoch_start_time
    total_epoch_time += epoch_time

    print(
        f"Epoch {epoch+1}/{num_epochs} | "
        f"Train loss: {train_loss:.4f}, IoU: {train_iou:.3f} | "
        f"Val loss: {val_loss:.4f}, IoU: {val_iou:.3f}"
    )

total_train_time_sec = time.time() - train_start_time
avg_epoch_time_sec = total_epoch_time / num_epochs

print(
    f"Best epoch: {best_epoch}, "
    f"best train IoU: {best_train_iou:.3f}, "
    f"best val IoU: {best_val_iou:.3f}, "
    f"best combined score: {best_score:.3f}"
)
print("Saved at:", best_path)

# =======================================
# 7.5) Final metrics on best checkpoint
# =======================================
best_state = torch.load(best_path, map_location=device)
model.load_state_dict(best_state)
model.to(device)
model.eval()

def evaluate_and_time_segformer(model, loader):
    total_iou = 0.0
    total_dice = 0.0
    total_inf_time = 0.0
    total_images = 0
    batches = 0

    with torch.no_grad():
        for batch in loader:
            pixel_values = batch["pixel_values"].to(device)
            labels       = batch["labels"].to(device)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            outputs = model(pixel_values=pixel_values)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.time()

            logits = outputs.logits

            total_inf_time += (t1 - t0)
            total_images   += labels.size(0)

            total_iou  += compute_iou_segformer(logits, labels)
            total_dice += compute_dice_segformer(logits, labels)
            batches    += 1

    mean_iou = total_iou / max(1, batches)
    mean_dice = total_dice / max(1, batches)
    inf_time_ms = (total_inf_time / max(1, total_images)) * 1000.0
    fps = total_images / max(total_inf_time, 1e-6)
    return mean_iou, mean_dice, inf_time_ms, fps

final_iou, final_dice, inf_ms, fps = evaluate_and_time_segformer(model, val_loader)

total_train_time_min = total_train_time_sec / 60.0
avg_epoch_time_s = avg_epoch_time_sec

metrics_str = (
    f"Dataset root: {DATASET_ROOT}\n"
    f"Defect subset: {DEFECT_SUBFOLDER if DEFECT_SUBFOLDER else 'NONE'}\n"
    f"Experiment name: {EXP_PREFIX}\n"
    f"Architecture: SegFormer_B0\n"
    f"Train IoU (best epoch {best_epoch}): {best_train_iou:.4f}\n"
    f"Val IoU   (best epoch {best_epoch}): {final_iou:.4f}\n"
    f"Val Dice  (best epoch {best_epoch}): {final_dice:.4f}\n"
    f"Total Train Time (min): {total_train_time_min:.4f}\n"
    f"Avg Epoch Time (s): {avg_epoch_time_s:.4f}\n"
    f"Inference Time (ms per image, val): {inf_ms:.4f}\n"
    f"FPS (val): {fps:.4f}\n"
)

print("\n===== FINAL EXPERIMENT METRICS (SegFormer) =====")
print(metrics_str)

with open(METRICS_PATH, "w") as f:
    f.write(metrics_str)

print("Metrics saved to:", METRICS_PATH)

from google.colab import files

files.download(CHECKPOINT_PATH)
files.download(METRICS_PATH)
# =======================================
# 8) SAVE PREDICTIONS FOR TRAIN + VAL
# =======================================
import shutil


# Rebuild model & load best weights
best_model = SegformerForSemanticSegmentation.from_pretrained(
    checkpoint,
    num_labels=2,
    id2label=id2label,
    label2id=label2id,
    ignore_mismatched_sizes=True,
)
best_model.load_state_dict(torch.load(best_path, map_location=device))
best_model.to(device)
best_model.eval()

def predict_mask(img_pil, mask_np):
    inputs = processor(
        images=[img_pil],
        segmentation_maps=[mask_np],
        return_tensors="pt"
    )
    pixel_values = inputs["pixel_values"].to(device)

    with torch.no_grad():
        outputs = best_model(pixel_values=pixel_values)

    logits = outputs.logits
    logits_up = Fnn.interpolate(
        logits, size=mask_np.shape, mode="bilinear", align_corners=False
    )
    pred = logits_up.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
    return pred

def save_preds(dataset, split):
    out_mask_dir = os.path.join(
        PREDICTIONS_ROOT, f"{RUN_PREFIX}_segformer_preds_{split}"
    )
    out_vis_dir  = os.path.join(
        PREDICTIONS_ROOT, f"{RUN_PREFIX}_segformer_preds_{split}_vis"
    )

    os.makedirs(out_mask_dir, exist_ok=True)
    os.makedirs(out_vis_dir, exist_ok=True)

    for i in range(len(dataset)):
        img, mask = dataset[i]
        img_name = dataset.imgs[i]
        mask_np = np.array(mask, dtype=np.uint8)

        pred_np = predict_mask(img, mask_np)

        # Save mask
        Image.fromarray(pred_np * 255).save(os.path.join(out_mask_dir, img_name))

        # Visualization
        fig, axs = plt.subplots(1, 3, figsize=(12, 4))
        axs[0].imshow(img);      axs[0].set_title("Image"); axs[0].axis("off")
        axs[1].imshow(mask_np, cmap="gray"); axs[1].set_title("GT"); axs[1].axis("off")
        axs[2].imshow(pred_np, cmap="gray"); axs[2].set_title("Prediction"); axs[2].axis("off")
        fig.tight_layout()
        fig.savefig(os.path.join(out_vis_dir, img_name), dpi=150)
        plt.close(fig)

        if (i+1) % 20 == 0:
            print(f"[{i+1}/{len(dataset)}] saved")

    return out_mask_dir, out_vis_dir

train_mask_dir, train_vis_dir = save_preds(train_dataset, "train")
val_mask_dir,   val_vis_dir   = save_preds(val_dataset,   "val")

# ZIP and Download
def zip_and_download(folder, name):
    zip_path = shutil.make_archive(name, 'zip', folder)
    files.download(zip_path)

zip_and_download(train_mask_dir, f"/content/{RUN_PREFIX}_segformer_preds_train")
zip_and_download(train_vis_dir,  f"/content/{RUN_PREFIX}_segformer_preds_train_vis")
zip_and_download(val_mask_dir,   f"/content/{RUN_PREFIX}_segformer_preds_val")
zip_and_download(val_vis_dir,    f"/content/{RUN_PREFIX}_segformer_preds_val_vis")

print("All predictions exported successfully!")

# =========================
# Total runtime
# =========================
end_time = time.time()
print(f"Total runtime: {end_time - start_time:.2f} seconds")
