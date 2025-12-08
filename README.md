# Defect Segmentation on Macro/Micro Steel Datasets

This repository contains a collection of modern segmentation pipelines for **surface defect detection** on the `MacroDefects` and `MicroDefects` datasets.

It includes:

- **CNN baseline** – DeepLabv3-ResNet50 (binary segmentation)
- **Transformer baseline** – SegFormer-B0
- **SegDecNet family**
  - Official Mixed-SegDecNet (COMIND2021)
  - Lightweight SegDecNet-style variant
- **Micro-crack hybrid** – YOLOv8n (detection) + frequency-aware SegFormer-B0 (segmentation)

All training scripts log **IoU / Dice / FPS / training time** and export:

- Best model checkpoint (`.pth`)
- Metrics report (`*_metrics.txt`)
- Predicted masks and visualization triplets (Image / GT / Pred)

---

## 1. Repository structure

```text
.
├─ src/
│  ├─ models/
│  │  ├─ deeplabv3_resnet50.py         # DeepLabv3-ResNet50 wrapper
│  │  ├─ segformer_b0.py               # SegFormer-B0 wrapper (HF)
│  │  ├─ segdecnet_simplified.py       # Custom SegDecNet-style model
│  │  └─ micro_hybrid_yolov8_segformer.py  # YOLOv8 + SegFormer (micro cracks)
│  ├─ training/
│  │  ├─ train_deeplabv3.py
│  │  ├─ train_segformer.py
│  │  ├─ train_segdecnet_official.py
│  │  ├─ train_segdecnet_simplified.py
│  │  └─ train_micro_hybrid.py
│  ├─ data/
│  │  ├─ datasets.py          # Macro/Micro datasets
│  │  └─ transforms.py        # Common augmentations
│  └─ utils/
│     ├─ metrics.py           # IoU, Dice, FPS, timing helpers
│     ├─ visualization.py     # 3-panel visualizations
│     └─ yolo_utils.py        # mask→YOLO labels, crop builder
├─ configs/
│  ├─ deeplabv3_macro.yaml
│  ├─ segformer_macro.yaml
│  ├─ segdecnet_macro.yaml
│  └─ micro_hybrid.yaml
├─ experiments/
│  └─ (logs, metrics, checkpoints – optional)
├─ notebooks/
│  └─ demo_macro_micro.ipynb  # optional demos
├─ examples/
│  └─ sample_images/          # a few example images/masks
├─ README.md
├─ requirements.txt
├─ LICENSE
└─ .gitignore
