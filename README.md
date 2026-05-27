# VFM-HMIL: Hierarchical Multiple Instance Learning with Visual Foundation Model for Osteoporosis Fracture Risk Classification

This repository contains the official PyTorch implementation of the framework **VFM-HMIL** (Visual Foundation Model and Hierarchical Multiple Instance Learning) for predicting osteoporosis fracture risks using multi-bone radiographic analysis.

Our approach integrates **Self-Supervised Masked Image Modeling (MIM)** with a **Hierarchical Multiple Instance Learning (HMIL)** framework. By evaluating four key bone structures—**scapulae**, **clavicles**, **ribs**, and **thoracic spine**—from chest X-rays (CXRs), VFM-HMIL classifies fracture risks into four levels: *No Risk*, *Low Risk*, *High Risk*, and *Very High Risk*.

---

## 🌟 Method Overview

VFM-HMIL employs a two-stage hierarchical learning pipeline to capture localized features and clinical cross-bone relations:

1. **Self-Supervised Pretraining (SimMIM Stage)**: 
   - A Swin Transformer backbone is pretrained via masked image modeling (SimMIM) using a patch-based reconstruction task across multi-bone regions.
2. **Hierarchical Multiple Instance Learning (HMIL Stage)**:
   - **Intra-bone level**: An attention pooling layer aggregates local patch-level sequence features for each of the four bone types separately.
   - **Inter-bone level**: A Transformer encoder models the semantic interactions across different bones. A global attention pooling layer then fuses multi-bone features to produce the patient-level osteoporosis fracture risk classification.

---

## 📁 Repository Structure

```
VFM-HMIL/
├── README.md                       # Comprehensive project documentation
├── extract_features.py             # Script to extract offline Swin-backbone features
├── Models/                         # Core classification model and scripts
│   ├── dataset.py                  # Dataloader for sliding-window patch generation
│   ├── feature_dataset.py          # Dataloader for loading offline features
│   ├── mil_model.py                # Hierarchical MIL Attention model architecture
│   ├── resplit_train_valid.py      # Strategic train/validation set splitting tool
│   ├── train_offline_four.py       # Main training script for 4-class offline MIL
│   ├── test_external_four.py       # Evaluation script for external test sets
│   ├── train_domain_classifier.py  # Classifier for evaluating dataset domain gap
│   └── visualize_attention.py      # Generate Nature-style multi-panel attention heatmaps
├── SimMIM/                         # SimMIM self-supervised pretraining submodule
│   ├── config.py                   # Swin and ViT training configurations
│   ├── main_simmim.py              # Pretraining entry point
│   ├── models/                     # Swin/ViT architectures and reconstruction heads
│   └── configs/                    # Swin-Base pretraining configurations
├── PreProcessing/                  # Raw data and ROI preprocessing pipeline
│   ├── extract_masked_bones.py     # Crop ROIs from CXRs based on segmentation masks
│   ├── segment_chest_rois.py       # Segment CXRs using deep learning networks
│   ├── visualize_segmentation.py   # Overlay and inspect segmentation results
│   └── request_frax.py             # Fetch FRAX ten-year fracture risk metrics
└── Utils/                          # Helper scripts and generic tools
    ├── dcm2png.py / jpeg2png.py    # Formats converter for CXRs
    ├── combine_ribs.py             # Post-process segmentation masks for ribs
    ├── mask2patch.py               # Pre-compute patch positions
    ├── extract_scanner_attributes.py # Extract DICOM metadata from scanners
    └── calculate_median_dimensions.py # Statistics tool for patch crop sizes
```

---

## ⚙️ Installation & Requirements

Ensure you have a Python environment setup with GPU support. We recommend utilizing Conda:

```bash
conda create -n vfm-hmil python=3.10
conda activate vfm-hmil

# Install PyTorch (matching your CUDA version, e.g., CUDA 11.8)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install dependencies
pip install opencv-python pandas numpy scikit-learn tqdm tensorboard matplotlib openpyxl
```

---

## 🚀 Workflow Guide

Follow this step-by-step pipeline to run the VFM-HMIL workflow.

### 1. Data Preprocessing
Segment chest X-rays and extract bone ROIs:
```bash
# 1. Segment CXR parts
python PreProcessing/segment_chest_rois.py

# 2. Post-process rib masks
python Utils/combine_ribs.py

# 3. Crop masked bone regions (Scapulae, Clavicles, Ribs, Spine)
python PreProcessing/extract_masked_bones.py
```

### 2. SimMIM Self-Supervised Pretraining
To pretrain the Swin-Base encoder using SimMIM:
```bash
python SimMIM/main_simmim.py \
    --cfg SimMIM/configs/swin_base__100ep/simmim_pretrain__swin_base__img192_window6__100ep.yaml \
    --batch-size 64 \
    --data-path /path/to/pretrain/dataset
```

### 3. Offline Feature Extraction
Extract and cache the representations of local bone patches onto the disk to boost the downstream MIL training performance:
```bash
python extract_features.py \
    --cfg SimMIM/configs/swin_base__100ep/simmim_pretrain__swin_base__img192_window6__100ep.yaml \
    --pretrained SimMIM/output/simmim_pretrain/.../ckpt_epoch_99.pth \
    --data-path /path/to/dataset
```

### 4. Hierarchical MIL Training
Train the hierarchical MIL network using the extracted features:
```bash
# Configure directories inside train_offline_four.py, then execute:
python Models/train_offline_four.py --epochs 100 --lr 1e-4
```

### 5. Evaluation & External Validation
Evaluate the trained checkpoints on external validation splits:
```bash
# Predict classification results and export to Excel/report text files
python Models/test_external_four.py --checkpoint Models/output_weights/best_model.pth --split Test1 Test2
```

### 6. Nature-Style Attention Visualization
Generate publication-quality multi-panel attention maps showing localized risk contributions:
```bash
python Models/visualize_attention.py
```

For any issues or inquiries, please feel free to open a GitHub Issue or submit a Pull Request.
