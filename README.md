# ⚡ Fine-Tuning Segment Anything Model (SAM) with LoRA

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/LoRA-PEFT-blue?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Computer_Vision-SAM-brightgreen?style=for-the-badge" />
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge" />
</p>

An efficient pipeline for fine-tuning Meta's **Segment Anything Model (SAM)** on custom domain datasets using **Low-Rank Adaptation (LoRA)** and MONAI loss functions.

---

## 🌟 Key Features

- **Parameter-Efficient Fine-Tuning (PEFT):** Leverages LoRA rank decomposition on SAM image encoder attention layers to minimize trainable parameters and GPU memory consumption.
- **Custom Dataset Integration:** Flexible data preprocessing pipeline with automatic COCO/JSON annotation conversion to segmentation masks.
- **Loss Formulation:** Combined Dice Loss & Cross-Entropy for robust boundary segmentation.
- **Evaluation & Inference App:** Built-in evaluation scripts and interactive demo interface.

---

## 📂 Project Structure

```bash
├── config.yaml              # Hyperparameters, checkpoint paths, and training configuration
├── train.py                 # Core LoRA fine-tuning training loop
├── inference_eval.py        # Model evaluation & metric computation (IoU, Dice)
├── inference_plots.py       # Visual comparison & overlay plots
├── transform_to_mask.py     # Annotation preprocessing & mask generation
├── app.py                   # Interactive UI demo application
├── lora_weights/            # Saved LoRA checkpoints
└── dataset/                 # Train / Test dataset splits
```

---

## 🚀 Quick Start

### 1. Installation

Ensure you have Python 3.10+ installed:

```bash
git clone https://github.com/NamPham2124/finetuneSAM.git
cd finetuneSAM
pip install -r requirements.txt # or poetry install
```

### 2. Download SAM Weights

Download the ViT-B base checkpoint:
```bash
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
```

### 3. Training with LoRA

Configure your parameters in `config.yaml` and start training:

```bash
python train.py
```

### 4. Evaluation & Visualization

Run inference and visualize results:

```bash
python inference_eval.py
python inference_plots.py
```

---

## 📊 Results & Visualization

| Original Image | Ground Truth | SAM Zero-Shot | SAM + LoRA (Ours) |
|:---:|:---:|:---:|:---:|
| Visual Input | Target Mask | Base Prediction | Fine-tuned Prediction |

---

## 📜 License

This project is licensed under the MIT License.
