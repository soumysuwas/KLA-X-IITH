# Blind Image Restoration: KLA AI Hack x IIT Hyderabad 2026

This repository contains the complete implementation, training routines, and ensembling strategies for **Blind Image Restoration** developed during and after the **KLA AI Hack x IIT Hyderabad 2026** hackathon. 

The goal of the competition is to reverse a complex, compound, and randomly ordered degradation pipeline (blur, speckle noise, additive Gaussian noise, and downsampling) to restore low-resolution corrupted images to high-resolution clean ground truth images.

---

## 📖 Table of Contents
1. [Competition Overview & Objectives](#-competition-overview--objectives)
2. [Dataset Specifications & Quirk](#-dataset-specifications--quirk)
3. [Summary of Top Methods & Results](#-summary-of-top-methods--results)
4. [Detailed Breakdown of Methods](#-detailed-breakdown-of-methods)
   - [Method 1: WinX (SwinIR-M) — 1st Place Approach](#method-1-winx-swinir-m--1st-place-approach)
   - [Method 2: Noobsters (HAT-Large) — 2nd Place Approach](#method-2-noobsters-hat-large--2nd-place-approach)
   - [Method 3: Super Restormer (Data-Augmented Transformer)](#method-3-super-restormer-data-augmented-transformer)
   - [Method 4: NAFNet-Base (Stable Loss CNN)](#method-4-nafnet-base-stable-loss-cnn)
   - [Method 5: Extreme Multi-Model Ensemble](#method-5-extreme-multi-model-ensemble)
5. [Dataset Setup](#📂-dataset-setup)
6. [Modal Cloud Execution Guide](#☁️-modal-cloud-execution-guide)
7. [Submitting to Kaggle](#-submitting-to-kaggle)

---

## 🔍 Competition Overview & Objectives

In coherent imaging systems (e.g., medical ultrasound, synthetic aperture radar, or advanced semiconductor inspection), image degradation is a compound effect. The forward corruption pipeline is a stochastic composition of:
1. **Spatial Blur:** 2D Gaussian kernel convolution ($\sigma \in [0.5, 2.0]$), acting as a low-pass filter that smooths textures and destroys sharp edges.
2. **Multiplicative Speckle Noise:** Skewed Gamma-like noise where pixel intensities are multiplied by a random variable, introducing high local variance.
3. **Additive Gaussian Noise:** Sensor-level noise independent of signal intensity.
4. **Spatial Resolution Down-sampling:** Physical size reduction from $256 \times 256$ to $128 \times 128$ (2x downsampling) via pixel pooling or area averaging.

### The "Many-to-One" Challenge
Crucially, **the corruption operators are applied in a randomized, non-commutative sequence**. For example, one image might be blurred and then downsampled, while another might be speckle-corrupted first and then blurred. This means restoration models cannot simply learn to reverse a static sequence; they must build a robust, invariant feature space capable of decoupling overlapping artifacts.

---

## 📊 Dataset Specifications & Quirk

* **Training Set:** 3,200 paired data samples (Ground Truth + Degraded).
* **Test Set:** 400 degraded samples. Half (200) are drawn from the training distribution; the other half (200) are out-of-distribution (OOD) data to test robustness.
* **Dimensions:** Ground Truth (GT) is $256 \times 256$ pixels; Degraded (NoisyLR) is $128 \times 128$ pixels.
* **The Crucial Intensity Quirk:** Ground Truth images strictly range between $[0, 1]$. However, because **speckle noise is multiplicative**, pixel values in the degraded images frequently exceed the standard $[0, 1]$ boundaries. **Do not clip these values during training!** The values exceeding $1.0$ contain indispensable statistical priors that neural networks use to decouple the noise distribution from the underlying spatial structure. 

---

## 🏆 Summary of Top Methods & Results

| Method | Backbone Architecture | Primary Loss & Augmentations | Leaderboard / Validation Score | Key Script |
| :--- | :--- | :--- | :--- | :--- |
| **Method 1: WinX** | SwinIR-M (6 blocks, 180 dim) | Hybrid Loss (Charb+SSIM+Edge), 3-Phase Scheduling, Native TTA | **1st Place (0.935+)** | [`winx_swinir.py`](file:///Users/suwas/Desktop/Antigravity/KLAxIITH/kla-iith-image-restoration/winx_swinir.py) |
| **Method 2: Noobsters** | HAT-Large (12 blocks, 180 dim) | Composite Loss (Charb+MS-SSIM+FFT), 8-Fold TTA, Tiled Inference | **2nd Place (0.928+)** | [`noobsters_hat.py`](file:///Users/suwas/Desktop/Antigravity/KLAxIITH/kla-iith-image-restoration/noobsters_hat.py) |
| **Method 3: Super Restormer** | Restormer-Base (Channel-Attention ViT) | Charbonnier Loss, 3x Synthetic Augmentations, CutBlur, MixUp | **0.920+** | [`super_restormer.py`](file:///Users/suwas/Desktop/Antigravity/KLAxIITH/kla-iith-image-restoration/super_restormer.py) |
| **Method 4: NAFNet-Base** | NAFNet-Base (116M params) | Stable Loss ($0.85\text{ Charb} + 0.15\text{ SSIM}$), Real pairs only | **0.902+** | [`modal_app.py`](file:///Users/suwas/Desktop/Antigravity/KLAxIITH/kla-iith-image-restoration/modal_app.py) |
| **Method 5: Extreme Ensemble** | Multi-Model Stacked Average | Combines Restormer-Large, NAFNet-Large, and Restormer-Aug | **0.898+** | [`ensemble_preds.py`](file:///Users/suwas/Desktop/Antigravity/KLAxIITH/kla-iith-image-restoration/ensemble_preds.py) |

---

## 🛠️ Detailed Breakdown of Methods

### Method 1: WinX (SwinIR-M) — 1st Place Approach
* **Architecture:** SwinIR (Swin Transformer-based Image Restoration). Uses shifted window self-attention to capture long-range dependencies efficiently. Configured with 6 residual Swin Transformer blocks (RSTB), embed dimension 180, and 6 attention heads.
* **3-Phase Training Schedule:**
  1. *Phase 1:* Trained on 64px patches using both real pairs and synthesized data (Gaussian/Speckle/Mixed noise applied to GT).
  2. *Phase 2:* Fine-tuned on larger 128px patches with real + synthetic data.
  3. *Phase 3:* Fine-tuned on 128px patches using **real pairs only** to closely match the test distribution.
* **Loss Function:** Hybrid Loss ($0.70 \times \text{Charbonnier} + 0.20 \times \text{SSIM} + 0.10 \times \text{Edge L1}$) to recover fine structures, sharp edges, and structural layouts.
* **Inference Strategy:** 8-fold Test-Time Augmentation (TTA) (4 rotations $\times$ 2 flips).
* **Leaderboard Post-Processing:** Applies an **Unsharp Mask** ($0.25$ amount, $1.0$ sigma) to sharpen high-frequency transitions directly on SwinIR's outputs.

### Method 2: Noobsters (HAT-Large) — 2nd Place Approach
* **Architecture:** Hybrid Attention Transformer (HAT). Overcomes SwinIR's local window limitations by integrating Channel Attention blocks into the transformer, fusing local and global representation learning. Scaled to a "large" variant with 12 blocks.
* **Synthetic Modeling:** Uses Box Downsampling (2x) and a Gamma Noise sampler ($L \in [12.0, 50.0]$) to dynamically synthesize speckle degradations on-the-fly.
* **Loss Function:** Composite Loss ($1.0 \times \text{Charbonnier} + 0.2 \times \text{MS-SSIM} + 0.05 \times \text{FFT L1 loss}$). The Fast Fourier Transform (FFT) loss directly penalizes discrepancies in the frequency domain, preventing blurry restoration.
* **Tiled TTA Inference:** To avoid memory limitations (OOM), performs a tiled inference pass with a Hann window overlap filter. This merges tiles seamlessly, eliminating edge-seam artifacts.

### Method 3: Super Restormer (Data-Augmented Transformer)
* **Architecture:** Restormer backbone. Computes self-attention across channels instead of space, which scales linearly $O(N)$ with image resolution rather than quadratically $O(N^2)$.
* **Training & Optimization:** Started from a fast baseline and trained for 460 epochs with Cosine Annealing and Warm Restarts (SGDR) on H100 GPUs.
* **Augmentations:** Uses an aggressive **3x synthetic ratio** (generating 3 synthetic pairs per 1 real pair), paired with **CutBlur** (pasting ground-truth patches into low-resolution inputs) and batch-level **MixUp** to heavily regularize the model.
* **Stabilization:** Restricted entirely to Charbonnier + Perceptual Loss. (SSIM loss during training caused gradient collapse due to speckle outliers).

### Method 4: NAFNet-Base (Stable Loss CNN)
* **Architecture:** Nonlinear Activation Free Network (NAFNet). Rather than using costly activations (GELU/ReLU), it uses a simple gating mechanism (SimpleGate: multiplying split channel maps) and simplified channel attention. Highly memory-bandwidth efficient.
* **Configuration:** Base variant with 64 channels, 12 middle blocks (compared to 32 channels and 1 block in NAFNet-Small).
* **Optimization:** Fuses Charbonnier and SSIM losses into a static Stable Loss ($0.85\text{ Charb} + 0.15\text{ SSIM}$) to directly maximize leaderboard metrics from epoch 1.
* **Data Strategy:** Trained on **real pairs only** with zero synthetic data. This preserves the exact noise distribution and prevents domain shift during evaluation.

### Method 5: Extreme Multi-Model Ensemble
* **Strategy:** Capitalizes on model diversity (CNNs vs. Transformers). 
* **Model Stack:**
  1. Restormer-Large (ffn expansion 2.66, 64 dim, block depth [4, 6, 6, 8]) trained with MixUp.
  2. NAFNet-Large (64 width, enc depth [2, 2, 4, 8], dec depth [2, 2, 2, 2]) trained with MixUp.
  3. Restormer-Base trained with extreme synthetic data.
* **Ensembling:** Generates predictions from all models using 8-fold TTA and averages the predictions. Averages out individual model biases, yielding a robust submission.

---

## 📂 Dataset Setup

The dataset is hosted on Kaggle. You can fetch it using the Kaggle CLI:

```bash
# 1. Download the competition dataset zip
kaggle competitions download -c kla-ai-hack-x-iit-h-2026

# 2. Extract the dataset
unzip kla-ai-hack-x-iit-h-2026.zip -d ./data
```

### Expected Data Layout:
```
./data/
├── train/
│   └── train/
│       ├── GT/         # Clean high-res 256x256 grayscale (.npy)
│       └── NoisyLR/    # Corrupted low-res 128x128 grayscale (.npy)
└── Test_NoisyLR/
    └── NoisyLR/        # Corrupted test images 128x128 (.npy)
```

---

## ☁️ Modal Cloud Execution Guide

Training high-capacity image restoration models requires high-memory GPUs (A100/H100). All training and inference tasks are configured to run on the [Modal](https://modal.com/) cloud.

### 1. Installation & Environment Setup
Initialize your environment and authenticate your Modal account:
```bash
pip install -r requirements.txt
modal setup
```

### 2. Prepare the Modal Volume
Create a persistent volume and upload the dataset:
```bash
# Create the persistent storage volume
modal volume create klaxiith

# Upload your downloaded data directory to the volume
modal volume put klaxiith ./data/ /
```

### 3. Run WinX (SwinIR-M - 1st Place)
To train and run inference for the 1st place SwinIR model:
```bash
# Start 3-phase training
modal run winx_swinir.py

# Predictions will be saved to submission_winx in the volume
```

### 4. Run Noobsters (HAT-Large - 2nd Place)
To train and run inference for the 2nd place Hybrid Attention Transformer model:
```bash
# Start HAT-L training + inference
modal run noobsters_hat.py

# Predictions will be saved to submission_noobsters in the volume
```

### 5. Run Super Restormer & NAFNet-v2
To run training and inference loops for the self-trained transformer and activation-free CNNs:
```bash
# Train NAFNet-v2 (Base)
modal run modal_app.py::launch_nafnet_v2

# Train Super Restormer (H100, 300 epochs)
modal run super_restormer.py::launch_super

# Run TTA inference for NAFNet-v2
modal run modal_app.py::run_inference_nafnet_v2

# Run TTA inference for Super Restormer
modal run super_restormer.py::infer_super
```

### 6. Run Ensembles
To average predictions from multiple checkpoints:
```bash
# Ensemble the extreme models (Restormer-Large, NAFNet-Large, Restormer-Base-Aug)
modal run extreme_runs.py::run_ensemble
```

---

## 📦 Submitting to Kaggle

Once inference is complete, download the predictions from the Modal volume and package them into the base64-encoded CSV format required by Kaggle.

```bash
# 1. Download predictions from the volume (e.g., winx predictions)
modal volume get klaxiith submission_winx/ ./predictions/winx

# 2. Package predictions into submission.csv
python submit_kaggle.py --pred-dir ./predictions/winx --output submission.csv
```

### Packager Features:
* **Automatic Clipping:** Ensures pixel values are clipped to $[0.0, 1.0]$ before submission.
* **Shape Validation:** Fails loudly if predictions are not exactly $256 \times 256$ float32.
* **NaN/Inf Check:** Verifies that no invalid floating-point values are present.
* **Base64 Encoding:** Encodes the `.npy` files into the base64 string format for Kaggle evaluation.

---

### 🛡️ Core Authors & References
* **SwinIR Backbone:** Liang et al., *SwinIR: Image Restoration Using Swin Transformer* (ICCVW 2021)
* **HAT Backbone:** Chen et al., *Activating More Pixels in Image Super-Resolution Transformer* (CVPR 2023)
* **NAFNet Architecture:** Chen et al., *Simple Baselines for Image Restoration* (ECCV 2022)
* **Restormer Architecture:** Zamir et al., *Restormer: Efficient Transformer for High-Resolution Image Restoration* (CVPR 2022)
