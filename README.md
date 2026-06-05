# Histopathology Cancer Patch Classification

**Course:** PS26 – DSC01 Machine Learning | Phase 2  
**Student:** G.V Sujith  
**Date:** June 2026

-----

## What This Project Is About

This project uses deep learning to classify histopathology image patches as either cancerous or non-cancerous. The idea is to build a model that can look at a small patch of tissue and automatically decide if it contains cancer cells or not.

The project was built and run locally using **VS Code**. All training was done using TensorFlow with GPU acceleration.

-----

## Dataset

- **Name:** Histopathologic Cancer Detection (PatchCamelyon / PCam)
- **Source:** [Kaggle Competition](https://www.kaggle.com/competitions/histopathologic-cancer-detection/data)
- **Total images:** ~220,000 patches (96x96 pixels, RGB)
- **Classes:** Cancerous (1) and Non-Cancerous (0)
- **Subset used:** 40,000 images (20,000 per class) for balanced training

-----

## Project Structure

```
ml_phase2 Assignment/
├── main.py                  # Main training script
├── figures/                 # All generated charts and figures
│   ├── class_distribution.png
│   ├── sample_images.png
│   ├── Custom_CNN_curves.png
│   ├── confusion_matrix_Custom_CNN.png
│   ├── MobileNetV2_curves.png
│   ├── confusion_matrix_MobileNetV2.png
│   └── model_comparison.png
├── models/                  # Saved trained models
│   ├── best_cnn.keras
│   ├── best_mobilenet.keras
│   ├── cnn_histopathology.keras
│   └── mobilenet_histopathology.keras
└── README.md
```

-----

## Models Used

### 1. Custom CNN

A simple CNN built from scratch with 3 convolutional blocks followed by dense layers and dropout for regularization.

### 2. MobileNetV2 (Transfer Learning)

A pre-trained MobileNetV2 model with frozen base layers and a custom classification head added on top. Fine-tuning was also applied to the top 30 layers in a second training phase.

-----

## Results

|Model      |Test Accuracy|Test Loss|
|-----------|-------------|---------|
|Custom CNN |86.55%       |0.4652   |
|MobileNetV2|86.18%       |0.3200   |

Both models performed well. The custom CNN achieved slightly higher accuracy while MobileNetV2 had a lower loss value.

-----

## How to Run

### 1. Install dependencies

```
pip3 install tensorflow numpy pandas matplotlib seaborn scikit-learn
```

### 2. Download the dataset

- Go to [Kaggle](https://www.kaggle.com/competitions/histopathologic-cancer-detection/data)
- Download and unzip the dataset
- Place it in a folder called `dataset` inside the project folder

### 3. Run the script

```
python3 main.py
```

All figures will be saved to the `figures` folder automatically.

-----

## Problem Faced During Development

### Code was freezing when generating figures

When running the script in VS Code, the code would stop and freeze every time a chart was being generated. It would not move to the next step at all.

**Why it happened:**
By default, matplotlib tries to open an interactive popup window every time `plt.show()` is called. When running a `.py` script directly, this causes the code to pause and wait for the window to be manually closed before continuing. This was causing the freeze.

**How it was fixed:**
Two changes were made in `main.py`:

1. Added `matplotlib.use('Agg')` at the very top of the file, right after importing matplotlib. This tells matplotlib to use a non-interactive backend that saves figures directly to files instead of opening popup windows.

```python
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
```

1. Removed all `plt.show()` calls from the code since they are no longer needed.

After these two changes the code ran smoothly from start to finish without any freezing, and all figures were saved automatically to the `figures` folder.

-----

## Requirements

- Python 3.9+
- TensorFlow 2.16+
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn