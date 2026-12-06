# Pneumonia Detection from Chest X-Rays

A binary image-classification project that uses convolutional neural networks (CNNs) and transfer learning to classify chest X-ray images as **Normal** or **Pneumonia**.

## Project Overview

This notebook explores two approaches:

1. **Custom CNN** — a small sequential model with convolution, max-pooling, and dense layers.
2. **Transfer Learning with VGG16** — an ImageNet-pretrained VGG16 feature extractor with its base layers frozen and a binary-classification head.

Both models are trained and evaluated using the same dataset pipeline.

## Dataset

The notebook downloads the [Chest X-Ray Images (Pneumonia) dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) using the Kaggle API.

The expected directory structure is:

```text
chest_xray/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
├── val/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

## Requirements

The notebook is designed to run in **Google Colab** and uses:

- Python
- TensorFlow / Keras
- NumPy
- Matplotlib
- scikit-learn
- Seaborn
- Kaggle API

## How to Run

1. Open the notebook in Google Colab.
2. Install or upgrade the Kaggle package (the notebook includes this step).
3. Upload your Kaggle API token (`kaggle.json`) when prompted. Keep this file private and do not commit it to source control.
4. Run the dataset download and extraction cells.
5. Run the notebook cells in order to prepare the data, train both models, and evaluate them.

## Model and Training Details

- Input image size: **224 × 224**
- Batch size: **32**
- Pixel scaling: **1/255**
- Output: one sigmoid unit for binary classification
- Loss: binary cross-entropy
- Optimizer: Adam
- Training: **10 epochs** for each model
- VGG16: ImageNet weights, `include_top=False`, pretrained base frozen

## Evaluation

The notebook evaluates each model on the test set and plots training/validation accuracy and loss. It also generates a confusion matrix and a classification report (precision, recall, and F1-score).

Actual performance metrics are produced when the notebook is run; they are not specified in this README.

## Important Note

This project is for educational and experimental purposes only. It is **not a medical device** and must not be used to diagnose, rule out, or make treatment decisions about pneumonia. Clinical use requires rigorous validation and assessment by qualified medical professionals.
