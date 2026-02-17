# 🧠 Image-Based Wafer Defect Classification using CNN

This project implements an **end-to-end Convolutional Neural Network (CNN)** pipeline to **detect and classify semiconductor wafer defect patterns** using the **LSWMD / WM-811K wafer map dataset**.

The goal is to automatically identify **failure patterns** (e.g., center defects, edge rings, scratches) from **die-level wafer maps**, which is a common and critical task in **silicon semiconductor manufacturing and yield analysis**.

---

## 📌 Project Overview

* **Input**: Wafer maps (2D grids where each cell represents a die)
* **Output**: Defect / failure type classification
* **Approach**:

  * Preprocess legacy wafer map data
  * Resize variable-size wafer maps to a fixed resolution
  * Train a CNN for multi-class classification
  * Evaluate using accuracy, confusion matrix, and classification report

This project focuses on **practical ML engineering**, handling:

* Legacy pickle formats
* Non-uniform input sizes
* Class imbalance
* Realistic data preprocessing challenges

---

## 🧪 Dataset

This project uses the **WM-811K / LSWMD (Labelled Semiconductor Wafer Map Dataset)**.

### 🔗 Dataset download (REQUIRED)

You **must manually download the dataset** from Kaggle:

👉 **[https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map/data](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map/data)**

After downloading:

1. Extract the files
2. Place `LSWMD.pkl` in the root directory of this project

```text
project-root/
│── cnn_lswmd_80_20_fixed.py
│── LSWMD.pkl
│── requirements.txt
│── README.md
```

⚠️ The dataset is **not included** in this repository due to licensing and size constraints.

---

## 📊 Dataset Schema

After loading, the dataset contains the following columns:

| Column Name      | Description                               |
| ---------------- | ----------------------------------------- |
| `waferMap`       | 2D NumPy array representing the wafer map |
| `dieSize`        | Size of the die grid                      |
| `lotName`        | Manufacturing lot identifier              |
| `waferIndex`     | Wafer ID                                  |
| `trianTestLabel` | Original train/test flag (not used here)  |
| `failureType`    | Defect class label (target)               |

---

## 🧠 Defect Classes

Common defect types include:

* Center
* Edge-Ring
* Edge-Loc
* Scratch
* Donut
* Local
* Random
* Near-Full
* None

Each defect corresponds to **real silicon fabrication process issues** such as lithography errors, etching non-uniformity, mechanical handling damage, or contamination.

---

## 🏗️ Model Architecture

The model is a **custom CNN** designed for wafer map geometry:

* 3 convolutional blocks (Conv → ReLU → MaxPool)
* Fully connected classifier
* Dropout for regularization
* Softmax output for multi-class classification

This architecture is lightweight, interpretable, and well-suited for **52×52 wafer maps**.

---

## ⚙️ Requirements

### 🐍 Python

* **Python 3.10.x (mandatory)**

  > Newer versions (e.g., Python 3.12) are not compatible with the legacy dataset format.

### 📦 Python Dependencies

Create a `requirements.txt` with:

```txt
numpy==1.26.4
pandas==1.5.3
scikit-learn==1.3.2
matplotlib==3.8.2
opencv-python<4.9
torch>=2.0
torchvision>=0.15
```

Install all dependencies:

```bash
pip install -r requirements.txt
```

---

## 🛠️ Environment Setup

### 1️⃣ Create and activate a virtual environment

```bash
python3.10 -m venv wafer_env
source wafer_env/bin/activate
```

### 2️⃣ Verify Python version

```bash
python --version
```

Expected:

```text
Python 3.10.x
```

---

## ▶️ How to Run

Once the dataset and dependencies are ready:

```bash
python cnn_lswmd_80_20_fixed.py
```

The script will:

* Load and preprocess the dataset
* Resize wafer maps to a fixed size
* Train a CNN using an 80/20 train-test split
* Print classification metrics
* Display a confusion matrix
* Save the trained model to disk

---

## 📈 Output Artifacts

After training, you will get:

* `wafer_cnn_80_20.pth` → trained CNN model
* Console metrics (accuracy, precision, recall, F1-score)
* Confusion matrix visualization
* `label_classes.npy` → class index mapping

---

## 🧠 Why CNNs for Wafer Maps?

Wafer defects are **spatial patterns** (rings, lines, clusters).
CNNs naturally capture:

* Local geometry
* Translational invariance
* Hierarchical spatial features

This makes them the **industry-standard choice** for wafer defect classification.

---

## 🎯 Project Highlights (Resume-Ready)

* Built an end-to-end CNN pipeline for semiconductor defect classification
* Handled real-world dataset issues (legacy formats, variable input sizes)
* Applied stratified 80/20 train-test split
* Implemented robust preprocessing and evaluation
* Focused on practical ML engineering over toy examples

---

## 🚀 Possible Extensions

* Class-weighted loss for imbalance handling
* Grad-CAM / saliency maps for explainability
* Unsupervised anomaly detection using autoencoders
* Comparison with classical ML baselines
* Deployment-ready inference pipeline

---

## 📜 License & Dataset Notice

* Code: Open for educational and research use
* Dataset: Provided by Kaggle (see dataset page for license terms)

---

### ✅ Final Note

This project is designed to reflect **real semiconductor ML workflows**, not just model training.
If you can run this end-to-end, you’ve already solved many problems that appear in real industry ML systems.

---
