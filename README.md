
# 🌿 PlantLeafNet
### Advanced Plant Disease Detection Using Transfer Learning and Optimization

## 📌 Project Overview

PlantLeafNet is a deep learning-based plant disease detection system that identifies plant diseases from leaf images using transfer learning.

The project uses two pretrained CNN architectures, MobileNetV2 and EfficientNetB0, and compares their performance.

An interactive Streamlit application allows users to upload leaf images and receive disease predictions with confidence scores and Grad-CAM visual explanations.

## 🎯 Objectives

- Detect plant diseases from leaf images.
- Compare pretrained deep learning architectures.
- Improve model performance through fine-tuning.
- Apply model quantization for lightweight deployment.
- Provide visual explanations using Grad-CAM.
- Deploy an interactive application using Streamlit.

## 📂 Dataset

- Dataset: PlantVillage
- Total images: 54,305
- Number of classes: 38
- Image dimensions: 256 × 256
- Training: 70%
- Validation: 15%
- Testing: 15%

The dataset is not included in this repository.

## 🧠 Models Used

1. MobileNetV2
2. EfficientNetB0

Both models use ImageNet pretrained weights and transfer learning.

## 📊 Model Performance

| Metric | MobileNetV2 | EfficientNetB0 |
|---|---:|---:|
| Test Accuracy | 97.75% | 98.11% |
| Macro F1-score | 97.16% | 97.46% |
| Quantized Accuracy | 97.48% | 98.08% |

EfficientNetB0 achieved the best overall test performance.

## ⚡ Model Optimization

Dynamic-range quantization was applied to both models.

| Model | Original Size | Quantized Size |
|---|---:|---:|
| MobileNetV2 | 23.79 MB | 2.46 MB |
| EfficientNetB0 | 28.15 MB | 4.40 MB |

## 🚀 Application Features

- Leaf image upload.
- Prediction across 38 plant disease classes.
- Confidence score display.
- Adjustable confidence threshold.
- Grad-CAM visual explanation.

## 🛠️ Technologies Used

- Python
- TensorFlow / Keras
- MobileNetV2
- EfficientNetB0
- NumPy
- OpenCV
- Matplotlib
- Streamlit
- TensorFlow Lite
- Google Colab
- Cloudflare Tunnel

## ▶️ Run the Application

Install the dependencies:

```bash
pip install -r requirements.txt
