# Leveraging Transfer Learning for Explainable Multi-Class Classification of Dermatological Conditions

This repository contains the codebase, documentation, and thesis materials for this project a robust, explainable deep learning framework designed for dermatological triage.

## Project Overview
Skin cancer presents a significant global health challenge, particularly in resource-constrained regions where specialized dermatologists are scarce. While automated triage systems offer a critical solution, existing deep learning models often act as "black boxes" and struggle with clinical safety (e.g., confidently misdiagnosing non-skin images).

**This study** proposes a heterogeneous deep learning ensemble framework to classify dermatoscopic images into seven disease categories using the **HAM10000 dataset**. 

## Key Features
*   **Mathematical Ensembling:** Synthesizes predictions from four architecturally diverse CNNs (VGG16, ResNet50, MobileNetV2, and EfficientNetB0) using a Random Forest Stacking Meta-Learner. The ensemble achieves a peak global accuracy of **89.52%** and a Macro F1-Score of **0.82**.
*   **Two-Layer Out-of-Distribution (OOD) Defense:** A deterministic mathematical rejection gate utilizing HSV masking, edge density, and Shannon Entropy thresholds. This ensures clinical safety by preventing the model from processing or diagnosing non-lesion inputs (e.g., calculators, furniture).
*   **Explainable AI (XAI):** Integration of **Gradient-weighted Class Activation Mapping (Grad-CAM)** provides clinicians with localized, visual evidence of the model's decision-making process.
*   **Class Imbalance Mitigation:** Utilizes Synthetic Minority Over-sampling Technique (SMOTE) and Categorical Focal Loss to address the severe majority bias of Melanocytic Nevi (NV) in the training data.
*   **Cloud-Optimized Web Application:** Deployed as an interactive Streamlit web application utilizing a RAM-optimized "Lazy Loading" architecture for efficient inference in constrained environments.

## Live Demo
The clinical web application is deployed and accessible via Hugging Face Spaces:
**[Grad-CAM Derm AI Triage on Hugging Face](https://huggingface.co/spaces/GammaCube/gradcam-derm-ai-triage)**

## Tech Stack
*   **Deep Learning:** TensorFlow / Keras
*   **Computer Vision:** OpenCV
*   **Data Processing:** NumPy, Pandas, Scikit-Learn, Imbalanced-Learn (SMOTE)
*   **Web Framework:** Streamlit
*   **Deployment:** Hugging Face Spaces

## Repository Structure
*   `docs/`: Contains the complete Final Year Project Thesis (V10), defense presentations, manuscripts, and architectural diagrams.
*   `training/`: Scripts and notebooks for data preprocessing, augmentation, and model training.
*   `webapp/`: Source code for the Streamlit web application, including OOD validation scripts and the Grad-CAM visualization pipeline.
*   `testing_samples/`: Sample images for evaluating the model.

## Authors
This project was submitted in partial fulfillment of the requirement for BSc Data Science and Analytics at the **Ghana Communication Technology University**.

**Anthony Opoku-Acheampong**
*   LinkedIn: [https://linkedin.com/in/anthony-opoku-acheampong](https://linkedin.com/in/anthony-opoku-acheampong)
*   GitHub: [https://github.com/tony-stone-code](https://github.com/tony-stone-code)

**Jerome Andy Xatse**  
**Kennedy Nesta Coffie**

**Supervisor:** Dr. Justice Williams Asare

---
*Disclaimer: This tool is intended for academic research and triage support. It is not a substitute for professional medical diagnosis.*
