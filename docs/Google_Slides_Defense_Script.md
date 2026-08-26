# X-Skin Final Year Project: 3-Person Defense Presentation Script

This document is optimized for **Google Slides**. It perfectly divides the 12 slides equally among your 3 team members (4 slides each) so everyone gets equal speaking time. It also includes smooth "hand-off" transitions between speakers.

---

## 🎙️ SPEAKER 1: The Foundation (Context & Data)
*Speaker 1's job is to hook the audience, explain the medical problem, and introduce the dataset.*

### Slide 1: Title Slide
*   **Visuals:** Project Title: "X-Skin: A Heterogeneous Deep Learning Ensemble for Dermatoscopic Skin Lesion Classification". Names of Speaker 1, Speaker 2, and Speaker 3.
*   **Speaker 1 Notes:** "Good morning, respected committee members. My name is [Your Name], and joining me are my colleagues [Name 2] and [Name 3]. Today we are presenting our Final Year Project, 'X-Skin'. Our research focuses on bridging the healthcare gap in West Africa by using AI to detect skin cancer quickly and safely using only a mobile device."

### Slide 2: The Problem Statement
*   **Visuals:** Bullet points: Severe shortage of dermatologists in West Africa. Late-stage melanoma has a high mortality rate. Early detection saves lives but requires specialist equipment.
*   **Speaker 1 Notes:** "The core problem we are solving is a critical shortage of medical specialists. In many parts of West Africa, getting an appointment with a dermatologist takes months. Skin cancers like Melanoma are highly aggressive—if caught early, survival rates are near 99%, but late-stage cases are frequently fatal. We wanted to build a tool that empowers general practitioners to triage dangerous lesions instantly."

### Slide 3: The Dataset & The Imbalance Challenge
*   **Visuals:** HAM10000 Dataset logo. A pie chart showing 67% NV (Nevus) vs tiny slivers for rare cancers like DF (Dermatofibroma).
*   **Speaker 1 Notes:** "To train our AI, we used the HAM10000 dataset, containing over 10,000 dermatoscopic images across 7 disease classes. However, this dataset is severely imbalanced. 67% of the images are common, harmless moles called Nevi. If we trained a standard model on this data, it would lazily guess 'Nevus' every time and completely miss the actual cancers."

### Slide 4: Tackling Imbalance
*   **Visuals:** Graphics for "SMOTE" (Synthetic Minority Over-sampling) and "Categorical Focal Loss".
*   **Speaker 1 Notes:** "To stop the model from ignoring rare cancers, we used two interventions. First, we applied SMOTE to algorithmically generate synthetic data points for our minority classes. Second, we used 'Categorical Focal Loss', which aggressively penalizes the AI when it misdiagnoses a rare cancer. This forces the model to learn the subtle features of Melanoma. 
**[TRANSITION]:** *I will now pass it to [Speaker 2's Name] to discuss the deep learning architecture we built on top of this data.*"

---

## 🎙️ SPEAKER 2: The Architecture & Safety (Deep Learning)
*Speaker 2 handles the heavy AI/Machine Learning concepts.*

### Slide 5: The Baseline CNN Architectures
*   **Visuals:** Logos/Icons for VGG16, ResNet50, MobileNetV2, and EfficientNetB0.
*   **Speaker 2 Notes:** "Thank you, [Speaker 1]. Rather than relying on just one AI, we trained four entirely different Convolutional Neural Networks. We used VGG16 for its deep feature extraction; ResNet50 for its residual skip-connections; MobileNetV2 for mobile efficiency; and EfficientNetB0 for compound scaling. By training diverse architectures, we ensured they all had different strengths and blind spots."

### Slide 6: The Core Innovation: Mathematical Ensembling
*   **Visuals:** Diagram showing the 4 models feeding into a "Meta-Learner" (Random Forest) to output a single prediction.
*   **Speaker 2 Notes:** "Our core innovation was realizing that a single model is not safe enough for clinical use. We built a 'Stacking Ensemble'. Instead of just averaging the predictions, we feed the outputs of all four networks into a Random Forest Meta-Learner. This Meta-Learner acts like a Chief Medical Officer—it learns which AI to trust. If MobileNet struggles with a specific lesion, the Random Forest learns to ignore it and trust ResNet instead."

### Slide 7: Patient Safety: Out-of-Distribution (OOD) Gates
*   **Visuals:** Flowchart: Image Uploaded -> (Confidence < 70% OR Entropy > 1.2) -> REJECT: Not a valid skin lesion.
*   **Speaker 2 Notes:** "A major flaw in most medical AI is that if you upload a picture of a human face, it will confidently diagnose it with a skin disease because the math forces a guess. To ensure clinical safety, we engineered an Out-of-Distribution Rejection Gate. Before showing a diagnosis, we check the Shannon Entropy. If the model is mathematically confused, or if confidence drops below 70%, the app safely rejects the image rather than providing a dangerous false diagnosis."

### Slide 8: Trust & Explainable AI (XAI)
*   **Visuals:** A picture of a skin lesion next to its Grad-CAM heatmap overlay.
*   **Speaker 2 Notes:** "Doctors cannot trust a 'black box'. To solve this, we integrated Grad-CAM into our pipeline. Grad-CAM traces the neural network's decision backwards and generates a heatmap over the image. This proves to the doctor exactly which pixels the AI was looking at. If the heatmap highlights the irregular border of the lesion, the doctor knows the AI's reasoning is medically sound.
**[TRANSITION]:** *I will now pass it to [Speaker 3's Name] to discuss our predictive results and the web deployment.*"

---

## 🎙️ SPEAKER 3: The Results & Impact (Deployment)
*Speaker 3 brings it home by showing the final accuracy, the web app, and concluding the defense.*

### Slide 9: Predictive Results
*   **Visuals:** A table highlighting the Stacking Ensemble achieving **89.52% Accuracy** and **0.82 Macro F1-Score**.
*   **Speaker 3 Notes:** "Thank you, [Speaker 2]. Our empirical results proved our ensemble theory. Our best single model, ResNet50, achieved 86.4% accuracy. However, our Random Forest Stacking Ensemble pushed this to 89.52%. More importantly, our Macro F1-Score—which measures how well the model detects rare classes—jumped to 0.82. By ensembling, we successfully reduced the false negative rate for deadly Melanoma cases."

### Slide 10: Web Deployment & Lazy Loading Architecture
*   **Visuals:** Diagram showing Streamlit Cloud, GitHub, and "Lazy Loading" (RAM optimization). Screenshot of the Web App.
*   **Speaker 3 Notes:** "We deployed this framework as a fully functional web application. Because cloud platforms strictly limit RAM, loading four massive deep learning models at once would crash the server. We engineered a 'Lazy Loading' architecture—the models are kept dormant and only loaded into memory dynamically when a doctor clicks 'Analyze Image'. This allows complex medical AI to run on free, resource-constrained cloud servers."

### Slide 11: Clinical Impact & Future Work
*   **Visuals:** Bullet points: 1. Integration of Patient Metadata (Age, Sex, Location). 2. Dedicated Gatekeeper Model.
*   **Speaker 3 Notes:** "Looking to the future, we have identified two major improvements. First, integrating patient metadata. Diseases like Basal Cell Carcinoma are highly correlated with age and sun-exposed areas; feeding this data into the Meta-Learner would boost accuracy. Second, building a dedicated binary gatekeeper model to handle non-skin images even more robustly than our current heuristic math gates."

### Slide 12: Conclusion & Live Demo
*   **Visuals:** "Thank You! Questions?" and a link/QR code to the Streamlit App.
*   **Speaker 3 Notes:** "In conclusion, X-Skin proves that combining diverse neural networks with strict mathematical safety gates can produce a robust, clinical-grade triage tool for regions with limited medical specialists. We will now gladly answer any questions the committee may have, or we can proceed to a live demonstration of the web application. Thank you."
