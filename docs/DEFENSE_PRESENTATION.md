# X-Skin Final Year Project: Defense Preparation Guide

This document contains everything your team needs to confidently present the project to your defense committee. It includes the structural content for 11 presentation slides, detailed speaker notes for whoever is presenting that slide, and a technical "Cheat Sheet" for the Q&A session.

---

## PART 1: Presentation Slides & Speaker Notes

### Slide 1: Title Slide
*   **Visuals:** Project Title: "X-Skin: A Heterogeneous Deep Learning Ensemble for Dermatoscopic Skin Lesion Classification". Subtitle: "Democratising Dermatological Triage in West Africa." Names of team members.
*   **Speaker Notes:** "Good morning, respected committee members. We are here today to present our Final Year Project, 'X-Skin'. Our research focuses on bridging the healthcare gap in West Africa by using advanced Artificial Intelligence to detect skin cancer quickly, accurately, and safely using only a mobile device and a dermatoscope."

### Slide 2: The Problem Statement
*   **Visuals:** Bullet points: Severe shortage of dermatologists in West Africa. Late-stage melanoma has a high mortality rate. Early detection saves lives but requires specialist equipment and training.
*   **Speaker Notes:** "The core problem we are solving is a critical shortage of medical specialists. In many parts of West Africa, getting an appointment with a dermatologist can take months. Unfortunately, skin cancers like Melanoma are highly aggressive—if caught early, survival rates are near 99%, but if caught late, they are frequently fatal. We wanted to build a tool that empowers general practitioners to instantly triage dangerous skin lesions."

### Slide 3: The Dataset & The Imbalance Challenge
*   **Visuals:** HAM10000 Dataset logo/text. A pie chart showing 67% NV (Nevus) vs tiny slivers for DF (Dermatofibroma) and MEL (Melanoma).
*   **Speaker Notes:** "To train our AI, we used the HAM10000 dataset, a globally recognized benchmark containing over 10,000 dermatoscopic images across 7 disease classes. However, this dataset is severely imbalanced. 67% of the images are common, harmless moles (Nevi), while deadly cancers make up a small fraction. If we trained a standard model on this data, it would lazily guess 'Nevus' every time and completely miss the actual cancers."

### Slide 4: Tackling Imbalance (Methodology)
*   **Visuals:** Graphics for "SMOTE" and "Categorical Focal Loss".
*   **Speaker Notes:** "To stop the model from ignoring rare cancers, we used two mathematical interventions. First, we applied SMOTE, an algorithm that generates synthetic data points for our minority classes. Second, we trained our networks using 'Categorical Focal Loss'. Unlike standard loss functions, Focal Loss aggressively penalizes the AI when it misdiagnoses a rare, hard-to-detect cancer, forcing it to learn the subtle features of Melanoma."

### Slide 5: The Baseline CNN Architectures
*   **Visuals:** Logos/Icons for VGG16, ResNet50, MobileNetV2, and EfficientNetB0.
*   **Speaker Notes:** "Rather than relying on just one AI, we trained four entirely different Convolutional Neural Networks. We used VGG16 for its dense, deep feature extraction; ResNet50 for its residual skip-connections; MobileNetV2 for its lightweight mobile efficiency; and EfficientNetB0 for its optimized compound scaling. By training four diverse architectures, we ensured they all had different strengths and weaknesses."

### Slide 6: The Core Innovation: Mathematical Ensembling
*   **Visuals:** A diagram showing the 4 models feeding into a "Meta-Learner" (Random Forest) to output a single prediction.
*   **Speaker Notes:** "Our core innovation was realizing that a single model is not safe enough for clinical use. We built a 'Stacking Ensemble'. Instead of just averaging the predictions, we feed the outputs of all four neural networks into a Random Forest Meta-Learner. This Meta-Learner acts like a Chief Medical Officer—it learns which AI to trust in specific scenarios. For example, if MobileNet struggles with Actinic Keratosis, the Random Forest learns to ignore MobileNet and trust ResNet instead."

### Slide 7: Results & Predictive Performance
*   **Visuals:** A table highlighting the Stacking Ensemble achieving **89.52% Accuracy** and **0.82 Macro F1-Score**.
*   **Speaker Notes:** "Our empirical results proved our ensemble theory. Our best single model, ResNet50, achieved 86.4% accuracy. However, our Random Forest Stacking Ensemble pushed this to 89.52%. More importantly, our Macro F1-Score—which measures how well the model detects rare classes—jumped to 0.82. By ensembling, we successfully reduced the false negative rate for deadly Melanoma cases."

### Slide 8: Patient Safety: Out-of-Distribution (OOD) Gates
*   **Visuals:** A flowchart: Image Uploaded -> Confidence < 70% OR Entropy > 1.2 -> REJECT: Not a valid skin lesion.
*   **Speaker Notes:** "A major flaw in most medical AI is that if you upload a picture of a desk or a human face, it will confidently diagnose it with a skin disease because the math forces it to guess. To ensure clinical safety, we engineered an Out-of-Distribution Rejection Gate. Before showing a diagnosis, we check the Shannon Entropy of the prediction. If the model is mathematically 'confused', or if confidence drops below 70%, the app safely rejects the image with a red error banner rather than providing a dangerous false diagnosis."

### Slide 9: Trust & Explainable AI (XAI)
*   **Visuals:** A picture of a skin lesion next to its Grad-CAM heatmap overlay.
*   **Speaker Notes:** "Doctors cannot trust a 'black box'. To solve this, we integrated Grad-CAM into our pipeline. Grad-CAM traces the neural network's decision backwards and generates a heatmap over the image. This proves to the doctor exactly which pixels the AI was looking at. If the heatmap highlights the irregular border of the lesion, the doctor knows the AI's reasoning is medically sound."

### Slide 10: Web Deployment Architecture
*   **Visuals:** Diagram showing Streamlit Cloud, GitHub, and "Lazy Loading Architecture" (RAM optimization).
*   **Speaker Notes:** "We deployed this framework as a fully functional web application using Streamlit Community Cloud. Because cloud platforms strictly limit RAM, loading four massive deep learning models at once would crash the server. We engineered a 'Lazy Loading' architecture—the models are kept dormant and only loaded into memory dynamically when a doctor clicks 'Analyze Image'. This prevents timeouts and allows complex medical AI to run on free, resource-constrained servers."

### Slide 11: Conclusion & Live Demo
*   **Visuals:** "Thank You! Questions?" and a link/QR code to the Streamlit App.
*   **Speaker Notes:** "In conclusion, X-Skin proves that combining diverse neural networks with strict mathematical safety gates can produce a robust, clinical-grade triage tool. We will now gladly answer any questions the committee may have, or we can proceed to a live demonstration of the web application. Thank you."

---

## PART 2: Teammate "Cheat Sheet" (Technical Glossary)
*Study this section closely! If the committee asks you what a specific term means, use these simple explanations.*

*   **Epoch:** One complete pass of the entire training dataset through the neural network.
*   **Softmax Function:** The math formula at the very end of the network that forces the raw numbers into a percentage out of 100%. (The reason the model tries to diagnose a picture of a cat).
*   **Categorical Focal Loss:** A custom penalty system. It forces the AI to pay closer attention to hard, rare cancers by punishing it heavily if it gets them wrong, while ignoring common moles it already knows how to classify.
*   **SMOTE (Synthetic Minority Over-sampling Technique):** An algorithm that generates fake but mathematically accurate examples of rare cancers so the AI has enough data to study.
*   **Stratified Sampling:** When splitting the data into Train and Test sets, this ensures the exact same percentage of rare cancers exists in both sets so the test is fair.
*   **OOD (Out-of-Distribution):** Data that the model has never seen before (like a picture of a human face instead of a zoomed-in mole). Our OOD gate intercepts these.
*   **Shannon Entropy:** A math equation that measures "chaos" or "confusion". If the model is 99% sure it's Melanoma, entropy is 0. If it guesses 14% for all 7 classes, entropy is high (log(7) = 1.94). We reject images with high entropy.
*   **Grad-CAM:** Explainable AI. It creates a heatmap showing what parts of the image the neural network was looking at when it made its decision.
*   **Lazy Loading:** Waiting to load the heavy AI models into RAM until the exact moment the user clicks the "Analyze" button, preventing the server from crashing during startup.
