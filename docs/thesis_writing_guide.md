# X-Skin Thesis Writing Guide & Prompt Engineering Playbook

This document serves as your master blueprint for writing your thesis. It breaks down the entire document section-by-section, detailing the expected content, the logical flow, the required academic tone, diagram placements, and the exact AI prompts you can use to draft each section.

---

## Chapter One: Introduction

**Flow & Tone:** Starts very broad (global health problem) and narrows down strictly to your specific technical solution. The tone should be urgent but highly formal and objective. No first-person pronouns ("I" or "We"). Use "This study" or "The framework".

### 1.1 Background to Study
* **Expected Content**: Global skin cancer statistics, the disparity in West Africa/Ghana, the clinical role of dermoscopy, and a brief introduction to CNNs in healthcare.
* **Diagram Needed**: None required, but a global/regional pie chart of skin cancer incidence from WHO data can be powerful.
* **Prompt to Generate**:
  > "Act as a senior academic researcher. Write Section 1.1 'Background to Study' for a Data Science thesis on skin cancer detection. Focus on the high mortality rate of late-stage melanoma, the specific dermatological bottlenecks in West Africa/Ghana, and how AI/CNNs are being introduced to assist clinical triage. Keep the tone highly formal and cite WHO statistics where appropriate. Length: 400 words."

### 1.2 Statement of the Problem
* **Expected Content**: The "Black Box" problem of medical AI, and the mathematical limitation of softmax functions causing Out-Of-Distribution (OOD) failures (e.g., diagnosing a calculator as a lesion).
* **Flow**: Flows directly from 1.1—now that we know AI is needed (1.1), here is why current AI is failing in real clinics (1.2).
* **Prompt to Generate**: *(Use the draft I provided previously).*

### 1.3 Aim & Objectives
* **Expected Content**: Bulleted list of your exact technical goals (HAM10000 preprocessing, fine-tuning CNNs, building Mathematical Ensembles, integrating Grad-CAM, developing Two-Layer OOD Defence).
* **Tone**: Direct, actionable, and precise.
* **Prompt to Generate**: 
  > "Take the following informal project goals and format them into a highly formal academic 'Aim and Objectives' section: [Paste our project goals]. Ensure the bullet points start with action verbs like 'To design', 'To implement', and 'To evaluate'."

---

## Chapter Two: Literature Review

**Flow & Tone:** A critical analysis, not just a summary. You must compare papers, pointing out what they did well, but more importantly, what they missed (which your project solves). The tone is analytical and comparative.

### 2.1 - 2.3 Previous Studies and Related Works
* **Expected Content**: Reviews of papers that used HAM10000, papers that attempted to solve the extreme class imbalance, and papers on XAI (Grad-CAM).
* **Table Needed**: A "Summary of Related Works" table at the end of 2.3 comparing [Author], [Method], [Accuracy], and [Limitations].
* **Prompt to Generate**:
  > "I am writing the Literature Review for my thesis on Ensembled CNNs for skin cancer detection. Synthesize the following 3 paper abstracts into a cohesive academic subsection. Focus on how these papers rely on single models and lack OOD rejection, creating a research gap. Abstracts: [Paste abstracts]."

---

## Chapter Three: System Specification and Design

**Flow & Tone:** The core engineering chapter. Highly technical, structured, and logical. Flows from the data you had (HAM10000) -> to the rules of the system (Requirements) -> to the actual architecture (Design).

### 3.1 Methodology & Data Preprocessing
* **Expected Content**: Explanation of HAM10000, addressing the 67% NV imbalance, image resizing (224x224), and augmentation strategies.
* **Diagram/Image Needed**: A grid of 7 sample images showing one of each class (MEL, NV, BCC, etc.) and a Bar Chart showing the massive class imbalance in HAM10000.
* **Prompt to Generate**:
  > "Write Section 3.1 'Data Preprocessing'. Detail the HAM10000 dataset's extreme class imbalance (67% NV vs 1% DF) and explain how applying data augmentation (rotation, flipping) alongside stratified train-test splits prevents the CNN from collapsing into a majority-class predictor."

### 3.2 System Specification (Requirements)
* **Expected Content**: Functional requirements (upload image, get Grad-CAM, reject non-skin) and Non-functional (latency, memory footprint on cloud).
* **Prompt to Generate**:
  > "Draft the Functional and Non-Functional requirements for a Streamlit-based web application that hosts 4 TensorFlow CNNs. Emphasize 'Lazy Loading' as a non-functional requirement needed to prevent RAM exhaustion on cloud servers."

### 3.3 System Design & Architecture
* **Expected Content**: The deep dive into Transfer Learning (MobileNetV2, ResNet50, VGG16), the mathematical ensemble logic (Borda Count vs. Soft Voting), and the Two-Layer OOD Defence.
* **Diagram Needed**: 
  1. A Flowchart of the Inference Pipeline (Input -> Layer 1 Sanity Check -> CNN Models -> Layer 2 Softmax Check -> Output).
  2. A diagram illustrating how Rank-Based (Borda Count) voting aggregates scores.
* **Prompt to Generate**:
  > "Write a highly technical academic section explaining a 'Two-Layer Out-of-Distribution Defence' for an image classifier. Explain Layer 1: A pre-model mathematical sanity check using Pixel Variance (std < 15), Edge Density via gradients, and HSV skin-tone masking. Explain why this prevents non-skin objects from reaching the neural network."

---

## Chapter Four: System Implementation & Evaluation

**Flow & Tone:** Empirical and evidence-based. "We built X, and here is exactly how well it performed."

### 4.1 Implementation Details
* **Expected Content**: The technologies used (TensorFlow, OpenCV, Streamlit). How the Grad-CAM pixel-averaging was implemented for the ensemble.
* **Prompt to Generate**:
  > "Write an implementation section detailing the development of an Explainable AI (XAI) module. Describe how Gradient-weighted Class Activation Mapping (Grad-CAM) was extracted from the final convolutional layers of MobileNetV2 and VGG16, and how the heatmaps were averaged together for the Ensemble model."

### 4.2 Evaluation Metrics & Results
* **Expected Content**: Confusion matrices, F1-Scores, Accuracy. A discussion on why the Ensemble reduced False Negatives compared to the standalone MobileNetV2.
* **Images/Tables Needed**: 
  1. A massive Table comparing the Accuracy, Precision, and Recall of all 4 standalone models vs. the Ensembles.
  2. Confusion Matrix plots.
  3. Side-by-side screenshots of a Grad-CAM result on a real lesion vs. the Red Error screen of the OOD rejection on a calculator.
* **Prompt to Generate**:
  > "Draft an academic Results discussion comparing a standalone MobileNetV2 model against a Random Forest Stacking Ensemble. Explain how the ensemble successfully resolves inter-class ambiguities (e.g., distinguishing MEL from atypical NV) by leveraging the combined feature extraction of multiple base learners."

---

## Chapter Five: Conclusion and Recommendations

**Flow & Tone:** Reflective and forward-looking. Summarizes achievements without introducing new data.

### 5.1 Discussion & Contributions
* **Expected Content**: How X-Skin solves the specific problems outlined in Chapter 1. 
* **Prompt to Generate**:
  > "Write a conclusion section summarizing the successful deployment of the X-Skin diagnostic framework. Highlight the three major contributions: the mathematical ensembles that increased recall, the Grad-CAM module that solved the black-box problem, and the deterministic OOD gate that ensured clinical safety."

### 5.1.5 Future Work
* **Expected Content**: Acknowledging the heuristic limits of Layer 1 OOD and proposing a dedicated Binary Gatekeeper Model. Proposing the integration of patient metadata (age, sex, location) into the final dense layers.
* **Prompt to Generate**:
  > "Write a 'Future Work' section for a medical AI thesis. Discuss two main points: 1) Replacing heuristic OOD checks with a trained Binary Classification Gatekeeper (Skin vs Non-Skin), and 2) Utilizing multi-modal data by concatenating patient metadata vectors (Age, Sex, Anatomy) with the CNN image feature vectors before final classification."
