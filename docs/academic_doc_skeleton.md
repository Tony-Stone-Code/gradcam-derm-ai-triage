# X-Skin: Academic Thesis Skeleton

This document maps the technical work completed in the X-Skin project to your university's official chapter structure. You can use this as the master outline to begin drafting your final thesis.

---

## Chapter One: Introduction
**1.1 Background to Study**
* Overview of skin cancer prevalence globally vs. West Africa (Ghana context).
* The role of dermoscopy in clinical diagnosis.
* The rise of Convolutional Neural Networks (CNNs) in medical image analysis.

**1.2 Statement of the Problem**
* Shortage of specialized dermatologists in rural and developing regions leads to late-stage diagnosis.
* AI diagnostic tools often lack explainability (the "black box" problem), reducing clinical trust.
* Standard AI models suffer from Out-Of-Distribution (OOD) failures (e.g., confidently diagnosing a mousepad as Melanoma due to softmax limitations).

**1.3 Aim & Objectives**
* *Aim*: Develop an explainable, multi-class transfer learning framework capable of robust OOD rejection.
* *Objectives*: (Copy the 6 bullet points from our `PROJECT_REPORT.md` section 1.2, including the Mathematical Ensembles and Two-Layer OOD Defence).

**1.4 Significance of the Study**
* Clinical triage utility: early detection in resource-constrained environments.
* Advancing AI safety: demonstrating how deterministic sanity checks (HSV/Edges) improve AI reliability.

**1.5 Organization of the Study**
* Brief paragraph summarizing what each of the remaining 4 chapters will cover.

**1.6 Conclusion**
* Summary of Chapter 1.

---

## Chapter Two: Literature Review
**2.1 Overview of Relevant Literature**
* The evolution of automated skin lesion classification (from traditional machine learning using ABCD rules to Deep Learning).

**2.2 Theoretical Framework**
* Transfer Learning principles (ImageNet pre-training).
* Mathematical basis of Softmax and Shannon Entropy.
* Ensemble Learning theories (Borda Count vs. Soft Voting).

**2.3 Previous Studies and Related Works**
* *2.3.1 Related Work 1*: Baseline CNNs applied to ISIC/HAM10000.
* *2.3.2 Related Work 2*: Approaches to Class Imbalance (SMOTE, class weighting).
* *2.3.3 Related Work 3*: Approaches to Out-of-Distribution (OOD) detection in medical imaging.
* *2.3.4 Related Work 4*: XAI in dermatology (Grad-CAM applications).

**2.4 Summary of Literature Review**
* Identifying the research gap: Most studies ignore non-skin inputs (OOD) and rely on single-model architectures lacking clinical fail-safes.

**2.5 Conclusion**
* Summary of Chapter 2.

---

## Chapter Three: System Specification and Design
**3.1 Methodology**
* Dataset selection (HAM10000) and preprocessing (224x224 resizing, augmentation).
* Class Imbalance Strategy (Stratification, focal loss / class weighting).

**3.2 System Specification**
* **3.2.1 Analysis of Requirements**: Need for high recall on malignant classes, explainability, and OOD rejection.
* **3.2.2 Stakeholder Analysis**: Dermatologists (need XAI), General Practitioners (need triage support), Patients.
* **3.2.3 Functional Requirements**: Image upload, multi-model inference, Grad-CAM generation, OOD validation.
* **3.2.4 Non-functional Requirements**: Cloud-deployable (Streamlit/HuggingFace), low-latency inference (Lazy Loading), high availability.
* **3.2.5 Use Cases**: 1. Valid lesion analysis. 2. Non-skin image rejection.

**3.3 System Design**
* **3.3.1 Architectural Design**: The inference pipeline (Layer 1 Pre-Check -> CNN Inference -> Layer 2 OOD Gate -> Grad-CAM). Includes the mathematical ensemble design.
* **3.3.2 Database Design**: Not applicable (stateless application), or refer to how the HAM10000 metadata was handled during training.
* **3.3.3 User Interface Design**: Streamlit dashboard layout (Sidebar, Diagnostic Tool tab, Explainability tab).
* **3.3.4 Security Considerations**: No patient PHI stored; stateless processing.

**3.4 Conclusion**
* Summary of Chapter 3.

---

## Chapter Four: System Implementation
**4.1 Development**
* **4.1.1 Programming Languages and Tools Used**: Python, TensorFlow/Keras, OpenCV, Streamlit, Plotly, HuggingFace Spaces.
* **4.1.2 Implementation Details**: 
    * Training the 4 base models (MobileNetV2, ResNet50, VGG16, EfficientNetB0).
    * Building the Two-Layer OOD Defence (OpenCV HSV masks, Canny edge density).
    * Implementing Grad-CAM and pixel-averaging for ensembles.
* **4.1.3 Testing and Quality Assurance**: Unit testing the OOD gate with valid lesions vs. calculators/mousepads.

**4.2 Evaluation**
* **4.2.1 Evaluation Metrics**: Accuracy, Precision, Recall, F1-Score, Confusion Matrices.
* **4.2.2 User Testing**: Simulated workflow testing on the Streamlit web app.
* **4.2.3 Performance Evaluation**: Comparing standalone CNNs vs. the Stacking/Voting Ensembles. Displaying the reduction in False Negatives.

**4.3 Conclusion**
* Summary of Chapter 4.

---

## Chapter Five: Conclusion and Recommendations
**5.1 Discussion**
* **5.1.1 Comparison with Existing Systems**: How X-Skin's ensemble and OOD approach outperforms naive single-model architectures found in standard literature.
* **5.1.2 Challenges Faced**: Kaggle GPU constraints, extreme class imbalance (67% NV bias), softmax forcing 100% confidence on non-skin images.
* **5.1.3 Lessons Learned**: The importance of heuristic data validation (Layer 1 OOD) before passing data to a deep learning model.
* **5.1.4 Contributions to the Field**: A deployable prototype that combines Ensembles, XAI, and strict OOD logic for safer clinical triage.
* **5.1.5 Future Work**: Developing a dedicated binary gatekeeper model (Skin vs. Non-Skin); incorporating patient metadata (age/sex) into the classifier.

**5.2 Conclusion**
* Final concluding thoughts on the project's success and potential clinical impact in West Africa.

---

## References / Bibliography
* Cite ISIC, WHO cancer statistics, Transfer Learning papers (He et al. for ResNet, Sandler et al. for MobileNetV2), and Selvaraju et al. for Grad-CAM.

## Appendices
* **Appendix A. Code Snippets**: The Two-Layer OOD Defence code (`is_valid_image` and `is_valid_prediction`); Ensemble inference logic.
* **Appendix B. Screenshots**: Web app Landing Page, Diagnostic Results, Grad-CAM overlays, and the Red Error OOD Rejection screen.
* **Appendix C. User Manuals**: Step-by-step guide on how to upload an image and interpret the results on HuggingFace.
