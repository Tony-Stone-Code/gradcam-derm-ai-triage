> ---
> ## HOW TO INSERT THIS INTO YOUR WORD DOCUMENT
>
> **Step 1 — Copy the Text:** Select all the text below this guide box (starting from "CHAPTER FIVE") and copy it.
>
> **Step 2 — Paste into Word:** Open your `final_year_project_v6.docx` file. Navigate to where Chapter Five begins. Delete the existing Chapter Five placeholder content. Paste the copied text.
>
> **Step 3 — Format in Word:** After pasting:
>   - Apply your university's **Heading 1** style to "CHAPTER FIVE" and "CONCLUSION AND RECOMMENDATIONS".
>   - Apply **Heading 2** to sections 5.1, 5.2.
>   - Apply **Heading 3** to subsections 5.1.1, 5.1.2, etc.
>   - Bold text marked with **double asterisks**.
>   - Italicise text marked with *single asterisks*.
>
> **Step 4 — Delete this guide box** from the final document before submission.
> ---

# CHAPTER FIVE
# CONCLUSION AND RECOMMENDATIONS

## 5.1 Discussion

The overarching objective of this final year project was to develop a robust, clinically safe, and explainable deep learning framework capable of differentiating between seven distinct dermatological conditions. The empirical results presented in Chapter Four unequivocally demonstrate that the multi-model ensemble architecture—particularly the Random Forest Stacking Ensemble—fulfils this objective, achieving a peak accuracy of 89.52% and a Macro F1 score of 0.8234. 

However, the true success of the X-Skin framework extends beyond raw probability metrics. By integrating a Two-Layer Out-of-Distribution (OOD) Defence mechanism and Pixel-Averaged Grad-CAM explainability, the system addresses the critical "black-box" limitations that have historically prevented AI adoption in conservative clinical environments. The framework does not merely force a diagnosis on every image; it actively refuses to diagnose invalid inputs and transparently highlights its diagnostic reasoning when it does.

### 5.1.1 Comparison with Existing Systems

The foundational baseline for dermatological AI was established by Esteva et al. (2017), who demonstrated that a single Inception v3 CNN could achieve dermatologist-level accuracy. While groundbreaking, the Esteva model and its contemporary derivatives typically operate as single-architecture monoliths. When faced with rare morphological variants or adversarial inputs, single models exhibit high statistical variance and catastrophic overconfidence.

In comparison, the X-Skin framework utilizes a multi-architecture ensemble (VGG16, ResNet50, EfficientNetB0, MobileNetV2). Where a single ResNet50 model achieved 86.43% accuracy, the Random Forest Stacking meta-learner improved this to 89.52% by explicitly learning the overlapping failure modes of the base models. Furthermore, existing commercial systems rarely expose their uncertainty metrics to the end-user. By implementing the Shannon Entropy gate (rejecting predictions with an entropy > 1.65), X-Skin introduces a layer of mathematical humility that is often absent in existing literature.

### 5.1.2 Challenges Faced

The development of the system was hindered by two primary engineering challenges:

1.  **Severe Dataset Imbalance:** The HAM10000 dataset is highly skewed toward Melanocytic Nevi (NV), which comprise approximately 67% of the data, while rare conditions like Dermatofibroma (DF) constitute less than 2%. Initial training runs resulted in a model that simply predicted "NV" for nearly every image. This challenge was systematically overcome by implementing aggressive image augmentation and replacing the standard loss function with `CategoricalFocalCrossentropy`, which artificially heavily penalized errors on the rare classes.
2.  **Deployment Resource Constraints:** The goal of making the application globally accessible meant deploying it to free-tier cloud platforms (such as HuggingFace Spaces), which strictly limit instances to 2 GB of RAM. Loading four separate CNN architectures simultaneously resulted in immediate out-of-memory container crashes. This was resolved by architecting the **Lazy Loading** module, which defers model instantiation until explicitly requested, fundamentally altering the memory footprint of the application.

### 5.1.3 Lessons Learned

The most critical insight gained during this research is that **softmax probabilities do not equate to true confidence**. A neural network forced to output a probability distribution across 7 classes will always ensure those probabilities sum to 100%, even if the input image is a picture of a chair. This realization drove the development of the OpenCV heuristic layer (verifying edge density and skin-tone HSV) to act as a physical sanity check before the image is even allowed to reach the tensor operations.

Additionally, the research proved that the "best" model is highly class-dependent. While ResNet50 was structurally superior at identifying Basal Cell Carcinomas (BCC), VGG16 demonstrated better localized feature extraction for Vascular Lesions (VASC). This lesson cemented the necessity of the Decoupled Weighted Voting ensemble, which leverages these class-specific strengths via F1-score weighting.

### 5.1.4 Contributions to the Field

This project makes three distinct architectural contributions to the field of applied medical AI:

1.  **Two-Layer OOD Defence Architecture:** A novel, computationally cheap safety gate that combines deterministic computer vision heuristics (Layer 1) with probabilistic entropy thresholding (Layer 2) to eliminate false-positive diagnoses on non-dermatological imagery.
2.  **Pixel-Averaged Ensemble Grad-CAM:** An extension of the standard Explainable AI (XAI) algorithms. Rather than displaying the attention map of a single model, the framework computes the arithmetic mean of the gradients from four distinct architectures, producing a highly robust, consensus-driven heatmap that is far less susceptible to single-model noise.
3.  **Decoupled F1-Weighted Voting:** An elegant ensemble methodology that utilizes pre-computed validation F1-scores as per-class voting weights, allowing lightweight models (like MobileNetV2) to contribute meaningfully to the ensemble without degrading the performance of heavier models.

### 5.1.5 Future Work

While the current framework demonstrates high clinical viability, several avenues for future research and enhancement remain:

*   **FastAPI Mobile Backend Integration:** The current system operates as a monolithic Streamlit web application. Future iterations should decouple the heavy deep learning backend into a dedicated FastAPI REST service. This would allow native iOS and Android mobile applications (used by clinicians on the ward) to send images to the backend API for split-second triage.
*   **Integration of Patient Metadata:** Skin cancer risk is highly correlated with patient demographics. The Random Forest meta-learner currently only ingests 28 probability features. Future work should expand this meta-vector to include structured patient metadata (e.g., patient age, biological sex, and anatomical location of the lesion) to provide the meta-learner with crucial epidemiological context.
*   **Dataset Expansion:** To further robustify the models against varied skin tones (particularly Fitzpatrick Skin Types IV-VI), the training pipeline should be expanded to include the ISIC 2019 and 2020 datasets, which offer a broader representation of diverse pathological presentations.

## 5.2 Conclusion

The misdiagnosis of malignant skin lesions represents a critical failure point in modern healthcare, particularly in regions suffering from acute dermatologist shortages. The X-Skin project successfully engineered a deep learning diagnostic framework that addresses this gap without sacrificing clinical safety or transparency. 

By strategically abandoning the single-model paradigm in favour of a diverse, dynamically weighted neural ensemble, the system achieved near 90% accuracy across seven complex pathological classes. Crucially, the implementation of the Two-Layer Out-of-Distribution safety gates and the Pixel-Averaged Grad-CAM visualization ensures that the artificial intelligence remains a subordinate, explainable tool to the attending physician, rather than an opaque oracle. This framework establishes a highly scalable, reproducible foundation for democratizing dermatological screening and improving patient outcomes in resource-constrained medical environments.
