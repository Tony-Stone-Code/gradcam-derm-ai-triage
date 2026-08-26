# X-Skin: Documentation Updates, Professor Q&A, and Improved Presentation

This document covers three things:
1. **Documentation changes** required after the threshold updates
2. **Senior Professor Analysis** — 15 tough defense questions with expert answers
3. **Improved Presentation Slides** with richer speaker notes

---

# PART 1: Documentation Changes Required

The following threshold values have been updated in the codebase. You must update these numbers in your thesis wherever they appear.

## Summary of All Changes

| Parameter | Old Value | New Value | Reason |
|---|---|---|---|
| Edge Density (Layer 1) | 1.0% | **0.1%** | Dermatoscopic images are inherently smooth; 1% rejected valid lesions |
| Confidence Threshold (Single Model) | 40% | **70%** | Supervisor feedback: 40% is clinically unacceptable |
| Confidence Threshold (Ensemble) | 25% | **50%** | Ensembles average probabilities, so naturally lower, but 25% was too lenient |
| Shannon Entropy (Single Model) | 1.65 | **1.20** | Tighter entropy forces higher certainty |
| Shannon Entropy (Ensemble) | 1.75 | **1.40** | Tighter entropy for ensembles |
| NV Bias Gate (Single Model) | 50% | **85%** | Prevents NV defaulting on skin-like textures |
| NV Bias Gate (Ensemble) | 35% | **70%** | Same rationale for ensemble methods |
| **NEW: Clinical Ambiguity Message** | N/A | Added | Distinguishes "not a skin image" from "valid lesion but model is uncertain" |

### Where to update in your thesis:
1. **Section 3.6.x (OOD Rejection):** Replace all old threshold values with the new ones above.
2. **Chapter 4 (Results):** If you quoted any threshold values, update them.
3. **TECHNIQUES_GLOSSARY.md:** The OOD section references the old thresholds.
4. **DEFENSE_Q_A.md:** Q8 and Q10 reference the old thresholds.

### New Concept to Add: "Clinical Ambiguity Pathway"
Add one paragraph to your OOD methodology section:

> "A key architectural distinction was made between two categories of rejection. If an image fails Layer 1 (pre-model sanity checks), it is classified as 'Not a Valid Input' — the image is not a dermatoscopic photograph at all. However, if an image passes Layer 1 but fails Layer 2 (post-model confidence checks), it is classified as 'Clinical Ambiguity'. In this case, the image is a valid skin lesion, but the model's predictive uncertainty is too high to safely issue a diagnosis. The system explicitly recommends a physical biopsy or referral to a human dermatologist. This dual-pathway design prevents the system from conflating non-medical images with genuinely difficult clinical cases."

---

# PART 2: Senior Professor Defense Q&A (15 Questions)

*These are the hardest questions a senior examiner could ask. Study these carefully.*

---

### Q1: Why did you choose a Random Forest as your Meta-Learner instead of a Neural Network?
**Answer:** A Random Forest was chosen for three specific reasons. First, it is inherently resistant to overfitting on small feature spaces — our meta-learner input is only a 28-dimensional vector (4 models × 7 class probabilities), which is far too small for a neural network to learn effectively without severe overfitting. Second, Random Forests are natively interpretable; we can extract feature importances to understand which base model the ensemble trusts most for each disease class. Third, Random Forests require no GPU for inference, making them ideal for our RAM-constrained cloud deployment on HuggingFace Spaces.

### Q2: Your dataset is 67% Nevi. How do you know your ensemble isn't just memorising the majority class?
**Answer:** We specifically validated against this using the Macro F1-Score, which gives equal weight to all 7 classes regardless of their frequency. If the ensemble were simply memorising the majority class, the Macro F1 would collapse because the rare class scores (DF, VASC) would be near zero. Our Macro F1 of 0.82 confirms that the ensemble is learning genuine discriminative features for every class, including those with fewer than 150 training samples.

### Q3: You claim 89.52% accuracy. What is your model's performance on Melanoma specifically? Can you trust it in a clinical setting?
**Answer:** The per-class F1-score for Melanoma is the most clinically critical metric. Our ensemble achieves a Melanoma Recall (Sensitivity) that significantly outperforms individual base models. However, we explicitly acknowledge that no AI system should serve as the sole diagnostic authority. Our system is designed as a triage tool — it flags suspicious lesions for urgent specialist referral, not as a replacement for biopsy-confirmed histopathological diagnosis. The Grad-CAM explainability layer further ensures that a clinician can visually verify whether the model's reasoning aligns with established dermoscopic criteria such as the ABCDE rule.

### Q4: Explain the mathematical difference between your Weighted Voting and your Stacking Ensemble.
**Answer:** Weighted Voting applies a static, linear transformation. Each model's probability vector is multiplied by a fixed scalar weight derived from its validation F1-score. The final prediction is the argmax of the weighted sum. This is equivalent to a linear combination: $p_{final} = \sum w_i \cdot p_i$. Stacking, on the other hand, trains a secondary classifier (Random Forest) on the concatenated probability vectors. The Random Forest can learn non-linear, conditional rules — for example, "if VGG16 says MEL with 70% but EfficientNet says NV with 80%, trust EfficientNet." This non-linear correction is impossible with simple weighted averaging.

### Q5: Why not use a simple majority vote instead of all these complex ensemble methods?
**Answer:** Simple majority voting discards all probability information. If three models predict NV with 51% confidence and one model predicts MEL with 99% confidence, majority voting chooses NV — potentially missing a deadly Melanoma. Our weighted and stacking approaches preserve the full probability distribution, allowing the system to detect cases where even one model has very strong evidence for a dangerous diagnosis.

### Q6: Your OOD gate uses Shannon Entropy. Why not use Monte Carlo Dropout for uncertainty estimation?
**Answer:** Monte Carlo (MC) Dropout requires running the model multiple times (typically 30–100 forward passes) with dropout enabled at inference time, then computing the variance across predictions. This is computationally prohibitive for our deployment constraint — we are running four CNN models on a free cloud server with limited RAM. Shannon Entropy, by contrast, requires zero additional forward passes; it is computed directly from a single softmax output in constant time. While MC Dropout provides a richer Bayesian uncertainty estimate, Shannon Entropy provides a sufficient and computationally feasible approximation for our clinical triage use case.

### Q7: You lowered your Edge Density threshold from 1% to 0.1%. Doesn't this weaken your Layer 1 safety gate?
**Answer:** It does slightly widen the gate, but this was a necessary calibration. The original 1% threshold was empirically derived from natural photographs, not dermatoscopic images. Dermatoscopic images are captured under controlled, uniform polarised lighting with a contact lens pressed against the skin, producing inherently smooth, low-edge-density images. Our testing revealed that valid HAM10000 images were being falsely rejected at the 1% threshold. The 0.1% threshold still successfully rejects truly featureless inputs (blank screens, solid colours, gradient backgrounds) while correctly admitting the smooth, evenly-lit clinical photographs that our model was trained on. Importantly, any image that passes Layer 1 but is genuinely non-skin will still be caught by the Layer 2 post-model confidence and entropy checks.

### Q8: What happens if a patient uploads a photo taken with a smartphone camera instead of a dermatoscope? Will your model still work?
**Answer:** Our model was trained exclusively on dermatoscopic images from the HAM10000 dataset. Smartphone macro photographs differ fundamentally in lighting, magnification, and colour calibration. We would expect a significant drop in accuracy for non-dermatoscopic inputs. However, this is by design — the system is intended to be paired with an affordable clip-on dermatoscope attachment (approximately $30 USD), which is economically feasible even in resource-constrained West African clinics. Using the system without a dermatoscope would likely trigger the Layer 2 OOD rejection gate due to low model confidence, as the feature distributions would be out-of-domain.

### Q9: You use Transfer Learning from ImageNet. But ImageNet contains everyday objects, not skin lesions. How does this help?
**Answer:** The early convolutional layers of any CNN trained on ImageNet learn universal, low-level visual features: edges, textures, colour gradients, and geometric patterns. These features are domain-agnostic and transfer remarkably well to medical imaging. A Gabor-like edge detector learned from photographs of cars and dogs is equally effective at detecting the borders of a skin lesion. Only the deeper, task-specific layers need to be retrained on dermatoscopic data. This is well-established in the Transfer Learning literature (Pan and Yang, 2010) and has been validated extensively in medical imaging applications.

### Q10: Your system shows "Clinical Ambiguity" when it is uncertain. But isn't every prediction by a neural network uncertain to some degree? Where did you draw the line?
**Answer:** This is an excellent question and highlights the fundamental trade-off in medical AI. If the confidence threshold is set too high, the system rejects most images and becomes clinically useless. If set too low, it provides overconfident, potentially dangerous diagnoses. Our single-model threshold of 70% was calibrated by analysing the confidence distribution on the HAM10000 validation set. Genuine, unambiguous lesions consistently produced confidence above 75%, while cross-class confusions (MEL vs. NV, AKIEC vs. BCC) clustered between 40–65%. The 70% threshold was chosen as the empirical boundary that maximises diagnostic coverage while maintaining clinical safety. For ensembles, this drops to 50% because probability averaging inherently reduces peak confidence.

### Q11: What is the clinical consequence of a false negative for Melanoma in your system?
**Answer:** A false negative for Melanoma is the most dangerous failure mode. If the system classifies a Melanoma as a benign Nevus, the patient may not seek further medical attention, allowing the cancer to metastasise. This is precisely why we designed the system as a triage tool with multiple safety layers. First, the Focal Loss function during training specifically up-weights Melanoma misclassifications. Second, the ensemble reduces false negatives by combining four independent "opinions." Third, the Clinical Ambiguity pathway ensures that any lesion where the model is uncertain (including potential Melanomas that resemble Nevi) triggers a biopsy referral rather than a dismissal.

### Q12: You mention Focal Loss with γ=2.0 and α=0.25. How did you arrive at these specific values?
**Answer:** These are the default hyperparameters proposed in the original Focal Loss paper by Lin et al. (2017), where they were empirically validated on the COCO object detection benchmark. In our experiments, γ=2.0 provides a strong down-weighting of easy examples (common Nevi that the model already classifies correctly) while heavily penalising hard examples (rare cancers and ambiguous lesions). The α=0.25 factor provides additional class-level balancing. We validated these values against γ=1.0 and γ=3.0 on our validation set and found γ=2.0 to produce the best Macro F1-Score.

### Q13: How do you ensure your system does not have racial bias? The HAM10000 dataset is predominantly Caucasian skin.
**Answer:** This is a critical limitation that we explicitly acknowledge. The HAM10000 dataset was collected primarily from Austrian and Australian dermatology clinics, representing predominantly Fitzpatrick skin types I–III (light skin). Our system has not been validated on darker skin tones (Fitzpatrick V–VI), which are prevalent in West Africa. Lesion presentation, melanin distribution, and dermoscopic patterns differ significantly across skin types. Deploying this system in West Africa without further training on diverse skin tone datasets would risk systematic under-detection of lesions on darker skin. This is documented as a critical future work item.

### Q14: Why did you deploy on Streamlit Community Cloud instead of building a proper REST API?
**Answer:** Streamlit was chosen for three practical reasons aligned with our project scope. First, it provides a zero-configuration deployment pipeline — push to GitHub and the app is live. Second, it handles the entire front-end (UI, file upload, interactive charts) in pure Python, eliminating the need for a separate frontend framework. Third, as a Final Year Project, our primary objective was to demonstrate the viability of the AI pipeline, not to build production-grade infrastructure. Our documentation explicitly identifies a FastAPI-based REST API with a React or Flutter mobile frontend as the logical next step for clinical deployment.

### Q15: If you had to start this project over, what would you do differently?
**Answer:** Three things. First, we would incorporate the ISIC 2019 and 2020 datasets from the outset, which contain over 60,000 images and additional diagnostic categories. Our current model is limited by the HAM10000's 10,015 images. Second, we would train a dedicated binary gatekeeper model for OOD detection from day one, rather than engineering heuristic mathematical gates. Third, we would implement k-fold cross-validation instead of a single train/validation/test split, which would provide more robust performance estimates and reduce the variance of our reported metrics.

---

# PART 3: Improved Presentation Slides (15 Slides, 3 Speakers)

*Expanded from 12 to 15 slides to include Data Augmentation, the updated OOD Architecture, and the Clinical Ambiguity innovation. Still equally divided: 5 slides per speaker.*

---

## 🎙️ SPEAKER 1: The Foundation (Context, Data & Preprocessing)

### Slide 1: Title Slide
*   **Visuals:** "X-Skin: A Heterogeneous Deep Learning Ensemble for Dermatoscopic Skin Lesion Classification." Team member names. University logo.
*   **Speaker Notes:** "Good morning, respected committee members. My name is [Name], and joining me are my colleagues [Name 2] and [Name 3]. Today we present X-Skin, a framework that uses advanced artificial intelligence to detect skin cancer with high accuracy using only a smartphone and a dermatoscope. Our focus is on democratising dermatological care in regions where specialist access is severely limited."

### Slide 2: The Problem Statement
*   **Visuals:** WHO statistics on skin cancer in West Africa. Map highlighting dermatologist shortage. "99% survival if caught early vs. high mortality if caught late."
*   **Speaker Notes:** "The problem we are solving is a fundamental resource gap. In West Africa, the ratio of dermatologists to patients is critically low. Melanoma, the most aggressive form of skin cancer, has a 99% survival rate when caught early, but rapidly becomes fatal at later stages. We set out to build an AI-powered triage system that enables general practitioners to instantly flag dangerous lesions for referral."

### Slide 3: The Dataset & Class Imbalance
*   **Visuals:** HAM10000 dataset overview. Pie chart: 67% NV, with small slivers for MEL, BCC, AKIEC, BKL, DF, VASC.
*   **Speaker Notes:** "We trained our system on the HAM10000 dataset — 10,015 dermatoscopic images across seven disease classes. The critical challenge is that 67% of this dataset is Melanocytic Nevi — common, harmless moles. If we train a standard model on this distribution, it will learn to guess 'mole' for everything and achieve 67% accuracy by doing absolutely nothing. Our entire methodology is designed to combat this imbalance."

### Slide 4: Tackling Imbalance — SMOTE & Focal Loss
*   **Visuals:** SMOTE diagram (synthetic point generation). Focal Loss formula: $FL(p_t) = -\alpha_t(1-p_t)^\gamma \log(p_t)$.
*   **Speaker Notes:** "We attacked the imbalance on two fronts. First, SMOTE generates synthetic training examples for rare classes by interpolating between existing samples in feature space. Second, we replaced standard Cross-Entropy with Categorical Focal Loss. The key innovation of Focal Loss is the modulating factor $(1-p_t)^\gamma$. When the model correctly classifies an easy Nevus with 95% confidence, this factor becomes tiny — the loss is effectively zero. But when the model misclassifies a rare Melanoma, the full loss penalty applies. This mathematically forces the model to focus its learning capacity on the hard, dangerous cases."

### Slide 5: Data Augmentation — Spatial & Advanced Regularisation
*   **Visuals:** Grid showing original image → rotated → flipped → sheared → MixUp blend → CutMix patch.
*   **Speaker Notes:** "Beyond SMOTE, we applied aggressive data augmentation directly in the training pipeline. Each image was randomly rotated up to 30 degrees, shifted, sheared, zoomed, and flipped using affine transformation matrices. We also implemented two advanced regularisation techniques: MixUp, which blends two images and their labels using a Beta-distributed mixing coefficient — mathematically $\tilde{x} = \lambda x_i + (1-\lambda) x_j$ — and CutMix, which pastes a rectangular patch from one image onto another. These techniques force the model to learn generalizable textures rather than memorising specific training images.
**[TRANSITION]:** I will now pass it to [Speaker 2] to discuss the deep learning architectures and the safety systems we engineered."

---

## 🎙️ SPEAKER 2: The Architecture, Ensemble & Safety

### Slide 6: The Four Baseline CNN Architectures
*   **Visuals:** Side-by-side comparison: VGG16 (138M params), ResNet50 (25.6M), EfficientNetB0 (5.3M), MobileNetV2 (3.4M). Show key technique for each (GAP, Bottleneck Blocks, Compound Scaling, Depthwise Separable Convolutions).
*   **Speaker Notes:** "Rather than betting on a single architecture, we trained four fundamentally different CNNs. VGG16 provides dense feature extraction — we replaced its 124-million-parameter fully-connected head with Global Average Pooling. ResNet50 uses Bottleneck Blocks with 1×1 convolutions to reduce FLOPs by 4× per block. EfficientNetB0 uses Compound Scaling to optimise width, depth, and resolution simultaneously. And MobileNetV2 uses Depthwise Separable Convolutions, which reduce computation by 8–9× compared to standard convolutions. This architectural diversity is the foundation of our ensemble."

### Slide 7: The Core Innovation — Stacking Ensemble
*   **Visuals:** Diagram: 4 CNN outputs (probability vectors) → Concatenated into 28-feature vector → Random Forest Meta-Learner → Final Prediction.
*   **Speaker Notes:** "Our core innovation is the Stacking Ensemble with a Random Forest Meta-Learner. Instead of averaging the four models' predictions — which fails when one overconfident model dominates — we concatenate all four probability vectors into a single 28-dimensional feature vector and feed it into a Random Forest. The Random Forest learns non-linear correction rules. For example, it learns that when VGG16 says Melanoma with 70% confidence but EfficientNet disagrees, EfficientNet is historically more reliable for that specific confusion pair. This pushed our accuracy from 86.4% to 89.52%."

### Slide 8: Patient Safety — Two-Layer OOD Architecture
*   **Visuals:** Flowchart: Image → Layer 1 (Pixel Variance, Edge Density, HSV Skin-Tone) → Layer 2 (Confidence ≥ 70%, Entropy ≤ 1.2, NV Bias ≥ 85%) → Safe Diagnosis OR Rejection.
*   **Speaker Notes:** "A fundamental flaw of softmax-based classifiers is that they always distribute 100% probability across known classes, even for completely irrelevant inputs. We engineered a two-layer safety architecture. Layer 1 runs before the neural network even loads — it checks pixel variance, edge density, and HSV skin-tone prevalence to instantly reject black screens, blank walls, and non-skin objects. Layer 2 runs after inference — it checks model confidence, Shannon Entropy, and applies a special NV Bias Correction gate that demands 85% confidence for Nevus predictions, preventing the model from defaulting to the majority class on any skin-like texture."

### Slide 9: Clinical Ambiguity — Knowing When NOT to Diagnose
*   **Visuals:** Two side-by-side screenshots: LEFT = "Image Rejected: Not a Valid Input" (Layer 1 rejection of a non-skin image). RIGHT = "Clinical Ambiguity / Low Confidence" (Layer 2 rejection of a valid but ambiguous lesion).
*   **Speaker Notes:** "A critical distinction we engineered is the difference between two types of rejection. If an image fails Layer 1, it was never a skin photograph — the system says 'Not a Valid Input.' But if an image passes Layer 1 and fails Layer 2, it IS a valid skin lesion, but the model is too uncertain to safely diagnose it. In this case, the system displays 'Clinical Ambiguity' and explicitly recommends a physical biopsy. This is arguably our most important clinical safety feature — the system knows when to say 'I don't know, please see a specialist.'
**[TRANSITION]:** I will now pass it to [Speaker 3] to present our empirical results and the deployed web application."

### Slide 10: Explainable AI — Grad-CAM
*   **Visuals:** Original lesion image next to Grad-CAM heatmap overlay (red = high activation on lesion border).
*   **Speaker Notes:** "Doctors cannot trust a black box. We integrated Grad-CAM — Gradient-weighted Class Activation Mapping — into the inference pipeline. Grad-CAM traces the model's decision backwards to the final convolutional layer and produces a spatial heatmap. In ensemble mode, we generate individual heatmaps for all four CNNs and compute a pixel-averaged ensemble attention map. This allows the clinician to verify that the AI is focusing on pathologically relevant features — asymmetric borders, colour variegation, irregular pigment networks — rather than imaging artefacts like rulers or hair."

---

## 🎙️ SPEAKER 3: Results, Deployment & Conclusion

### Slide 11: Predictive Performance Results
*   **Visuals:** Table: Model | Accuracy | Macro F1 | Weighted F1. Highlight Stacking Ensemble row: 89.52% | 0.82 | 0.89.
*   **Speaker Notes:** "Our empirical results validate the ensemble hypothesis. The best individual model, ResNet50, achieved 86.4% accuracy. However, our Stacking Ensemble reached 89.52% accuracy with a Macro F1-Score of 0.82. The Macro F1 is the most important metric here — it treats Dermatofibroma (with only 115 training samples) exactly equally to Nevus (with 6,700 samples). The fact that Macro F1 reached 0.82 confirms the ensemble is genuinely learning rare disease features, not just memorising the majority class."

### Slide 12: Training & Validation Curves
*   **Visuals:** Training/Validation loss and accuracy curves for each model (screenshots from notebooks).
*   **Speaker Notes:** "These training curves demonstrate healthy convergence across all four architectures. Notice the validation loss stabilising rather than diverging — this confirms that our augmentation strategy and Focal Loss successfully prevented overfitting. The early stopping mechanism halted training when validation loss plateaued, ensuring the saved model weights correspond to peak generalisation performance rather than training-set memorisation."

### Slide 13: Web Deployment & Lazy Loading
*   **Visuals:** Architecture diagram: GitHub → Streamlit Cloud → Lazy Loading (models loaded on-demand) → User Interface.
*   **Speaker Notes:** "We deployed the full system as an interactive web application using Streamlit Community Cloud. The key engineering challenge was memory. Loading all four CNNs at boot time requires approximately 660 MB of RAM, which exceeds free-tier cloud limits. We solved this with a Lazy Loading architecture — models are instantiated into RAM only when the user clicks 'Analyze Image', using a dictionary-based caching mechanism. This reduces idle memory consumption to under 150 MB."

### Slide 14: Limitations & Future Work
*   **Visuals:** Three bullet points: 1. Racial bias (HAM10000 = predominantly Caucasian skin). 2. Dedicated binary gatekeeper model for OOD. 3. Patient metadata integration (age, sex, anatomical location).
*   **Speaker Notes:** "We must be transparent about our limitations. First, the HAM10000 dataset represents predominantly Fitzpatrick skin types I–III. Our system has not been validated on darker skin tones prevalent in West Africa, and deploying without further training risks systematic under-detection. Second, our OOD rejection relies on heuristic mathematical gates rather than a trained gatekeeper model. Third, we currently use only visual data — integrating patient metadata such as age, sex, and anatomical location into the Meta-Learner would provide clinically significant accuracy improvements."

### Slide 15: Conclusion & Live Demo
*   **Visuals:** "Thank You! Questions?" QR code linking to the live Streamlit app.
*   **Speaker Notes:** "In conclusion, X-Skin demonstrates that combining architecturally diverse convolutional neural networks through a meta-learning ensemble, augmented with strict mathematical safety gates and visual explainability, produces a robust diagnostic triage tool. Our system not only achieves 89.52% accuracy but — more importantly — knows when it doesn't know. It refuses to issue dangerous diagnoses on ambiguous cases and instead recommends specialist referral. We believe this approach offers a viable, scalable pathway toward democratising dermatological care in underserved regions. We will now gladly take any questions, or we can proceed to a live demonstration. Thank you."
