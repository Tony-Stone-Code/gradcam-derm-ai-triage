# 5.1.1 Recommendations based on Comparison with Existing Systems

*(Copy this text and replace your current Section 5.1.1 in your Word document. Notice how it now explicitly transitions from comparing the models to providing strong, actionable recommendations for the medical AI community, exactly as your supervisor requested!)*

---

The foundational baseline for dermatological AI was established by Esteva et al. (2017), who demonstrated that a single Inception v3 CNN could achieve dermatologist-level accuracy. While groundbreaking, the Esteva model and its contemporary derivatives typically operate as single-architecture monoliths. When faced with rare morphological variants or adversarial inputs, single models exhibit high statistical variance and catastrophic overconfidence. In comparison, this project utilises a multi-architecture heterogeneous ensemble (VGG16, ResNet50, EfficientNetB0, MobileNetV2). Where a single ResNet50 model achieved 86.43% accuracy, the Random Forest Stacking meta-learner improved this to 89.52% by explicitly learning the overlapping failure modes of the base models. 

Furthermore, existing commercial systems rarely expose their uncertainty metrics to the end-user. By implementing the Shannon Entropy gate (rejecting predictions with an entropy > 1.20) and a strict 70% confidence threshold, this project introduces a layer of mathematical humility that is often absent in existing literature. 

Based on these comparative findings, this study puts forward the following strong recommendations for future clinical AI development:

**1. Mandate Heterogeneous Ensembling for Clinical Deployment:**
Future diagnostic systems should abandon monolithic, single-network architectures. The findings of this study prove that algorithmically combining diverse neural architectures (e.g., dense layers, residual connections, and depthwise convolutions) significantly mitigates the blind spots inherent to any single model. It is strongly recommended that regulatory bodies mandate ensemble verification to prevent catastrophic single-model failures in clinical settings.

**2. Enforce Explicit Uncertainty Quantification (OOD Rejection):**
It is highly recommended that all future medical image classifiers implement Out-of-Distribution (OOD) rejection mechanisms. As demonstrated in this study, forcing an AI to guess on clinically ambiguous or non-dermatoscopic images is a critical safety flaw in existing systems. Future developers must engineer explicit mathematical gates (such as Shannon Entropy thresholds or Monte Carlo Dropout) that allow the AI to safely reject an image and recommend a human biopsy when predictive uncertainty is high.

**3. Shift Focus from Global Accuracy to Minority Class Optimisation:**
Existing literature frequently boasts high global accuracies that mask severe underperformance on rare, deadly cancers. Based on the success of Categorical Focal Loss in this study (which boosted Actinic Keratosis detection by 17%), it is recommended that future researchers discard standard cross-entropy loss in favour of dynamic, class-penalising loss functions. Medical AI research must prioritise the Macro F1-score and minority-class sensitivity over raw global accuracy to ensure the rarest diseases are caught reliably.
