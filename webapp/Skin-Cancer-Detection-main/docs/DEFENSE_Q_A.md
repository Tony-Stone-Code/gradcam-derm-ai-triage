# Capstone Defense Q&A

This document contains a curated list of difficult questions a defense committee might ask about the X-Skin project, along with professional, well-reasoned answers.

---

### Q1: Why did you choose these specific 4 CNN architectures?
**Answer**: We wanted architectural diversity to maximize the effectiveness of our ensemble. 
* **VGG16** provides a traditional, deep sequential baseline.
* **ResNet50** utilizes skip connections (residual blocks) to capture very deep spatial hierarchies without vanishing gradients.
* **MobileNetV2** uses depthwise separable convolutions, focusing on creating a lightweight, fast model for our mobile deployment goal.
* **EfficientNetB0** uses compound scaling to provide the absolute highest accuracy per parameter.
By combining models with fundamentally different ways of "seeing" the image, the ensemble can cover the blind spots of any single model.

### Q2: The HAM10000 dataset is notoriously imbalanced (mostly Nevi). How did you handle this?
**Answer**: We tackled class imbalance on two fronts:
1. **At the data level**: We applied SMOTE (Synthetic Minority Over-sampling Technique) to algorithmically generate synthetic feature examples of the rare classes, ensuring the model had a balanced distribution to learn from.
2. **At the algorithmic level**: We applied computed Class Weights to the Cross-Entropy loss function. If the model incorrectly guessed a rare class (like Dermatofibroma), the loss penalty was multiplied, forcing the optimizer to pay close attention to the minority classes rather than just guessing "Nevus" every time.

### Q3: Your models struggled with the "AKIEC vs. MEL" and "MEL vs. NV" distinctions. Why does this happen, and how did you fix it?
**Answer**: This confusion is actually clinically accurate. Early melanomas (MEL) often share macroscopic features with atypical nevi (NV), and actinic keratoses (AKIEC) can present as pigmented lesions mimicking melanoma. 
To resolve this mathematically, we built a **Random Forest Stacking Ensemble**. Unlike standard soft-voting, the Random Forest acts as a Meta-Learner. It learned specific non-linear conditions—for example, if VGG16 is highly confident about MEL, but EfficientNet is certain it's NV, the Random Forest learns which model's "opinion" is historically more accurate for that specific feature combination. This specific technique boosted our AKIEC F1-score from 0.63 up to 0.70.

### Q4: Why implement 4 different ensemble techniques instead of just taking the average?
**Answer**: Standard averaging (Uniform Soft Voting) is brittle. If one model is poorly calibrated and outputs 99% confidence for the wrong answer, it ruins the average. We wanted to engineer robust solutions:
* **Decoupled Weighted Voting**: Applies linear multipliers based on validation F1-scores, rewarding models only for the specific diseases they are good at detecting.
* **Stacking (Meta-Learner)**: Learns complex non-linear corrections between the base models.
* **Rank-Based Voting (Borda Count)**: Completely ignores probability percentages to neutralize overconfident models, looking only at the ordinal ranking of the predictions.
* **Confidence-Gated Cascade**: An operational ensemble designed to simulate the battery/compute constraints of our ultimate Mobile App deployment goal.

### Q5: How exactly does the Confidence-Gated Cascade work?
**Answer**: Running all 4 models on a mobile phone simultaneously would drain the battery and cause massive latency. The Cascade solves this by acting as a filter. The image is processed instantly on the phone by our lightweight `MobileNetV2` model. If MobileNet's confidence exceeds a high threshold (e.g., 90%), we accept the result immediately. If it is uncertain, we escalate the image to a cloud server where the heavy Stacking Ensemble processes it. This allowed us to maintain 99% of our maximum accuracy while processing over 60% of images locally on the phone.

### Q6: Deep Learning in healthcare faces scrutiny for being a "black box". How can a doctor trust your model?
**Answer**: We integrated **Grad-CAM** (Gradient-weighted Class Activation Mapping) directly into our inference pipeline. Grad-CAM traces the gradients of the predicted class back to the final convolutional layer, producing a spatial heatmap of what the model was "looking at". If the model diagnoses Melanoma, the doctor can look at the heatmap. If the heatmap highlights the asymmetrical border of the lesion, the doctor knows the AI's reasoning aligns with dermatological science. If it highlights a ruler marking in the corner of the image, the doctor knows to disregard the prediction.

### Q7: If you had 6 more months to work on this, what would you add?
**Answer**: 
1. **Patient Metadata**: We currently only use the image. Feeding patient age, sex, and anatomical location into the dense layers of the network (or directly into the Meta-Learner) would significantly boost accuracy, as diseases like BCC are highly correlated with age and sun-exposed areas.
2. **Test-Time Augmentation (TTA)**: Passing the same image through the model 5 times at different rotations and averaging the result to increase robustness against poor camera angles.
3. **Out-of-Distribution (OOD) Detection**: Adding a mechanism to detect when a user uploads a picture of a dog or a normal patch of skin, rather than forcing the model to classify it as one of the 7 diseases.
