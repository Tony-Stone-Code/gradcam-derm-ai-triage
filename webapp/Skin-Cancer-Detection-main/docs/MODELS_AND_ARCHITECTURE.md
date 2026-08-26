# Model Architectures & Project Structure

This document provides a detailed explanation of the Convolutional Neural Networks (CNNs) used in the X-Skin project, the features they extract, and architectural diagrams of the ensemble techniques developed.

---

## 1. The Base CNN Models

We utilized **Transfer Learning**, loading four distinct, pre-trained CNN architectures from ImageNet and replacing their "classification heads" with custom dense layers tailored to our 7-class dermatoscopic problem.

### VGG16
* **Architecture Style**: Sequential, deep, traditional.
* **Why we used it**: It provides a stable, easy-to-train baseline. It is excellent at picking up basic textures and colors (e.g., the bluish-grey veil in melanoma).
* **Features Extracted**: Low-level features like edges, blobs, and simple geometric shapes in the early layers; complex textures and color blobs in the deeper layers.
* **Drawback**: It is very large (138 million parameters) and computationally heavy.

### ResNet50 (Residual Networks)
* **Architecture Style**: Uses "Skip Connections" (Residual Blocks) to bypass certain layers.
* **Why we used it**: Deep networks suffer from the "vanishing gradient" problem (the signal dies out before reaching the end of the network). Skip connections solve this, allowing the model to be 50 layers deep without losing information.
* **Features Extracted**: Highly complex spatial hierarchies. Excellent at finding specific structural patterns like atypical pigment networks or vascular structures.

### MobileNetV2
* **Architecture Style**: Uses "Depthwise Separable Convolutions" and "Inverted Residuals".
* **Why we used it**: Standard convolutions are computationally expensive. MobileNet splits them into two steps (filtering spatial info, then combining depth info), reducing computation by ~90%. 
* **Features Extracted**: Generalizable, lightweight features. It focuses on the most critical structural outlines rather than granular texture.
* **Advantage**: It is incredibly fast and designed specifically to run on mobile phones with low battery consumption.

### EfficientNetB0
* **Architecture Style**: Uses "Compound Scaling" (balancing network depth, width, and resolution mathematically rather than arbitrarily).
* **Why we used it**: It provides the highest accuracy per parameter. It is a highly optimized, modern architecture that often beats much larger models.
* **Features Extracted**: Extremely optimized feature maps that capture complex, nuanced variations (e.g., distinguishing between a seborrheic keratosis and an early melanoma).

---

## 2. Ensemble Architecture Diagrams

The project developed four distinct ensemble architectures to combine the predictions of the base models. 

### 1. Decoupled Weighted Voting (Soft Voting)
Uses the per-class Validation F1-scores as a mathematical multiplier for each model's prediction.

```mermaid
graph TD
    Image[Dermoscopic Image] --> VGG16
    Image --> ResNet50
    Image --> MobileNetV2
    Image --> EfficientNetB0
    
    VGG16 -->|Probabilities| Weight_V[Apply VGG F1 Weights]
    ResNet50 -->|Probabilities| Weight_R[Apply ResNet F1 Weights]
    MobileNetV2 -->|Probabilities| Weight_M[Apply MobileNet F1 Weights]
    EfficientNetB0 -->|Probabilities| Weight_E[Apply EfficientNet F1 Weights]
    
    Weight_V --> Sum[Sum Weighted Probabilities]
    Weight_R --> Sum
    Weight_M --> Sum
    Weight_E --> Sum
    
    Sum --> Argmax[Argmax]
    Argmax --> Final[Final Prediction]
```

### 2. Stacking Ensemble (Meta-Learner)
Uses a Machine Learning algorithm (Random Forest) to learn non-linear rules about when to trust which model.

```mermaid
graph TD
    Image[Dermoscopic Image] --> VGG16
    Image --> ResNet50
    Image --> MobileNetV2
    Image --> EfficientNetB0
    
    VGG16 -->|7 Probs| Concat
    ResNet50 -->|7 Probs| Concat
    MobileNetV2 -->|7 Probs| Concat
    EfficientNetB0 -->|7 Probs| Concat
    
    Concat[Concatenate into 28 Features] --> RF[Random Forest Meta-Learner]
    RF --> Final[Final Prediction]
```

### 3. Confidence-Gated Cascade (Mobile-Optimized)
A real-world engineering solution to save battery on mobile devices.

```mermaid
graph TD
    Image[Dermoscopic Image on Phone] --> MobileNet[MobileNetV2 Local Inference]
    MobileNet --> Prob[Max Probability]
    
    Prob -->|> 90%| Accept[Accept MobileNet Prediction]
    Prob -->|< 90%| Cloud[Send to Cloud API]
    
    Cloud --> Stack[Heavy Stacking Ensemble]
    Stack --> Return[Return Accurate Prediction]
```

### 4. Rank-Based Voting (Borda Count)
Ignores probability percentages entirely to protect against overconfident models.

```mermaid
graph TD
    Image[Dermoscopic Image] --> VGG16
    Image --> ResNet50
    Image --> MobileNetV2
    Image --> EfficientNetB0
    
    VGG16 -->|Order by Prob| Rank_V[Assign 0-6 Points]
    ResNet50 -->|Order by Prob| Rank_R[Assign 0-6 Points]
    MobileNetV2 -->|Order by Prob| Rank_M[Assign 0-6 Points]
    EfficientNetB0 -->|Order by Prob| Rank_E[Assign 0-6 Points]
    
    Rank_V --> Tally[Sum Points per Class]
    Rank_R --> Tally
    Rank_M --> Tally
    Rank_E --> Tally
    
    Tally --> Final[Class with Highest Score]
```
