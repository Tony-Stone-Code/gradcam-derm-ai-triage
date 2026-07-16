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

---

## 3. Out-of-Distribution (OOD) Rejection Gate

### The Problem

The softmax activation function used in the final classification layer always produces a probability distribution that sums to exactly 1.0. This means the model is mathematically forced to assign 100% of its confidence across the seven known skin lesion classes, regardless of the input. If a user uploads a photograph of a landscape, a pet, or any image that is not a dermatoscopic skin lesion, the model will still return a diagnosis with apparent confidence. Without an additional safeguard, there is no mechanism to reject inputs that fall outside the domain the model was trained on.

### The Solution: A Two-Layer OOD Defence

To robustly filter out non-dermatoscopic images, the system passes the input through a two-layer validation framework.

#### Layer 1: Pre-Model Image Sanity Check (Model-Free)
Before any heavy inference models are loaded or executed, the image undergoes a set of fast, computer-vision sanity checks to reject obviously invalid inputs:
- **Pixel Standard Deviation**: Rejects images with a standard deviation `< 15`. This catches completely solid colors or pure black/white screens.
- **Edge Density**: Rejects images with an edge density `< 1%`. This catches featureless blobs like blank walls or untextured surfaces.
- **Skin-Tone Prevalence**: Evaluates the image in the HSV (Hue, Saturation, Value) color space. Rejects if `< 15%` of pixels fall into a broad warm hue range, effectively catching non-skin objects like calculators, mousepads, or screenshots.

#### Layer 2: Post-Model Confidence Check (Method-Aware Thresholds)
If the image passes Layer 1, it is processed by the model. The output probabilities are then subjected to a three-gate mathematical check:

```mermaid
graph TD
    Input["User Uploads Image"] --> Layer1{"Layer 1: Pre-Model Checks (StdDev, Edges, HSV)"}
    Layer1 -->|Fail| Reject1["REJECTED: Fails Image Sanity Check"]
    
    Layer1 -->|Pass| Inference["Ensemble Model Inference"]
    Inference --> Probs["Output: Softmax Probabilities (7 classes, sum = 1.0)"]
    Probs --> Gate3{"Gate 1: Top Class = NV and Confidence < 85%?"}

    Gate3 -->|Yes| Reject["REJECTED: NV Bias — Not a Valid Dermatoscopic Skin Lesion"]
    Gate3 -->|No| Gate1{"Gate 2: Max Confidence >= Threshold?"}

    Gate1 -->|Yes| Gate2{"Gate 3: Shannon Entropy <= Threshold?"}
    Gate1 -->|No| Reject2["REJECTED: Not a Valid Dermatoscopic Skin Lesion"]

    Gate2 -->|Yes| Accept["ACCEPTED: Display Diagnosis + Grad-CAM Heatmap"]
    Gate2 -->|No| Reject2

    style Reject fill:#e74c3c,color:#ffffff
    style Reject1 fill:#e74c3c,color:#ffffff
    style Reject2 fill:#e74c3c,color:#ffffff
    style Accept fill:#27ae60,color:#ffffff
```

Because different inference methods produce different mathematical distributions, Layer 2 uses **method-aware thresholds**:

#### 1. Single Model Thresholds
- **NV Bias Correction**: `Max Probability >= 40%` if top class is NV.
- **Confidence**: `Max Probability >= 35%`
- **Shannon Entropy**: `H(p) <= 1.8`

#### 2. Weighted Soft-Voting & Stacking Ensemble Thresholds
*Ensembles naturally spread probability across classes, so peak confidence is mathematically lower. The thresholds are relaxed to accommodate this.*
- **NV Bias Correction**: `Max Probability >= 30%` if top class is NV.
- **Confidence**: `Max Probability >= 20%`
- **Shannon Entropy**: `H(p) <= 1.85`

#### 3. Rank-Based Voting (Borda Count) Thresholds
*Rank-based voting does not use probabilities. Instead, each model assigns a rank (0-6) to each class. With 4 models and 7 classes, the maximum possible score is 24/84 (≈28.6%). A standard confidence threshold would always fail.*
- **Rank Margin Check**: Instead of checking the maximum score, the gate checks the **margin** between the first-place and second-place predictions. The top class must beat the runner-up by at least **0.5%** (`~0.4` rank points).

> **Note**: These thresholds are deliberately lenient. The heuristic-based OOD gate is a pragmatic first-line defence intended to reject only egregiously invalid inputs (blank images, random objects). The proper solution is a dedicated binary gatekeeper model trained on dermatoscopic vs. non-dermatoscopic images (see the Project Report, Section 6: Future Work).

### Rejection Behaviour

When any gate fails, the web application displays a red error banner reading "Image Rejected: Not a Valid Dermatoscopic Skin Lesion" (along with the exact margin or confidence that failed) and provides guidance instructing the user to upload a properly captured dermatoscopic image. No diagnosis, confidence score, or Grad-CAM heatmap is shown for rejected inputs.

---

## 4. Multi-Heatmap Ensemble Explainability (Grad-CAM)

To ensure the system remains transparent and trusted by clinicians, we implemented Gradient-weighted Class Activation Mapping (Grad-CAM). Grad-CAM generates a heatmap highlighting the exact pixels the CNN prioritized when making its decision.

### Single Model Explainability
When a single architecture (e.g., MobileNetV2) is selected, the application displays a single Grad-CAM overlay.

### Ensemble Multi-Heatmap Explainability
When an ensemble mode is selected, displaying a single heatmap is insufficient because it does not represent the "reasoning" of the full ensemble. To solve this, the pipeline generates **five distinct heatmaps**:

1. **Individual Model Attention Maps**: A 2x2 grid displaying the Grad-CAM outputs for VGG16, ResNet50, MobileNetV2, and EfficientNetB0 side-by-side. This allows the clinician to observe how different architectures focus on different pathological features.
2. **Collective Ensemble Attention (Pixel-Averaged)**: Because different CNN architectures produce final feature maps of varying spatial dimensions, the system resizes all heatmaps to a standardized `224x224` matrix. It then computes the pixel-wise mean (`np.mean`) across all four maps to generate a single **Ensemble Averaged Heatmap**. This provides a unified view of what the overall ensemble deemed important.
