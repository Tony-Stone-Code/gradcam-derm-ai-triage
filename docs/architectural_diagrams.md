# X-Skin Architectural Diagrams

This document contains the raw code for all the architectural diagrams and flowcharts you will need for your thesis (especially in Chapter 3). 

These diagrams are written in **Mermaid.js**, which is an industry-standard diagramming language. You can view these directly in any Markdown viewer (like GitHub or VS Code), or you can copy the code blocks below and paste them into [Mermaid Live](https://mermaid.live/) or **Draw.io** (via `Arrange -> Insert -> Advanced -> Mermaid`) to export them as high-quality PNGs for your Microsoft Word document.

---

## 1. High-Level System Architecture
**Placement**: Chapter 3.3.1 (Architectural Design)
**Description**: Shows the complete end-to-end flow from when a user uploads an image to when they receive the final Grad-CAM and diagnosis.

```mermaid
graph TD
    %% Define Nodes
    A[User Uploads Image] --> B[Image Preprocessing 224x224]
    
    %% Layer 1 OOD
    subgraph Layer 1: Pre-Model Image Sanity Check
        B --> C{Pixel Variance > 15?}
        C -- No --> REJECT[Reject: Solid Color]
        C -- Yes --> D{Edge Density > 1%?}
        D -- No --> REJECT[Reject: Featureless]
        D -- Yes --> E{HSV Skin Tone > 15%?}
        E -- No --> REJECT[Reject: Non-Skin Object]
    end
    
    %% Model Inference
    subgraph Deep Learning Inference
        E -- Yes --> F[Inference Engine]
        F --> G[Extract Feature Vectors]
        F --> H[Generate Raw Softmax Probabilities]
    end
    
    %% Layer 2 OOD
    subgraph Layer 2: Method-Aware OOD Check
        H --> I{Max Confidence > Threshold?}
        I -- No --> REJECT2[Reject: Low Confidence]
        I -- Yes --> J{Shannon Entropy < Threshold?}
        J -- No --> REJECT2[Reject: High Uncertainty]
        J -- Yes --> K{NV Bias Correction}
        K -- Fails --> REJECT2[Reject: False NV Bias]
    end
    
    %% XAI & Output
    subgraph Explainable AI & Output
        K -- Passes --> L[Generate Diagnosis]
        F -.-> M[Calculate Gradients from Final Conv Layer]
        M --> N[Generate Grad-CAM Heatmap]
        N --> O[Overlay Heatmap on Original Image]
    end
    
    L --> OUTPUT[Display Results to User]
    O --> OUTPUT
    REJECT --> ERROR[Display Red Error Message]
    REJECT2 --> ERROR

    %% Styling
    style REJECT fill:#ffcccc,stroke:#ff0000
    style REJECT2 fill:#ffcccc,stroke:#ff0000
    style ERROR fill:#ffcccc,stroke:#ff0000,stroke-width:2px
    style OUTPUT fill:#ccffcc,stroke:#00aa00,stroke-width:2px
```

---

## 2. Random Forest Stacking Ensemble Architecture
**Placement**: Chapter 3.3 (System Design) or Chapter 4.1.2 (Implementation Details)
**Description**: Shows exactly how the 4 baseline Convolutional Neural Networks are combined to create the superior Stacking Ensemble.

```mermaid
graph TD
    INPUT[Input Dermoscopic Image]
    
    subgraph Level 0: Base Learners CNNs
        INPUT --> M1[MobileNetV2]
        INPUT --> M2[ResNet50]
        INPUT --> M3[VGG16]
        INPUT --> M4[EfficientNetB0]
        
        M1 -->|7 Probabilities| L0_OUT
        M2 -->|7 Probabilities| L0_OUT
        M3 -->|7 Probabilities| L0_OUT
        M4 -->|7 Probabilities| L0_OUT
    end
    
    subgraph Level 1: Meta-Learner
        L0_OUT(Concatenate to 28-Dimensional Vector) --> RF[Random Forest Classifier]
        RF -->|Learn Inter-Model Correlations| DECISION{Final Ensemble Decision}
    end
    
    DECISION -->|Class 1| C1(MEL)
    DECISION -->|Class 2| C2(NV)
    DECISION -->|Class 3| C3(BCC)
    DECISION -->|Class 4| C4(AKIEC)
    DECISION -->|Class 5| C5(BKL)
    DECISION -->|Class 6| C6(DF)
    DECISION -->|Class 7| C7(VASC)
    
    %% Styling
    style INPUT fill:#e1f5fe,stroke:#01579b
    style RF fill:#fff9c4,stroke:#fbc02d
    style L0_OUT fill:#e8eaf6,stroke:#3f51b5
```

---

## 3. The Grad-CAM Pixel-Averaging Pipeline (For Ensembles)
**Placement**: Chapter 4.1.2 (XAI Implementation)
**Description**: Shows how explainability is achieved not just for one model, but combined across the entire ensemble.

```mermaid
graph LR
    IMG[Input Image]
    
    subgraph Individual Grad-CAM Generation
        IMG --> CNN1[MobileNetV2]
        IMG --> CNN2[ResNet50]
        IMG --> CNN3[VGG16]
        IMG --> CNN4[EfficientNetB0]
        
        CNN1 --> GC1[Heatmap 1]
        CNN2 --> GC2[Heatmap 2]
        CNN3 --> GC3[Heatmap 3]
        CNN4 --> GC4[Heatmap 4]
    end
    
    subgraph Ensemble Fusion
        GC1 --> MERGE((Pixel-Wise Mean Average))
        GC2 --> MERGE
        GC3 --> MERGE
        GC4 --> MERGE
        
        MERGE --> FINAL[Ensemble Collective Heatmap]
        FINAL --> OVERLAY[Overlay on Input Image]
    end
    
    style MERGE fill:#dcedc8,stroke:#689f38
    style FINAL fill:#fff9c4,stroke:#fbc02d
```

---

## How to use these in your thesis:
1. Go to **[Mermaid Live Editor](https://mermaid.live/)**.
2. Copy the code starting from `graph TD` down to the `style` tags.
3. Paste it into the left "Code" panel.
4. On the right panel, click the "Save" icon to download it as a high-resolution PNG file.
5. Insert the PNG into your Microsoft Word document.
