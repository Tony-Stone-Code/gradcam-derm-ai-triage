> ---
> ## HOW TO INSERT THIS INTO YOUR WORD DOCUMENT
>
> **Step 1 — Copy the Text:** Select all the text below this guide box (starting from "CHAPTER THREE") and copy it.
>
> **Step 2 — Paste into Word:** Open your `final_year_project_v6.docx` file. Navigate to where Chapter Three begins (after the Chapter Two conclusion). Delete the existing Chapter Three placeholder content. Paste the copied text.
>
> **Step 3 — Format in Word:** After pasting:
>   - Apply your university's **Heading 1** style to "CHAPTER THREE" and "SYSTEM DESIGN AND METHODOLOGY".
>   - Apply **Heading 2** to sections 3.1, 3.2, 3.3, 3.4.
>   - Apply **Heading 3** to subsections 3.2.1, 3.2.2, etc.
>   - Apply **Heading 4** to any sub-subsections.
>   - Convert the markdown tables into Word tables using Insert → Table.
>   - Bold text marked with **double asterisks**.
>   - Italicise text marked with *single asterisks*.
>
> **Step 4 — Insert Diagrams:** For each `xml` code block labelled with a Figure number:
>   1. Open **draw.io** (https://app.diagrams.net).
>   2. Click **Extras → Edit Diagram** (or Ctrl+Shift+E).
>   3. Copy the XML code from inside the ` ```xml ` block and paste it into the draw.io editor.
>   4. Click **Close**. The diagram will render.
>   5. Export as **PNG** (File → Export as → PNG, set scale to 2x for high resolution).
>   6. In Word, place your cursor where the figure caption says "Figure 3.X" and use **Insert → Picture** to add the exported PNG.
>   7. Add the caption text below the image using your university's caption style.
>
> **Step 5 — References:** The references at the bottom of this chapter should be merged into your main References/Bibliography section at the end of the document. Remove duplicates if any already exist from Chapters 1 or 2.
>
> **Step 6 — Delete this guide box** from the final document before submission.
> ---

# CHAPTER THREE
# SYSTEM DESIGN AND METHODOLOGY

This chapter presents the complete system specification, architectural design, and engineering methodology of the X-Skin diagnostic framework. The chapter is structured to first establish the research methodology adopted for the study, followed by a comprehensive requirement analysis that identifies the functional, non-functional, and hardware specifications necessary for clinical viability. The system design section then translates these requirements into a modular, multi-stage software architecture encompassing data preprocessing, deep learning inference, mathematical ensembling, out-of-distribution safety gates, and explainable AI visualisation. Finally, the chapter concludes with a detailed examination of the user interface design and security considerations that govern the deployed web application.

The overarching design philosophy is guided by three pillars: **robustness** (achieved through multi-model ensemble architectures), **explainability** (achieved through Gradient-weighted Class Activation Mapping), and **clinical safety** (achieved through a Two-Layer Out-of-Distribution Defence architecture). These pillars directly address the research gaps identified in Chapter Two, namely the predominance of opaque, single-model systems in existing dermatological AI literature (Esteva et al., 2017; Holzinger et al., 2019).

---

## 3.1 Methodology

The research methodology adopted for this study follows a structured, multi-phase engineering pipeline comprising data acquisition, preprocessing, model training, ensemble construction, and clinical deployment. The methodology is designed to be reproducible and aligns with standard practices in applied deep learning for medical image analysis (Litjens et al., 2017).

The first phase involves the acquisition and rigorous preprocessing of the HAM10000 dermoscopic image dataset, including normalisation, augmentation, and stratified partitioning. The second phase involves the training and fine-tuning of four distinct Convolutional Neural Network (CNN) architectures using transfer learning from ImageNet pre-trained weights. The third phase—the system engineering phase—involves the structural integration of these trained models into advanced mathematical ensemble architectures, specifically Weighted Soft-Voting, Rank-Based Borda Count, and Random Forest Stacking, to maximise diagnostic sensitivity. This pipeline is subsequently encapsulated within a stateless web deployment framework, protected by pre-inference and post-inference safety gates.

Figure 3.1 illustrates the end-to-end methodology pipeline.

<!-- DRAW.IO DIAGRAM: Figure 3.1 — High-Level Methodology Pipeline -->
<!--
To use this diagram:
1. Open draw.io (https://app.diagrams.net)
2. Go to Extras → Edit Diagram (or press Ctrl+Shift+E)
3. Paste the XML below and click "Close"
-->
```xml
<mxGraphModel>
  <root>
    <mxCell id="0"/>
    <mxCell id="1" parent="0"/>
    <!-- Phase 1 -->
    <mxCell id="2" value="Phase 1: Data Acquisition&#xa;(HAM10000 Dataset)" style="rounded=1;whiteSpace=wrap;fillColor=#dae8fc;strokeColor=#6c8ebf;fontSize=12;fontStyle=1;" vertex="1" parent="1">
      <mxGeometry x="60" y="40" width="200" height="60" as="geometry"/>
    </mxCell>
    <mxCell id="3" value="Phase 2: Data Preprocessing&#xa;(Cleaning, Normalisation, Augmentation)" style="rounded=1;whiteSpace=wrap;fillColor=#dae8fc;strokeColor=#6c8ebf;fontSize=12;fontStyle=1;" vertex="1" parent="1">
      <mxGeometry x="310" y="40" width="240" height="60" as="geometry"/>
    </mxCell>
    <mxCell id="4" value="Phase 3: Transfer Learning&#xa;(VGG16, ResNet50, MobileNetV2,&#xa;EfficientNetB0)" style="rounded=1;whiteSpace=wrap;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=12;fontStyle=1;" vertex="1" parent="1">
      <mxGeometry x="600" y="40" width="240" height="60" as="geometry"/>
    </mxCell>
    <mxCell id="5" value="Phase 4: Ensemble Construction&#xa;(Soft-Voting, Borda Count,&#xa;RF Stacking)" style="rounded=1;whiteSpace=wrap;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=12;fontStyle=1;" vertex="1" parent="1">
      <mxGeometry x="130" y="140" width="240" height="60" as="geometry"/>
    </mxCell>
    <mxCell id="6" value="Phase 5: Clinical Deployment&#xa;(Streamlit Web App + OOD Defence&#xa;+ Grad-CAM XAI)" style="rounded=1;whiteSpace=wrap;fillColor=#fff2cc;strokeColor=#d6b656;fontSize=12;fontStyle=1;" vertex="1" parent="1">
      <mxGeometry x="430" y="140" width="260" height="60" as="geometry"/>
    </mxCell>
    <!-- Arrows -->
    <mxCell id="7" style="edgeStyle=orthogonalEdgeStyle;" edge="1" source="2" target="3" parent="1">
      <mxGeometry relative="1" as="geometry"/>
    </mxCell>
    <mxCell id="8" style="edgeStyle=orthogonalEdgeStyle;" edge="1" source="3" target="4" parent="1">
      <mxGeometry relative="1" as="geometry"/>
    </mxCell>
    <mxCell id="9" style="edgeStyle=orthogonalEdgeStyle;" edge="1" source="4" target="5" parent="1">
      <mxGeometry relative="1" as="geometry"/>
    </mxCell>
    <mxCell id="10" style="edgeStyle=orthogonalEdgeStyle;" edge="1" source="5" target="6" parent="1">
      <mxGeometry relative="1" as="geometry"/>
    </mxCell>
    <!-- Caption -->
    <mxCell id="11" value="Figure 3.1: End-to-end methodology pipeline, illustrating the progression from data acquisition&#xa;through model training, mathematical ensembling, and clinical deployment." style="text;align=center;fontSize=11;fontStyle=2;" vertex="1" parent="1">
      <mxGeometry x="100" y="220" width="600" height="40" as="geometry"/>
    </mxCell>
  </root>
</mxGraphModel>
```

---

## 3.2 System Specification

To ensure the framework meets both computational constraints and clinical usability standards, a comprehensive requirement analysis was conducted. The analysis considers the needs of multiple stakeholder groups and translates clinical expectations into measurable system capabilities.

### 3.2.1 Analysis of Requirements

The development and ultimate deployment of the deep learning framework necessitate distinct hardware and software profiles, separating the heavy computational load of training from the lightweight requirements of clinical inference.

**Hardware Requirements (Development Environment)**
Model training requires high-performance parallel computing to calculate gradients across millions of parameters. The models in this study were trained utilising cloud-based academic resources (Kaggle), specifically leveraging NVIDIA Tesla P100 and T4 Graphics Processing Units (GPUs) with 16 GB of dedicated VRAM. The training environment utilised Python 3.10, TensorFlow 2.x, and CUDA-enabled acceleration.

**Hardware Requirements (Deployment Environment)**
Thanks to the integration of lightweight backbones (e.g., MobileNetV2 at 3.4M parameters) and the Lazy Loading memory module, the system is designed for broad accessibility. Model inference can be executed on standard clinical workstations or edge devices without dedicated GPU acceleration.

*Table 3.1: Minimum Hardware Requirements for Deployment*

| Component | Minimum Specification |
|---|---|
| Processor | Multi-core CPU (e.g., Intel Core i3 or equivalent) |
| System RAM | 4 GB |
| Storage | 500 MB (for model weights) |
| GPU | Not required (CPU inference supported) |
| Network | Broadband internet (for cloud-hosted deployment) |

**Software Requirements**
The architectural stack is built upon the following specialised software libraries and frameworks, as summarised in Table 3.2.

*Table 3.2: Software Stack and Dependencies*

| Category | Technology | Purpose |
|---|---|---|
| Programming Language | Python 3.10+ | Core development language |
| Deep Learning | TensorFlow 2.x / Keras | Model architecture, transfer learning, gradient backpropagation |
| Computer Vision | OpenCV (cv2) | Layer 1 heuristic validation (Canny edge detection, HSV colour space) |
| Numerical Computation | NumPy | Matrix manipulation, array operations |
| Machine Learning | Scikit-learn | Class weighting, LabelEncoder, Random Forest meta-learner |
| Data Handling | Pandas | Dataset metadata management |
| Serialisation | Joblib | Saving/loading the trained Random Forest meta-learner |
| Deployment Interface | Streamlit | Interactive, stateless web application dashboard |
| Visualisation | Plotly, Matplotlib | Interactive probability charts, training curve plots |
| Cloud Hosting | HuggingFace Spaces | Production deployment of the web application |

### 3.2.2 Stakeholder Analysis

The X-Skin framework is designed to serve multiple stakeholder groups within the clinical triage workflow. Table 3.3 identifies the primary stakeholders and their respective needs.

*Table 3.3: Stakeholder Analysis*

| Stakeholder | Role | Key Need |
|---|---|---|
| **Dermatologists** | Expert clinicians who make final diagnoses | Require Grad-CAM heatmaps to verify that the AI focuses on clinically meaningful features (e.g., lesion borders, pigment asymmetry) before trusting the prediction. |
| **General Practitioners (GPs)** | Frontline doctors in rural/underserved areas | Require a simple, fast triage tool that flags suspicious lesions (especially MEL and BCC) for specialist referral, reducing diagnostic delays. |
| **Patients** | End beneficiaries of the diagnostic process | Require timely, accurate screening that does not produce false reassurance (false negatives) on potentially malignant lesions. |
| **Researchers / Developers** | Academic and technical contributors | Require a modular, extensible architecture where new models and ensemble strategies can be integrated without rewriting the deployment pipeline. |

### 3.2.3 Functional Requirements

Functional requirements define the core capabilities the system must execute to provide diagnostic value to stakeholders, including frontline clinicians and general practitioners.

| ID | Requirement | Description |
|---|---|---|
| FR-01 | **Image Ingestion** | The system must provide a user interface capable of accepting digital image uploads in standard formats (JPEG, PNG) as well as direct camera capture from clinical devices. |
| FR-02 | **Sanity Validation (Layer 1)** | The system must mathematically evaluate the uploaded image for pixel variance, edge density, and human skin-tone prevalence before invoking the machine learning models, thereby preventing wasteful GPU computation on invalid inputs. |
| FR-03 | **Multi-Model Inference** | The system must successfully route the validated image tensor through four distinct CNN architectures (VGG16, ResNet50, MobileNetV2, EfficientNetB0) to generate raw softmax probability arrays. |
| FR-04 | **Mathematical Ensembling** | The system must aggregate individual model outputs using at least three distinct ensemble methods: Weighted Soft-Voting, Rank-Based Borda Count, and Random Forest Stacking. |
| FR-05 | **Confidence Validation (Layer 2)** | The system must evaluate the resulting probabilities using Shannon Entropy and method-aware confidence thresholds to prevent unwarranted diagnoses on ambiguous inputs. |
| FR-06 | **Explainable Visualisation** | The system must generate and display class-discriminative Grad-CAM heatmaps, highlighting the specific pathological structures that influenced the prediction. For ensemble modes, pixel-averaged heatmaps across all base learners must be generated. |
| FR-07 | **Diagnostic Output** | The system must display the predicted diagnostic class, a confidence percentage, an interactive probability distribution chart, and clinical guidance for low-confidence predictions. |

### 3.2.4 Non-functional Requirements

Non-functional requirements dictate the operational constraints and quality attributes of the system architecture.

| ID | Requirement | Description |
|---|---|---|
| NFR-01 | **Low-Latency Execution** | The end-to-end prediction pipeline must execute in ≤ 2.0 seconds under optimal network conditions to support rapid clinical triage. |
| NFR-02 | **Stateless Processing** | To comply with patient data privacy principles (aligned with GDPR and the Ghana Data Protection Act, 2012), the application must process all imagery in volatile memory (RAM) and securely discard the arrays immediately after prediction without persistent database storage. |
| NFR-03 | **Memory Efficiency (Lazy Loading)** | The system must implement a Lazy Loading module to defer the loading of neural network weights (each 50–500 MB) into system memory until explicitly requested by the user, thereby preventing cloud server boot-time timeouts and RAM exhaustion. |
| NFR-04 | **Fail-Safe Architecture** | The system must default to a rejection state when encountering ambiguous or non-skin inputs, prioritising patient safety over forced classifications. |
| NFR-05 | **Scalability** | The modular inference engine must support the addition of new CNN base learners without modification to the ensemble or UI logic. |

### 3.2.5 Use Cases

Figure 3.2 illustrates the primary use cases supported by the X-Skin framework.

<!-- DRAW.IO DIAGRAM: Figure 3.2 — Use Case Diagram -->
```xml
<mxGraphModel>
  <root>
    <mxCell id="0"/>
    <mxCell id="1" parent="0"/>
    <!-- System Boundary -->
    <mxCell id="2" value="X-Skin Diagnostic System" style="shape=mxgraph.sysml.package;labelX=110;align=left;spacingLeft=10;fontSize=14;fontStyle=1;fillColor=#f5f5f5;strokeColor=#666666;" vertex="1" parent="1">
      <mxGeometry x="180" y="20" width="420" height="380" as="geometry"/>
    </mxCell>
    <!-- Actor: Clinician -->
    <mxCell id="3" value="Clinician&#xa;(GP / Dermatologist)" style="shape=mxgraph.sysml.actorStickMan;fontSize=11;fontStyle=1;" vertex="1" parent="1">
      <mxGeometry x="40" y="150" width="80" height="100" as="geometry"/>
    </mxCell>
    <!-- Use Cases -->
    <mxCell id="10" value="UC1: Upload&#xa;Dermoscopic Image" style="ellipse;whiteSpace=wrap;fillColor=#dae8fc;strokeColor=#6c8ebf;fontSize=11;" vertex="1" parent="1">
      <mxGeometry x="220" y="40" width="160" height="60" as="geometry"/>
    </mxCell>
    <mxCell id="11" value="UC2: Select&#xa;Inference Mode" style="ellipse;whiteSpace=wrap;fillColor=#dae8fc;strokeColor=#6c8ebf;fontSize=11;" vertex="1" parent="1">
      <mxGeometry x="420" y="40" width="160" height="60" as="geometry"/>
    </mxCell>
    <mxCell id="12" value="UC3: Receive&#xa;AI Diagnosis" style="ellipse;whiteSpace=wrap;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=11;" vertex="1" parent="1">
      <mxGeometry x="220" y="130" width="160" height="60" as="geometry"/>
    </mxCell>
    <mxCell id="13" value="UC4: View Grad-CAM&#xa;Explainability Heatmap" style="ellipse;whiteSpace=wrap;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=11;" vertex="1" parent="1">
      <mxGeometry x="420" y="130" width="160" height="60" as="geometry"/>
    </mxCell>
    <mxCell id="14" value="UC5: Receive OOD&#xa;Rejection Warning" style="ellipse;whiteSpace=wrap;fillColor=#f8cecc;strokeColor=#b85450;fontSize=11;" vertex="1" parent="1">
      <mxGeometry x="220" y="220" width="160" height="60" as="geometry"/>
    </mxCell>
    <mxCell id="15" value="UC6: View Probability&#xa;Distribution Chart" style="ellipse;whiteSpace=wrap;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=11;" vertex="1" parent="1">
      <mxGeometry x="420" y="220" width="160" height="60" as="geometry"/>
    </mxCell>
    <mxCell id="16" value="UC7: Use Camera&#xa;for Live Capture" style="ellipse;whiteSpace=wrap;fillColor=#dae8fc;strokeColor=#6c8ebf;fontSize=11;" vertex="1" parent="1">
      <mxGeometry x="310" y="310" width="160" height="60" as="geometry"/>
    </mxCell>
    <!-- Associations -->
    <mxCell id="20" edge="1" source="3" target="10" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
    <mxCell id="21" edge="1" source="3" target="11" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
    <mxCell id="22" edge="1" source="3" target="12" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
    <mxCell id="23" edge="1" source="3" target="13" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
    <mxCell id="24" edge="1" source="3" target="14" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
    <mxCell id="25" edge="1" source="3" target="15" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
    <mxCell id="26" edge="1" source="3" target="16" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
    <!-- Caption -->
    <mxCell id="30" value="Figure 3.2: Use Case Diagram for the X-Skin Diagnostic Framework" style="text;align=center;fontSize=11;fontStyle=2;" vertex="1" parent="1">
      <mxGeometry x="180" y="410" width="420" height="30" as="geometry"/>
    </mxCell>
  </root>
</mxGraphModel>
```

**Use Case Descriptions:**

**UC1 — Upload Dermoscopic Image**: The clinician uploads a JPEG or PNG dermoscopic image via the web interface. The system validates the file format and renders a preview.

**UC2 — Select Inference Mode**: The clinician selects from available inference modes via the sidebar: a single CNN model (e.g., MobileNetV2), or an ensemble method (Weighted Soft-Voting, Rank-Based Voting, or Random Forest Stacking).

**UC3 — Receive AI Diagnosis**: Upon successful inference and OOD validation, the system displays the predicted diagnostic class (e.g., MEL, NV, BCC) alongside a confidence percentage and a clinical advisory note for low-confidence predictions.

**UC4 — View Grad-CAM Explainability Heatmap**: The clinician accesses the Explainability tab to view class-discriminative Grad-CAM heatmaps. In ensemble mode, both a pixel-averaged collective heatmap and individual per-model heatmaps are displayed.

**UC5 — Receive OOD Rejection Warning**: If the uploaded image fails either Layer 1 (pre-model) or Layer 2 (post-model) validation, the system halts inference and displays a red error banner explaining the specific failure reason (e.g., insufficient skin-tone pixels, excessive Shannon Entropy).

**UC6 — View Probability Distribution Chart**: The clinician accesses the Probabilities tab to view an interactive Plotly bar chart showing the confidence distribution across all seven diagnostic classes.

**UC7 — Use Camera for Live Capture**: The clinician may use their device camera for real-time image capture directly within the web application, enabling point-of-care triage without prior image storage.

---

## 3.3 System Design

The system design translates the clinical and computational requirements into a structured, modular software architecture. This section presents the conceptual architecture, the data flow pipeline, the mathematical ensemble framework, and the Two-Layer OOD Defence mechanism.

### 3.3.1 Architectural Design

The conceptual architecture of the X-Skin framework operates as a multi-stage pipeline. The input layer consists of the user interface where the raw image is uploaded. This image is immediately passed to the **Layer 1 Pre-Check Gate**, which acts as a deterministic firewall utilising OpenCV heuristics to filter out solid colours, featureless blobs, and non-skin objects.

Images that successfully pass Layer 1 enter the **Deep Learning Inference Engine**. Here, the image undergoes spatial resizing to 224 × 224 pixels and architecture-specific normalisation before being distributed to the ensemble of transfer learning backbones (MobileNetV2, ResNet50, VGG16, and EfficientNetB0). The outputs of these models are aggregated via the selected mathematical ensemble method. The final aggregated prediction is subsequently passed to the **Layer 2 Confidence Gate**, which calculates the Shannon Entropy of the final distribution. Concurrently, gradients are extracted from the final convolutional layers to generate the pixel-averaged Grad-CAM heatmaps. If Layer 2 validates the confidence metrics, the final diagnosis and XAI heatmaps are rendered to the user.

Figure 3.3 illustrates the complete system architecture.

<!-- DRAW.IO DIAGRAM: Figure 3.3 — High-Level System Architecture -->
```xml
<mxGraphModel>
  <root>
    <mxCell id="0"/>
    <mxCell id="1" parent="0"/>
    <!-- Input -->
    <mxCell id="2" value="User Uploads&#xa;Dermoscopic Image" style="rounded=1;whiteSpace=wrap;fillColor=#e1f5fe;strokeColor=#01579b;fontSize=12;fontStyle=1;" vertex="1" parent="1">
      <mxGeometry x="320" y="20" width="180" height="50" as="geometry"/>
    </mxCell>
    <mxCell id="3" value="Resize to 224×224" style="rounded=1;whiteSpace=wrap;fillColor=#e1f5fe;strokeColor=#01579b;fontSize=11;" vertex="1" parent="1">
      <mxGeometry x="340" y="90" width="140" height="40" as="geometry"/>
    </mxCell>
    <!-- Layer 1 Box -->
    <mxCell id="100" value="LAYER 1: Pre-Model Image Sanity Check (Model-Free)" style="swimlane;startSize=30;fillColor=#fff2cc;strokeColor=#d6b656;fontSize=12;fontStyle=1;" vertex="1" parent="1">
      <mxGeometry x="200" y="150" width="420" height="140" as="geometry"/>
    </mxCell>
    <mxCell id="4" value="Check 1:&#xa;Pixel Variance&#xa;(std &lt; 15?)" style="rhombus;whiteSpace=wrap;fillColor=#fff2cc;strokeColor=#d6b656;fontSize=10;" vertex="1" parent="100">
      <mxGeometry x="10" y="40" width="120" height="80" as="geometry"/>
    </mxCell>
    <mxCell id="5" value="Check 2:&#xa;Edge Density&#xa;(&lt; 1%?)" style="rhombus;whiteSpace=wrap;fillColor=#fff2cc;strokeColor=#d6b656;fontSize=10;" vertex="1" parent="100">
      <mxGeometry x="150" y="40" width="120" height="80" as="geometry"/>
    </mxCell>
    <mxCell id="6" value="Check 3:&#xa;HSV Skin-Tone&#xa;(&lt; 15%?)" style="rhombus;whiteSpace=wrap;fillColor=#fff2cc;strokeColor=#d6b656;fontSize=10;" vertex="1" parent="100">
      <mxGeometry x="290" y="40" width="120" height="80" as="geometry"/>
    </mxCell>
    <mxCell id="7" style="edgeStyle=orthogonalEdgeStyle;" edge="1" source="4" target="5" parent="100">
      <mxGeometry relative="1" as="geometry"/>
    </mxCell>
    <mxCell id="8" style="edgeStyle=orthogonalEdgeStyle;" edge="1" source="5" target="6" parent="100">
      <mxGeometry relative="1" as="geometry"/>
    </mxCell>
    <!-- Inference Engine -->
    <mxCell id="200" value="Deep Learning Inference Engine" style="swimlane;startSize=25;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=12;fontStyle=1;" vertex="1" parent="1">
      <mxGeometry x="200" y="310" width="420" height="100" as="geometry"/>
    </mxCell>
    <mxCell id="20" value="VGG16" style="rounded=1;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=10;" vertex="1" parent="200">
      <mxGeometry x="10" y="40" width="90" height="40" as="geometry"/>
    </mxCell>
    <mxCell id="21" value="ResNet50" style="rounded=1;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=10;" vertex="1" parent="200">
      <mxGeometry x="110" y="40" width="90" height="40" as="geometry"/>
    </mxCell>
    <mxCell id="22" value="MobileNetV2" style="rounded=1;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=10;" vertex="1" parent="200">
      <mxGeometry x="210" y="40" width="90" height="40" as="geometry"/>
    </mxCell>
    <mxCell id="23" value="EfficientNetB0" style="rounded=1;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=10;" vertex="1" parent="200">
      <mxGeometry x="310" y="40" width="100" height="40" as="geometry"/>
    </mxCell>
    <!-- Ensemble -->
    <mxCell id="30" value="Mathematical Ensemble Aggregation&#xa;(Soft-Voting / Borda Count / RF Stacking)" style="rounded=1;whiteSpace=wrap;fillColor=#e1d5e7;strokeColor=#9673a6;fontSize=11;fontStyle=1;" vertex="1" parent="1">
      <mxGeometry x="270" y="430" width="280" height="50" as="geometry"/>
    </mxCell>
    <!-- Layer 2 Box -->
    <mxCell id="300" value="LAYER 2: Post-Model Confidence Gate" style="swimlane;startSize=25;fillColor=#f8cecc;strokeColor=#b85450;fontSize=12;fontStyle=1;" vertex="1" parent="1">
      <mxGeometry x="230" y="500" width="360" height="80" as="geometry"/>
    </mxCell>
    <mxCell id="31" value="NV Bias Check" style="rounded=1;fillColor=#f8cecc;strokeColor=#b85450;fontSize=10;" vertex="1" parent="300">
      <mxGeometry x="10" y="35" width="100" height="35" as="geometry"/>
    </mxCell>
    <mxCell id="32" value="Confidence Gate" style="rounded=1;fillColor=#f8cecc;strokeColor=#b85450;fontSize=10;" vertex="1" parent="300">
      <mxGeometry x="130" y="35" width="100" height="35" as="geometry"/>
    </mxCell>
    <mxCell id="33" value="Shannon Entropy" style="rounded=1;fillColor=#f8cecc;strokeColor=#b85450;fontSize=10;" vertex="1" parent="300">
      <mxGeometry x="250" y="35" width="100" height="35" as="geometry"/>
    </mxCell>
    <!-- XAI -->
    <mxCell id="40" value="Grad-CAM&#xa;Heatmap Generation" style="rounded=1;whiteSpace=wrap;fillColor=#fff2cc;strokeColor=#d6b656;fontSize=11;fontStyle=1;" vertex="1" parent="1">
      <mxGeometry x="660" y="380" width="140" height="60" as="geometry"/>
    </mxCell>
    <!-- Outputs -->
    <mxCell id="50" value="✅ Diagnosis + Heatmap&#xa;Displayed to Clinician" style="rounded=1;whiteSpace=wrap;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=12;fontStyle=1;" vertex="1" parent="1">
      <mxGeometry x="310" y="610" width="200" height="50" as="geometry"/>
    </mxCell>
    <mxCell id="51" value="❌ REJECT:&#xa;Red Error Banner" style="rounded=1;whiteSpace=wrap;fillColor=#f8cecc;strokeColor=#b85450;fontSize=12;fontStyle=1;" vertex="1" parent="1">
      <mxGeometry x="660" y="200" width="140" height="50" as="geometry"/>
    </mxCell>
    <!-- Arrows -->
    <mxCell id="60" style="edgeStyle=orthogonalEdgeStyle;" edge="1" source="2" target="3" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
    <mxCell id="61" style="edgeStyle=orthogonalEdgeStyle;" edge="1" source="3" target="100" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
    <mxCell id="62" value="PASS" style="edgeStyle=orthogonalEdgeStyle;fontStyle=1;fontSize=10;labelBackgroundColor=#d5e8d4;" edge="1" source="100" target="200" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
    <mxCell id="63" value="FAIL" style="edgeStyle=orthogonalEdgeStyle;fontStyle=1;fontSize=10;labelBackgroundColor=#f8cecc;strokeColor=#b85450;" edge="1" source="6" target="51" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
    <mxCell id="64" style="edgeStyle=orthogonalEdgeStyle;" edge="1" source="200" target="30" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
    <mxCell id="65" style="edgeStyle=orthogonalEdgeStyle;" edge="1" source="30" target="300" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
    <mxCell id="66" value="PASS" style="edgeStyle=orthogonalEdgeStyle;fontStyle=1;fontSize=10;labelBackgroundColor=#d5e8d4;" edge="1" source="300" target="50" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
    <mxCell id="67" style="edgeStyle=orthogonalEdgeStyle;dashed=1;" edge="1" source="200" target="40" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
    <mxCell id="68" style="edgeStyle=orthogonalEdgeStyle;dashed=1;" edge="1" source="40" target="50" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
    <!-- Caption -->
    <mxCell id="70" value="Figure 3.3: High-Level System Architecture of the X-Skin Framework, showing the two-layer&#xa;OOD defence, deep learning inference, ensemble aggregation, and Grad-CAM explainability." style="text;align=center;fontSize=11;fontStyle=2;" vertex="1" parent="1">
      <mxGeometry x="180" y="680" width="500" height="40" as="geometry"/>
    </mxCell>
  </root>
</mxGraphModel>
```

#### 3.3.1.1 Operational Flow

The operational workflow defines the sequence of interactions a clinician experiences when utilising the system. Figure 3.4 illustrates the decision tree, including both success and fallback rejection paths.

**Step 1 — Initiation**: The clinician accesses the stateless web interface and uploads a localised dermoscopic image of a patient's lesion, or uses the device camera for live capture.
**Step 2 — Fallback Path A (Immediate Rejection)**: If the uploaded file is a standard photograph, the Layer 1 gate detects insufficient edge density or an invalid HSV profile. The system immediately halts execution and displays a red error banner.
**Step 3 — Success Path**: If the image represents a valid lesion, it is seamlessly routed to the inference engine. The clinician selects their desired ensemble mode.
**Step 4 — Fallback Path B (Uncertainty Rejection)**: If the ensemble generates a flat probability distribution, the Layer 2 gate detects that the Shannon Entropy exceeds the maximum safe threshold. The system aborts the diagnosis and advises the clinician to perform a physical biopsy.
**Step 5 — Final Output**: For valid, confident inferences, the system displays the predicted diagnostic class, the calculated probability metrics, and the side-by-side Grad-CAM visualisations.

<!-- DRAW.IO DIAGRAM: Figure 3.4 — Operational Flowchart -->
```xml
<mxGraphModel>
  <root>
    <mxCell id="0"/>
    <mxCell id="1" parent="0"/>
    <!-- Start -->
    <mxCell id="2" value="Clinician Uploads Image" style="ellipse;whiteSpace=wrap;fillColor=#e1f5fe;strokeColor=#01579b;fontSize=12;fontStyle=1;" vertex="1" parent="1">
      <mxGeometry x="250" y="20" width="200" height="50" as="geometry"/>
    </mxCell>
    <!-- Layer 1 Decision -->
    <mxCell id="3" value="Layer 1:&#xa;Pre-Model&#xa;Sanity Check?" style="rhombus;whiteSpace=wrap;fillColor=#fff2cc;strokeColor=#d6b656;fontSize=11;fontStyle=1;" vertex="1" parent="1">
      <mxGeometry x="275" y="100" width="150" height="100" as="geometry"/>
    </mxCell>
    <!-- Reject A -->
    <mxCell id="4" value="REJECT:&#xa;Display Red Error&#xa;(Not a skin image)" style="rounded=1;whiteSpace=wrap;fillColor=#f8cecc;strokeColor=#b85450;fontSize=11;fontStyle=1;" vertex="1" parent="1">
      <mxGeometry x="520" y="115" width="180" height="60" as="geometry"/>
    </mxCell>
    <!-- Select Model -->
    <mxCell id="5" value="Clinician Selects&#xa;Inference Mode" style="rounded=1;whiteSpace=wrap;fillColor=#dae8fc;strokeColor=#6c8ebf;fontSize=11;" vertex="1" parent="1">
      <mxGeometry x="280" y="230" width="140" height="50" as="geometry"/>
    </mxCell>
    <!-- Run Inference -->
    <mxCell id="6" value="CNN Ensemble&#xa;Inference" style="rounded=1;whiteSpace=wrap;fillColor=S#d5e8d4;strokeColor=#82b366;fontSize=11;fontStyle=1;" vertex="1" parent="1">
      <mxGeometry x="280" y="310" width="140" height="50" as="geometry"/>
    </mxCell>
    <!-- Layer 2 Decision -->
    <mxCell id="7" value="Layer 2:&#xa;Confidence +&#xa;Entropy Check?" style="rhombus;whiteSpace=wrap;fillColor=#fff2cc;strokeColor=#d6b656;fontSize=11;fontStyle=1;" vertex="1" parent="1">
      <mxGeometry x="275" y="390" width="150" height="100" as="geometry"/>
    </mxCell>
    <!-- Reject B -->
    <mxCell id="8" value="REJECT:&#xa;Advise Biopsy&#xa;(High uncertainty)" style="rounded=1;whiteSpace=wrap;fillColor=#f8cecc;strokeColor=#b85450;fontSize=11;fontStyle=1;" vertex="1" parent="1">
      <mxGeometry x="520" y="405" width="180" height="60" as="geometry"/>
    </mxCell>
    <!-- Generate XAI -->
    <mxCell id="9" value="Generate Grad-CAM&#xa;Heatmaps" style="rounded=1;whiteSpace=wrap;fillColor=#fff2cc;strokeColor=#d6b656;fontSize=11;" vertex="1" parent="1">
      <mxGeometry x="280" y="520" width="140" height="50" as="geometry"/>
    </mxCell>
    <!-- Final Output -->
    <mxCell id="10" value="Display Diagnosis,&#xa;Probabilities, and&#xa;Grad-CAM to Clinician" style="ellipse;whiteSpace=wrap;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=12;fontStyle=1;" vertex="1" parent="1">
      <mxGeometry x="250" y="600" width="200" height="70" as="geometry"/>
    </mxCell>
    <!-- Arrows -->
    <mxCell id="20" edge="1" source="2" target="3" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
    <mxCell id="21" value="FAIL" style="edgeStyle=orthogonalEdgeStyle;strokeColor=#b85450;fontStyle=1;fontSize=10;" edge="1" source="3" target="4" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
    <mxCell id="22" value="PASS" style="edgeStyle=orthogonalEdgeStyle;strokeColor=#82b366;fontStyle=1;fontSize=10;" edge="1" source="3" target="5" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
    <mxCell id="23" edge="1" source="5" target="6" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
    <mxCell id="24" edge="1" source="6" target="7" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
    <mxCell id="25" value="FAIL" style="edgeStyle=orthogonalEdgeStyle;strokeColor=#b85450;fontStyle=1;fontSize=10;" edge="1" source="7" target="8" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
    <mxCell id="26" value="PASS" style="edgeStyle=orthogonalEdgeStyle;strokeColor=#82b366;fontStyle=1;fontSize=10;" edge="1" source="7" target="9" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
    <mxCell id="27" edge="1" source="9" target="10" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
    <!-- Caption -->
    <mxCell id="30" value="Figure 3.4: Operational Decision Flowchart mapping the clinician experience,&#xa;including Layer 1 and Layer 2 fallback rejection paths." style="text;align=center;fontSize=11;fontStyle=2;" vertex="1" parent="1">
      <mxGeometry x="180" y="690" width="440" height="40" as="geometry"/>
    </mxCell>
  </root>
</mxGraphModel>
```

#### 3.3.1.2 Random Forest Stacking Ensemble Architecture

To capture non-linear inter-model relationships and resolve specific inter-class confusions (such as MEL vs. NV), a Random Forest Stacking Ensemble was implemented as the highest-performing inference mode. Figure 3.5 illustrates the two-level stacking architecture.

**Level 0 (Base Learners):** Each of the four pre-trained CNN architectures independently processes the input dermoscopic image and outputs a softmax probability vector of length 7.
**Level 1 (Meta-Learner):** The four probability vectors are concatenated into a single 28-dimensional feature vector. A Random Forest classifier, trained on the validation set, ingests this vector and learns complex conditional decision rules.

<!-- DRAW.IO DIAGRAM: Figure 3.5 — Random Forest Stacking Ensemble -->
```xml
<mxGraphModel>
  <root>
    <mxCell id="0"/>
    <mxCell id="1" parent="0"/>
    <!-- Input -->
    <mxCell id="2" value="Input Dermoscopic Image&#xa;(224 × 224 × 3)" style="rounded=1;whiteSpace=wrap;fillColor=#e1f5fe;strokeColor=#01579b;fontSize=12;fontStyle=1;" vertex="1" parent="1">
      <mxGeometry x="270" y="20" width="220" height="50" as="geometry"/>
    </mxCell>
    <!-- Level 0 Header -->
    <mxCell id="100" value="Level 0: Base Learners (Pre-trained CNNs)" style="swimlane;startSize=25;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=12;fontStyle=1;" vertex="1" parent="1">
      <mxGeometry x="100" y="100" width="560" height="110" as="geometry"/>
    </mxCell>
    <mxCell id="10" value="VGG16&#xa;(138M params)&#xa;→ 7 probs" style="rounded=1;whiteSpace=wrap;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=10;" vertex="1" parent="100">
      <mxGeometry x="10" y="35" width="120" height="60" as="geometry"/>
    </mxCell>
    <mxCell id="11" value="ResNet50&#xa;(25.6M params)&#xa;→ 7 probs" style="rounded=1;whiteSpace=wrap;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=10;" vertex="1" parent="100">
      <mxGeometry x="150" y="35" width="120" height="60" as="geometry"/>
    </mxCell>
    <mxCell id="12" value="MobileNetV2&#xa;(3.4M params)&#xa;→ 7 probs" style="rounded=1;whiteSpace=wrap;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=10;" vertex="1" parent="100">
      <mxGeometry x="290" y="35" width="120" height="60" as="geometry"/>
    </mxCell>
    <mxCell id="13" value="EfficientNetB0&#xa;(5.3M params)&#xa;→ 7 probs" style="rounded=1;whiteSpace=wrap;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=10;" vertex="1" parent="100">
      <mxGeometry x="430" y="35" width="120" height="60" as="geometry"/>
    </mxCell>
    <!-- Concatenation -->
    <mxCell id="20" value="Concatenate → 28-Dimensional Feature Vector&#xa;(4 models × 7 classes)" style="rounded=1;whiteSpace=wrap;fillColor=#e8eaf6;strokeColor=#3f51b5;fontSize=11;fontStyle=1;" vertex="1" parent="1">
      <mxGeometry x="220" y="240" width="320" height="50" as="geometry"/>
    </mxCell>
    <!-- Level 1 -->
    <mxCell id="300" value="Level 1: Meta-Learner" style="swimlane;startSize=25;fillColor=#fff2cc;strokeColor=#d6b656;fontSize=12;fontStyle=1;" vertex="1" parent="1">
      <mxGeometry x="240" y="320" width="280" height="80" as="geometry"/>
    </mxCell>
    <mxCell id="30" value="Random Forest Classifier&#xa;(Learns non-linear inter-model correlations)" style="rounded=1;whiteSpace=wrap;fillColor=#fff2cc;strokeColor=#d6b656;fontSize=10;" vertex="1" parent="300">
      <mxGeometry x="15" y="30" width="250" height="40" as="geometry"/>
    </mxCell>
    <!-- Output classes -->
    <mxCell id="40" value="Final Ensemble Prediction&#xa;MEL | NV | BCC | AKIEC | BKL | DF | VASC" style="rounded=1;whiteSpace=wrap;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=12;fontStyle=1;" vertex="1" parent="1">
      <mxGeometry x="230" y="430" width="300" height="50" as="geometry"/>
    </mxCell>
    <!-- Arrows -->
    <mxCell id="50" edge="1" source="2" target="100" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
    <mxCell id="51" edge="1" source="100" target="20" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
    <mxCell id="52" edge="1" source="20" target="300" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
    <mxCell id="53" edge="1" source="300" target="40" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
    <!-- Caption -->
    <mxCell id="60" value="Figure 3.5: Random Forest Stacking Ensemble Architecture showing the two-level&#xa;meta-learning pipeline from base CNN outputs to final diagnostic prediction." style="text;align=center;fontSize=11;fontStyle=2;" vertex="1" parent="1">
      <mxGeometry x="150" y="500" width="460" height="40" as="geometry"/>
    </mxCell>
  </root>
</mxGraphModel>
```

#### 3.3.1.3 Weighted Soft-Voting Ensemble

The Weighted Soft-Voting Ensemble provides a linear, interpretable method for combining the predictions of all four base CNNs. Unlike naive uniform voting (where each model has equal influence), this approach assigns class-specific weights derived from each model's validation F1-score, allowing architecturally stronger models to exert greater influence on classes where they excel.

**Mathematical Formulation:**
Let P_m(c) denote the predicted probability from model m for class c, and let W_m(c) denote the normalised F1-score weight of model m for class c. The final ensemble score for each class is computed as established in standard weighted voting heuristics (Kittler et al., 1998):

    final_score(c) = Σ_m [ W_m(c) × P_m(c) ] / Σ_m [ W_m(c) ]      (Eq. 3.1)

    prediction = argmax_c ( final_score(c) )                       (Eq. 3.2)

The per-class weighting coefficients are pre-computed during the training phase and stored as a lightweight JSON file (`ensemble_weights.json`), enabling instant retrieval at inference time without recomputation.

#### 3.3.1.4 Rank-Based Voting Ensemble (Borda Count)

To provide a mathematically robust ensemble that is completely immune to neural network overconfidence, a Rank-Based Voting system based on the Borda Count method was implemented. This ensemble evaluates the ordinal ranking of predictions rather than their raw probability magnitudes.

**Mathematical Formulation:**
For each input image, each of the M = 4 models ranks the C = 7 classes by predicted probability. The class ranked first receives (C - 1) = 6 points, the class ranked second receives 5 points, and so on, down to 0 points for the class ranked last. The Borda Score for each class c is the sum of its rank points across all models (De Borda, 1781; Emerson, 2013):

    BordaScore(c) = Σ_m rank_m(c)                                  (Eq. 3.3)

    prediction = argmax_c ( BordaScore(c) )                        (Eq. 3.4)

The maximum possible Borda Score for any class is M × (C - 1) = 4 × 6 = 24 points. The normalised score is computed as BordaScore(c) / Σ_c BordaScore(c) to produce a pseudo-probability distribution. This mathematical property guarantees equal voting power across all base learners regardless of their individual calibration quality.

#### 3.3.1.5 Ensemble Explainability (Pixel-Averaged Grad-CAM)

A novel contribution of this framework is the extension of Gradient-weighted Class Activation Mapping (Grad-CAM) from single-model to ensemble-level explainability. When the clinician selects any ensemble inference mode, the system generates individual Grad-CAM heatmaps from each of the four base CNNs and computes a pixel-wise arithmetic mean to produce a single collective ensemble heatmap.

**Mathematical Formulation:**
Let H_m(i, j) denote the Grad-CAM activation value at pixel position (i, j) for model m, as originally formulated by Selvaraju et al. (2017). The ensemble heatmap is derived by computing the pixel-wise mean:

    H_ensemble(i, j) = (1/M) × Σ_m H_m(i, j)                       (Eq. 3.5)

Where M = 4 is the number of base learners. Each individual heatmap is resized to a common 224 × 224 resolution before averaging to ensure spatial alignment.

#### 3.3.1.6 Lazy Loading Memory Architecture

A critical non-functional innovation is the **Lazy Loading** memory management system. In a naive implementation, all four CNN models (totalling approximately 600 MB of weights) would be loaded into RAM at application startup. On cloud platforms with constrained memory (e.g., HuggingFace Spaces free tier with 2 GB RAM), this would cause immediate out-of-memory crashes or boot timeouts.

The Lazy Loading module solves this by deferring model instantiation. Each model is loaded into memory only when the clinician first selects it for inference. Subsequent requests for the same model are served from a cached reference, avoiding redundant disk I/O. This design pattern, implemented via the `_get_or_load_model()` method in the `InferenceEngine` class, ensures that the application boots in under 3 seconds regardless of how many model files are present on disk.

### 3.3.2 Database Design

The X-Skin framework deliberately employs a **stateless architecture** and does not utilise a traditional relational database management system (RDBMS). This design decision is driven by two factors:

1. **Patient Privacy**: By processing all images in volatile RAM and discarding them immediately after inference, the system eliminates the risk of inadvertent patient data retention. No personally identifiable health information (PHI) is ever written to disk.

2. **Deployment Simplicity**: The absence of a database dependency allows the application to be deployed as a single-container Docker image on platforms such as HuggingFace Spaces and Streamlit Community Cloud without requiring database provisioning.

The pre-trained model weights are stored as static Hierarchical Data Format files (`.h5` / `.keras`) and loaded directly into TensorFlow's in-memory graph at runtime. The Random Forest meta-learner is serialised using Python's `joblib` library and persisted as a `meta_rf.pkl` file. Ensemble weighting coefficients are stored as a lightweight JSON file (`ensemble_weights.json`).

### 3.3.3 User Interface Design

The user interface is implemented using the Streamlit framework, providing a responsive, browser-based dashboard accessible from any device with an internet connection. The UI follows a **two-page architecture**:

**Page 1 — Home (Overview):** A landing page that contextualises the clinical problem (diagnostic bottlenecks in West Africa), explains the deep learning methodology, and provides educational descriptions of all seven diagnostic classes. This page is designed to onboard new users and build confidence in the tool before clinical use.

**Page 2 — Diagnostic Tool:** The primary clinical interface, comprising:
- A **sidebar** with model/ensemble selection controls and developer information.
- An **image upload area** supporting both file upload and live camera capture.
- A **tabbed results panel** with four tabs:
  - *Diagnosis Tab*: Primary prediction, confidence bar, and clinical advisory notes.
  - *Probabilities Tab*: Interactive Plotly bar chart of the full 7-class probability distribution.
  - *Explainability Tab*: Grad-CAM heatmaps. For ensembles, displays both the pixel-averaged collective heatmap and individual per-model attention maps in a 2×2 grid.
  - *Project Impact Tab*: Contextual information about the project's clinical significance and architectural pros/cons.

### 3.3.4 Security Considerations

The security architecture of the X-Skin framework is governed by the following principles:

1. **No Persistent Patient Data Storage**: As described in Section 3.3.2, the system operates in a strictly stateless manner. Uploaded images are processed in-memory and immediately garbage-collected after the inference pipeline completes. No image, prediction, or patient metadata is written to any persistent storage medium.

2. **No Authentication Required**: The current academic prototype does not implement user authentication, as it is designed for open demonstration purposes. In a production clinical deployment, integration with institutional single sign-on (SSO) and role-based access control (RBAC) would be necessary.

3. **Input Validation**: The Two-Layer OOD Defence architecture serves a dual purpose as both a clinical safety mechanism and an input sanitisation layer. By rejecting images that do not conform to expected statistical profiles (Layer 1) or that produce anomalous model outputs (Layer 2), the system mitigates the risk of adversarial or malformed inputs being processed by the deep learning models.

4. **Dependency Security**: All third-party Python packages are pinned to specific versions in the `requirements.txt` file to prevent supply-chain attacks through malicious package updates.

---

## 3.4 Conclusion

This chapter has presented a comprehensive system specification and design for the X-Skin diagnostic framework. The requirement analysis established seven functional requirements and five non-functional requirements, anchored by the clinical needs of dermatologists, general practitioners, and patients in resource-constrained settings. The architectural design introduced a multi-stage inference pipeline protected by a novel Two-Layer OOD Defence architecture, combining model-free heuristic checks (pixel variance, edge density, HSV skin-tone masking) with method-aware post-model confidence gates (Shannon Entropy, NV bias correction). The Random Forest Stacking Ensemble was presented as the highest-performing inference mode, leveraging a 28-dimensional meta-feature vector to learn non-linear inter-model decision boundaries. Finally, the Lazy Loading memory module and stateless deployment architecture ensure that the framework is both memory-efficient and privacy-compliant.

Chapter Four will present the implementation details, including the training protocols, hyperparameter configurations, and the empirical evaluation of the system's diagnostic performance across all seven lesion classes.

---

## References (Chapter Three)

1. Esteva, A., Kuprel, B., Novoa, R.A., Ko, J., Swetter, S.M., Blau, H.M. and Thrun, S. (2017). Dermatologist-level classification of skin cancer with deep neural networks. *Nature*, 542(7639), pp.115–118.
2. Holzinger, A., Biemann, C., Pattichis, C.S. and Kell, D.B. (2017). What do we need to build explainable AI systems for the medical domain? *arXiv preprint arXiv:1712.09923*.
3. Litjens, G., Kooi, T., Bejnordi, B.E., Setio, A.A.A., Ciompi, F., Ghafoorian, M., Van Der Laak, J.A., Van Ginneken, B. and Sánchez, C.I. (2017). A survey on deep learning in medical image analysis. *Medical Image Analysis*, 42, pp.60–88.
4. Selvaraju, R.R., Cogswell, M., Das, A., Vedantam, R., Parikh, D. and Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. In *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, pp.618–626.
5. Tschandl, P., Rosendahl, C. and Kittler, H. (2018). The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Scientific Data*, 5, 180161.
6. Wolpert, D.H. (1992). Stacked generalization. *Neural Networks*, 5(2), pp.241–259.
7. Hendrycks, D. and Gimpel, K. (2017). A baseline for detecting misclassified and out-of-distribution examples in neural networks. In *Proceedings of the International Conference on Learning Representations (ICLR)*.
8. Tan, M. and Le, Q.V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. In *Proceedings of the 36th International Conference on Machine Learning (ICML)*, pp.6105–6114.
9. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A. and Chen, L.C. (2018). MobileNetV2: Inverted residuals and linear bottlenecks. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, pp.4510–4520.
10. He, K., Zhang, X., Ren, S. and Sun, J. (2016). Deep residual learning for image recognition. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, pp.770–778.
11. Simonyan, K. and Zisserman, A. (2015). Very deep convolutional networks for large-scale image recognition. In *Proceedings of the International Conference on Learning Representations (ICLR)*.
12. Lin, T.Y., Goyal, P., Girshick, R., He, K. and Dollár, P. (2017). Focal loss for dense object detection. In *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, pp.2980–2988.
13. De Borda, J.C. (1781). Mémoire sur les élections au scrutin. *Histoire de l'Académie Royale des Sciences*, Paris.
14. Emerson, P. (2013). The original Borda count and partial voting. *Social Choice and Welfare*, 40(2), pp.353–358.
