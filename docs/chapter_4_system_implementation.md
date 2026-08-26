> ---
> ## HOW TO INSERT THIS INTO YOUR WORD DOCUMENT
>
> **Step 1 — Copy the Text:** Select all the text below this guide box (starting from "CHAPTER FOUR") and copy it.
>
> **Step 2 — Paste into Word:** Open your `final_year_project_v6.docx` file. Navigate to where Chapter Four begins. Delete the existing Chapter Four placeholder content. Paste the copied text.
>
> **Step 3 — Format in Word:** After pasting:
>   - Apply your university's **Heading 1** style to "CHAPTER FOUR" and "SYSTEM IMPLEMENTATION".
>   - Apply **Heading 2** to sections 4.1, 4.2, 4.3.
>   - Apply **Heading 3** to subsections 4.1.1, 4.1.2, etc.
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
>   6. In Word, place your cursor where the figure caption says "Figure 4.X" and use **Insert → Picture** to add the exported PNG.
>   7. Add the caption text below the image using your university's caption style.
>
> **Step 5 — Delete this guide box** from the final document before submission.
> ---

# CHAPTER FOUR
# SYSTEM IMPLEMENTATION

## 4.1 Development

The development of the X-Skin diagnostic framework was partitioned into two distinct computational environments due to the differing requirements of deep learning training versus clinical inference. The model training phase, which requires substantial parallel computing to optimise millions of neural network parameters, was executed entirely in cloud-based academic environments (specifically Kaggle) utilising NVIDIA Tesla P100 and T4 Graphics Processing Units (GPUs) with 16 GB of dedicated VRAM. Conversely, the clinical deployment phase was developed locally on consumer-grade hardware and packaged into a lightweight, stateless web application designed to run on the HuggingFace Spaces cloud platform without requiring dedicated GPU acceleration.

This bifurcation ensures that the system remains accessible to under-resourced medical facilities in West Africa, fulfilling the primary research objective of democratising dermatological triage.

### 4.1.1 Programming Languages and Tools Used

The end-to-end framework was engineered using Python 3.10 due to its dominant ecosystem in scientific computing and machine learning. The primary libraries and tools employed during development include:

*   **TensorFlow 2.15 & Keras:** Formed the core deep learning backend. Utilised for defining model architectures, loading pre-trained ImageNet weights, compiling custom focal loss functions, and computing gradient backpropagation during fine-tuning.
*   **OpenCV (cv2) Headless (v4.9):** Employed for the Layer 1 out-of-distribution (OOD) heuristic checks. Specifically used for HSV colour space conversion to calculate human skin-tone pixel ratios.
*   **Scikit-Learn (v1.4):** Utilised for classical machine learning operations, including generating the Level-1 Random Forest meta-learner for the stacking ensemble, calculating class weights to combat dataset imbalance, and computing detailed classification metrics (Precision, Recall, F1-Score).
*   **Pandas & NumPy:** Provided fundamental data manipulation capabilities for processing the HAM10000 metadata CSV, stratifying data splits, and executing vectorized probability mathematics for the ensemble aggregations.
*   **Streamlit (v1.33):** The primary web framework used to construct the interactive, two-page clinical dashboard. Streamlit was selected over Flask/Django due to its rapid prototyping capabilities for data applications.
*   **Plotly:** Used for rendering the interactive, seven-class probability distribution charts in the user interface.

### 4.1.2 Implementation Details

The implementation of the system bridges several complex domains: data preprocessing, multi-phase transfer learning, and the engineering of the OOD safety gates.

**Data Pipeline and Preprocessing**
The HAM10000 dataset was strictly partitioned using an 80/10/10 split (Train/Validation/Test) via a stratified sampling approach (`random_state=42`) to ensure that extremely rare classes (such as Dermatofibroma) were proportionally represented in the evaluation sets. This resulted in approximately 8,013 training samples and 1,001 test samples. 

To combat the severe class imbalance, two strategies were implemented simultaneously:
1.  **Algorithmic Augmentation:** The training pipeline applied heavy spatial augmentation, including rotation ranges up to 40 degrees, width/height shifts of 20%, shearing of 20%, and horizontal/vertical flipping. This artificially expanded the variance of the minority classes without requiring additional raw data.
2.  **Loss Function Engineering:** Instead of standard categorical cross-entropy, the system was trained using `CategoricalFocalCrossentropy` (with α=0.25 and γ=2.0). Focal loss dynamically scales the loss based on prediction confidence, heavily penalising the network when it misclassifies hard, rare examples, while reducing the penalty for well-classified majority class examples (like Melanocytic Nevi).

**Two-Phase Transfer Learning Protocol**
The four base CNNs (VGG16, ResNet50, MobileNetV2, and EfficientNetB0) were trained using a two-phase protocol:
*   **Phase 1 (Feature Extraction):** The pre-trained convolutional base was entirely frozen. Only the newly attached classification head—consisting of Global Average Pooling, multiple Dense layers (128 units), Batch Normalisation, and heavy Dropout (up to 0.4)—was trained. This phase utilised an Adam optimizer with a relatively high learning rate of 1e-3.
*   **Phase 2 (Fine-Tuning):** The top convolutional blocks of the base models were unfrozen (e.g., from layer 100 onwards for MobileNetV2). The learning rate was drastically reduced to 1e-5 (or 5e-5) to carefully adjust the deep feature representations to dermatoscopic textures without triggering catastrophic forgetting. Both phases utilised `EarlyStopping` callbacks (patience of 7 epochs) to prevent overfitting.

**Out-of-Distribution (OOD) Gate Implementation**
The OOD defence mechanism was coded into `webapp/app.py` as two distinct layers. 

*   **Layer 1 (Pre-Model Check):** Implemented using NumPy to calculate the standard deviation of pixel intensities (rejecting images with a std < 15) and a gradient difference calculation to ensure an edge density of at least 1%. Finally, OpenCV converts the image to HSV to verify that at least 15% of the pixels fall within a broad human skin-tone range.
*   **Layer 2 (Post-Model Check):** Implemented within the `is_valid_prediction()` function. For single-model inference, the system mathematically rejects the diagnosis if the maximum predicted probability is less than 0.40 (40%), or if the Shannon Entropy across all 7 classes exceeds 1.65. Because ensembles naturally smooth probabilities, the ensemble mode utilises tighter thresholds: rejecting if max confidence is below 0.25 or entropy exceeds 1.75. Furthermore, an explicit "NV Bias" gate rejects Melanocytic Nevi predictions that fall below 0.50 confidence, forcing a clinical review for ambiguous moles.

### 4.1.3 Testing and Quality Assurance

Quality assurance was integrated throughout the development cycle. The Streamlit web application was rigorously tested locally before cloud deployment. A critical QA intervention occurred when early deployments to HuggingFace Spaces (which imposes a 2 GB RAM limit on free tiers) resulted in server timeouts during the boot sequence.

This failure prompted the development of the **Lazy Loading Memory Architecture** in `webapp/inference.py`. Rather than loading all 500 MB of model weights sequentially during the script's initialization, models are now cached into memory exclusively when invoked by the user via the `_get_or_load_model()` dictionary mechanism. This architectural shift reduced boot times from over 30 seconds to under 3 seconds and completely eliminated out-of-memory crashes.

Furthermore, Layer 1 sanity checks were tested against a suite of "adversarial" inputs, including landscapes, solid colour blocks, and monochrome gradients, successfully triggering the red `st.error` rejection banners in 100% of the simulated edge cases without wasting inference compute time.

## 4.2 Evaluation

The empirical evaluation of the X-Skin framework was conducted exclusively on the pristine 1,001-image test set, which was hermetically sealed from both the training and validation phases to ensure an unbiased assessment of the system's generalization capabilities.

### 4.2.1 Evaluation Metrics

Due to the extreme class imbalance of dermatological datasets, raw global accuracy is a highly deceptive metric. A model that blindly predicts "Melanocytic Nevus" for every image would artificially achieve ~67% accuracy simply due to class prevalence. Therefore, the system was evaluated using the following rigorous metrics:

1.  **Precision:** The ratio of true positive predictions to total positive predictions. Crucial for understanding false alarm rates (e.g., misdiagnosing a benign mole as Melanoma).
2.  **Recall (Sensitivity):** The ratio of true positives to actual ground-truth positives. This is the paramount metric for cancer screening, as failing to detect a true Melanoma (a false negative) carries fatal consequences.
3.  **Macro F1-Score:** The unweighted arithmetic mean of the F1-scores across all 7 classes. This metric treats the rarest class (DF) exactly equally to the most common class (NV), making it the harshest and most accurate measure of true multi-class competence.
4.  **Weighted F1-Score:** The F1-scores weighted by the support (number of true instances) of each class.

### 4.2.2 User Testing

Simulated user testing was conducted to evaluate the efficacy of the Explainable AI (XAI) features. When the framework is running in an ensemble mode, the system successfully generates four independent Gradient-weighted Class Activation Maps (Grad-CAMs) and computes a unified, pixel-averaged heatmap overlay.

User testing confirmed that the side-by-side display of the original lesion, the collective ensemble heatmap, and the interactive probability distribution chart provided clinicians with the necessary contextual data to either trust the AI's diagnosis or dismiss it if the AI was focusing on irrelevant background artefacts (e.g., rulers or hair).

### 4.2.3 Performance Evaluation

The empirical results decisively validate the hypothesis that mathematical ensembling outperforms single-architecture reliance. The test set consisted of 1,001 images distributed across the 7 classes. 

Table 4.1 details the global performance metrics of the base models versus the ensemble architectures.

*Table 4.1: Global Test Set Performance Comparison*

| Method | Global Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|
| **Base: VGG16** | 84.93% | 0.7452 | 0.8555 |
| **Base: ResNet50** | 86.43% | 0.7568 | 0.8645 |
| **Base: EfficientNetB0** | 77.94% | 0.6459 | 0.7891 |
| **Base: MobileNetV2** | 76.25% | 0.5999 | 0.7675 |
| **Uniform Ensemble** | 88.82% | 0.8164 | 0.8883 |
| **Decoupled (Weighted) Ensemble** | 88.72% | 0.8090 | 0.8874 |
| **Rank-Based (Borda) Ensemble** | 86.03% | 0.7839 | — |
| **Stacking Ensemble (Random Forest)** | **89.52%** | **0.8234** | **0.8940** |

As demonstrated, the **Random Forest Stacking Ensemble** achieved the absolute highest performance across all metrics, reaching 89.52% global accuracy and a dominant 0.8234 Macro F1 score. The meta-learner effectively learned to mitigate the weaknesses of individual models (such as MobileNetV2's struggles with the rare DF class) by weighing the inputs dynamically based on inter-model consensus patterns.

Table 4.2 breaks down the performance (F1-score) of the top models across the individual pathological classes.

*Table 4.2: Per-Class F1-Score Comparison*

| Method | AKIEC | BCC | BKL | DF | MEL | NV | VASC |
|---|---|---|---|---|---|---|---|
| **ResNet50 (Best Single Model)** | 0.4651 | 0.7959 | 0.7589 | 0.8000 | 0.6557 | 0.9417 | 0.8800 |
| **Decoupled (Weighted) Ensemble** | **0.6383** | **0.8350** | **0.7983** | **0.8182** | **0.6946** | **0.9505** | **0.9286** |

The per-class breakdown reveals the true power of the Decoupled Ensemble approach. For highly dangerous and notoriously difficult-to-diagnose cancers like Actinic Keratoses (AKIEC) and Melanoma (MEL), the ensemble approach drastically outperformed the best single model. The F1-score for AKIEC jumped from 0.46 to 0.63, and Melanoma detection improved from 0.65 to 0.69, proving the clinical superiority of multi-model aggregation.

## 4.3 Conclusion

This chapter detailed the comprehensive implementation and rigorous evaluation of the X-Skin framework. By employing sophisticated data augmentation and focal loss techniques, the multi-phase transfer learning protocol successfully trained four base CNN architectures to baseline competence. More importantly, the system engineering—specifically the Lazy Loading architecture and the Two-Layer OOD Safety Gates—transformed these raw neural networks into a resilient, clinical-grade web application. 

The empirical evaluation on the 1,001-image test set conclusively proved the efficacy of the ensemble methodology. The Random Forest Stacking Ensemble achieved a peak accuracy of 89.52% and a Macro F1 score of 0.8234, significantly outperforming any individual baseline model. Furthermore, the class-specific metrics demonstrated that ensembling dramatically improved the system's ability to detect deadly minority classes like Melanoma and Actinic Keratosis. Chapter Five will synthesise these findings, compare them against existing literature, and present recommendations for future research.
