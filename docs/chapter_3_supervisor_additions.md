> ---
> ## HOW TO INSERT THIS INTO YOUR WORD DOCUMENT
>
> Your supervisor has asked for very specific, highly rigorous academic details (math, hyperparameters, computational cost). 
> I have rewritten these sections below to include **academic citations** and **equation labels** for every single formula, as per your supervisor's strict instructions!
> ---

## 3.6 Model Training and Evaluation Methodology

To ensure the deep learning architecture is both mathematically sound and clinically reliable, a rigorous training, validation, and testing methodology was established. This section details the data partitioning strategy, hyperparameter tuning, computational complexity, and the core mathematical concepts driving the convolutional networks.

### 3.6.1 Dataset Partitioning and Bias Avoidance
To prevent data leakage and provide an unbiased evaluation of the final models, the preprocessed HAM10000 dataset (10,015 images) was partitioned into three mutually exclusive subsets:
1. **Training Set (80%):** Utilised exclusively for updating the network weights via gradient descent.
2. **Validation Set (10%):** Utilised at the end of each training epoch to monitor generalisation, tune hyperparameters, and trigger Early Stopping callbacks.
3. **Testing Set (10%):** A completely blind holdout set used only once after all training concluded to generate the final performance metrics.

Crucially, due to the severe class imbalance inherent in the dataset (where Melanocytic Nevi accounts for ~67% of the data), a **Stratified Sampling** technique was strictly enforced across all partitions. This mathematical constraint ensures that the original distribution ratio of minority classes (such as Dermatofibroma) is perfectly preserved in the training, validation, and testing sets, thereby mitigating sampling bias and preventing the model from collapsing into a majority-class predictor.

### 3.6.2 Integral Mathematical Concepts of the Baseline Models
The baseline architectures (VGG16, ResNet50, MobileNetV2, EfficientNetB0) are all variations of Convolutional Neural Networks (CNNs). Regardless of their specific depth or skip-connections, they operate on three integral mathematical operations defined in standard deep learning literature (Goodfellow, Bengio and Courville, 2016):

**1. The Convolution Operation:**
The core feature extraction mechanism is the discrete 2D convolution. A learnable kernel matrix $W$ slides over the input image matrix $X$. The feature map output $Z$ at spatial position $(i, j)$ is computed as:
    $Z_{i,j} = \sum_{m} \sum_{n} X_{i+m, j+n} \cdot W_{m,n} + b$                  Eqn. (6)

**2. Non-Linear Activation (ReLU):**
To allow the network to learn complex, non-linear dermatological features, the Rectified Linear Unit (ReLU) activation function (Nair and Hinton, 2010) is applied element-wise to the convolutional outputs. It mathematically zeroes out negative values while passing positive values linearly:
    $f(x) = \max(0, x)$                                                          Eqn. (7)

**3. Softmax Classification Layer:**
At the terminal end of the network, the raw logits $z$ must be converted into a normalized probability distribution across the $K = 7$ diagnostic classes. This is achieved via the Softmax function (Bridle, 1990):
    $P(y=j | x) = \frac{e^{z_j}}{\sum_{k=1}^{K} e^{z_k}}$                        Eqn. (8)

### 3.6.3 Hyperparameters and Fine-Tuning Strategy
The baseline architectures were instantiated with weights pre-trained on the ImageNet dataset (Transfer Learning) to leverage pre-existing feature detectors (e.g., edge and texture recognition). To fine-tune these models to the specific domain of dermatoscopy, the following hyperparameter configurations were utilised:

*   **Optimizer:** Adaptive Moment Estimation (Adam) was selected for its efficient handling of sparse gradients, initialized with a learning rate of $\eta = 1 \times 10^{-4}$.
*   **Batch Size and Epochs:** Training was conducted in mini-batches of 32 images over a maximum of 30 epochs.
*   **Loss Function (Categorical Focal Loss):** Standard cross-entropy loss struggles with severe class imbalance. Therefore, to force the models to focus on hard-to-predict minority classes (like Melanoma) and actively avoid bias toward the dominant NV class, Categorical Focal Loss was employed as originally proposed by Lin et al. (2017). It adds a modulating factor $(1 - p_t)^\gamma$ to standard cross-entropy:
    $FL(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t)$                             Eqn. (9)
*(Where focusing parameter $\gamma = 2.0$ and weighting factor $\alpha = 0.25$).*

To further enhance generalisation, advanced regularization techniques including **MixUp** (convex combination of images) and **CutMix** (spatial patch swapping) were utilised dynamically during the training loop.

### 3.6.4 Computational Cost and Architecture Complexity
A critical consideration for the clinical deployment of this system is the computational overhead. The framework leverages a heterogeneous ensemble of models with vastly different parameter counts and memory footprints. 

*   **VGG16:** A highly dense, sequential architecture. It possesses **138.4 million** trainable parameters, making it computationally heavy with a large memory footprint (approx. 528 MB).
*   **ResNet50:** Utilises residual skip-connections to allow for deeper networks without vanishing gradients. It possesses **25.6 million** parameters, offering an optimal balance of depth and efficiency (approx. 98 MB).
*   **EfficientNetB0:** Utilises a compound scaling method to scale network width, depth, and resolution uniformly. It is highly optimized with only **5.3 million** parameters (approx. 20 MB).
*   **MobileNetV2:** Designed specifically for edge devices and mobile constraints using depthwise separable convolutions. It is the lightest model in the ensemble, possessing only **3.4 million** parameters (approx. 14 MB).

Because running all four models simultaneously poses a severe memory burden on standard clinical hardware, a **Lazy Loading Memory Architecture** was engineered. Models are instantiated into RAM strictly on-demand, reducing the baseline computational cost of the web application to under 150 MB during idle states.

### 3.6.5 Evaluation Metrics
The performance of both the baseline CNNs and the final mathematical ensembles were quantitatively evaluated using the blind 10% Testing Set. The following mathematical metrics were extracted from the resulting confusion matrices, as defined in standard classification taxonomy (Sokolova and Lapalme, 2009), where $TP$ is True Positives, $TN$ is True Negatives, $FP$ is False Positives, and $FN$ is False Negatives:

**1. Accuracy:** The global ratio of correctly predicted observations to the total observations.
    $Accuracy = \frac{TP + TN}{TP + TN + FP + FN}$                               Eqn. (10)

**2. Precision:** The ratio of correctly predicted positive observations to the total predicted positive observations. High precision relates to a low false positive rate.
    $Precision = \frac{TP}{TP + FP}$                                             Eqn. (11)

**3. Recall (Sensitivity):** The ratio of correctly predicted positive observations to all observations in the actual class. In a clinical setting, maximizing recall for malignant classes (like Melanoma) is paramount to prevent fatal false negatives.
    $Recall = \frac{TP}{TP + FN}$                                                Eqn. (12)

**4. F1-Score:** The harmonic mean of Precision and Recall, which is crucial for evaluating models on highly imbalanced datasets like HAM10000, as it penalizes extreme disparities between the two metrics.
    $F1 = 2 \times \frac{Precision \times Recall}{Precision + Recall}$           Eqn. (13)

Additionally, the **Area Under the Receiver Operating Characteristic Curve (AUC-ROC)** was calculated to measure the system's ability to distinguish between the 7 classes across various decision thresholds.
