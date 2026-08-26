# 4.3 Detailed Comprehensive Discussion

The results presented in Section 4.2 highlight several critical breakthroughs in the application of deep learning to dermatological triage. This section breaks down the statistical performance across our architectures and benchmarks our framework against recent state-of-the-art studies.

### 4.3.1 Statistical Discussion and Architectural Comparison

A key finding from this research is that simply utilizing deeper networks does not equate to safer medical predictions. When evaluating the baseline models independently, **ResNet50** emerged as the strongest standalone architecture, achieving a global accuracy of 86.4% and a Macro F1-score of 0.7568. Its residual skip-connections successfully allowed it to learn deep hierarchical features without succumbing to vanishing gradients. Conversely, **VGG16**, despite possessing the largest memory footprint (138M parameters), struggled with overfitting and produced the lowest generalisation metrics among the CNNs. 

Interestingly, the highly constrained **MobileNetV2** (3.4M parameters) and **EfficientNetB0** (5.3M parameters) performed remarkably close to ResNet50. MobileNetV2's depthwise separable convolutions proved highly effective at extracting skin lesion textures with minimal computational overhead, while EfficientNetB0's compound scaling provided a highly balanced feature extraction mechanism.

However, the statistical breakthrough occurred when these individual learners were algorithmically combined via the **Stacking Ensemble**. While the best single model (ResNet50) capped at a Macro F1 score of 0.7568, the Stacking Ensemble surged to **0.8234** (and an accuracy of **89.52%**). The Random Forest meta-learner effectively learned to mitigate the specific blind spots of individual CNNs. For instance, if MobileNetV2 historically struggled to differentiate between a Nevus and a Melanoma, the meta-learner learned to suppress MobileNetV2's probability vector and instead heavily weight ResNet50 or EfficientNetB0 for that specific class. 

#### Impact of Categorical Focal Loss on Deadly Minorities
The true clinical value of the system is reflected in its performance on deadly minority classes, specifically Actinic Keratosis (AKIEC) and Melanoma (MEL). As illustrated in Table 4.2, the utilisation of Categorical Focal Loss successfully prevented the network from ignoring the sparse AKIEC (327 samples) and MEL (1,113 samples) data points. 

**Table 4.2: Per-Class F1-Score Comparison**
| Method | AKIEC | BCC | BKL | DF | MEL | NV | VASC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| ResNet50 (Best Base) | 0.4651 | 0.7959 | 0.7589 | 0.8000 | 0.6557 | 0.9417 | 0.8800 |
| Stacking Ensemble | 0.6383 | 0.8350 | 0.7983 | 0.8182 | 0.6946 | 0.9505 | 0.9286 |

By amplifying the loss gradients for these hard-to-classify examples, the Stacking Ensemble drastically outperformed the best single model. The F1-score for Actinic Keratosis jumped by over **17%**, and Melanoma detection improved by nearly **4%**. In a clinical setting, this mathematical intervention directly translates to fewer missed cancer diagnoses.

### 4.3.2 Comparison with Existing Literature

To properly contextualise the performance of the X-Skin framework, our results were benchmarked against several recent state-of-the-art studies that also utilised the HAM10000 dataset for skin lesion classification. A summary of this comparison is presented in Table 4.3.

**Table 4.3: Comparison of Proposed Framework with Existing Studies on the HAM10000 Dataset**

| Authors / Year | Architecture Used | Type of Proposed Study | Reported Accuracy |
| :--- | :--- | :--- | :--- |
| Chaturvedi et al. (2020) | ResNeXt, SeResNeXt | Multi-model Homogeneous Ensemble | 83.20% |
| Srinivasu et al. (2021) | MobileNetV2 + LSTM | Hybrid Deep Learning (Spatial-Temporal) | 85.30% |
| Gessert et al. (2020) | EfficientNet-B0 to B5 | Resolution-based Homogeneous Ensemble | 85.80% |
| **Proposed Study (X-Skin)** | **VGG16, ResNet50, MobileNetV2, EfficientNetB0 + Random Forest** | **Heterogeneous Stacking Ensemble with Focal Loss** | **89.52%** |

As demonstrated in Table 4.3, earlier approaches by Chaturvedi et al. (2020) and Gessert et al. (2020) relied on *homogeneous* ensembles—combining multiple versions of similar architectures (e.g., various EfficientNets or ResNeXts). While effective, homogeneous ensembles often suffer from correlated errors; if one network struggles with a specific visual artifact, the others likely will too. 

By contrast, Srinivasu et al. (2021) attempted a hybrid approach by attaching Long Short-Term Memory (LSTM) layers to MobileNetV2 to capture spatial dependencies, achieving a respectable 85.30%. 

The **X-Skin proposed study** surpasses these benchmarks by utilising a *heterogeneous* ensemble. By combining fundamentally different convolutional paradigms (dense layers in VGG16, residual connections in ResNet50, depthwise separable convolutions in MobileNetV2, and compound scaling in EfficientNetB0), our model ensures a diverse feature extraction process. Furthermore, while previous studies primarily focused on raw accuracy, our framework explicitly tackles the clinical danger of class imbalance via SMOTE and Categorical Focal Loss, resulting in an highly competitive global accuracy of 89.52% and robust minority class detection.
