# 3.6.2 Computational Cost and Architecture Complexity (Revised)

Copy this directly into your Word document, replacing the existing Section 3.6.2. This version describes the specific techniques each architecture uses to reduce computational cost, rather than defining what the architectures are.

---

## 3.6.2 Computational Cost and Architecture Complexity

A critical consideration for the clinical deployment of this system is the computational overhead. The framework leverages a heterogeneous ensemble of models with vastly different parameter counts and memory footprints. To make this ensemble feasible on resource-constrained clinical hardware, each architecture employs specific computational reduction techniques, and a system-level memory optimization was engineered on top.

### 3.6.2.1 Transfer Learning and Feature Freezing (All Architectures)

Rather than training all four networks from scratch on the relatively small HAM10000 dataset (10,015 images), all architectures were initialised with pre-trained ImageNet weights and fine-tuned via Transfer Learning (Pan and Yang, 2010). The early convolutional layers — which learn universal, domain-agnostic features such as edges, corners, and textures — were frozen (their weights were locked and excluded from gradient computation during backpropagation). Only the deeper, task-specific layers were unfrozen and retrained on dermatoscopic data. This dramatically reduces the number of trainable parameters and the total number of floating-point operations (FLOPs) required per training epoch, while simultaneously preventing overfitting on small medical datasets.

### 3.6.2.2 VGG16: Global Average Pooling Substitution

VGG16 is inherently the most computationally expensive architecture in the ensemble, possessing 138.4 million parameters (approximately 528 MB). The overwhelming majority of these parameters reside not in the convolutional layers, but in the three fully-connected (FC) dense layers at the network's head, which alone account for approximately 124 million parameters. To mitigate this, the original FC head was removed and replaced with a Global Average Pooling (GAP) layer (Lin, Chen and Yan, 2014). GAP computes the spatial average of each feature map in the final convolutional block, collapsing a $7 \times 7 \times 512$ tensor into a single $1 \times 512$ vector. This eliminates over 120 million parameters from the network, drastically reducing both the memory footprint and the risk of overfitting, while preserving the rich spatial features extracted by the convolutional backbone.

### 3.6.2.3 ResNet50: Bottleneck Blocks with Dimensionality Reduction

ResNet50 achieves its depth of 50 layers while maintaining computational tractability through the use of Bottleneck Residual Blocks (He et al., 2016). Each bottleneck block employs a three-layer sandwich structure: a $1 \times 1$ convolution first reduces the number of input channels (e.g., from 256 to 64), then a computationally expensive $3 \times 3$ convolution operates on this reduced dimensionality, and finally a second $1 \times 1$ convolution restores the original channel depth. This factorisation reduces the total FLOPs of each block by approximately 4× compared to naively applying a $3 \times 3$ convolution directly on the full-width tensor. The residual skip-connections additionally enable unimpeded gradient flow during backpropagation, eliminating the vanishing gradient problem and allowing the network to converge faster with fewer training epochs. The result is a 25.6 million parameter network (approximately 98 MB) that achieves significantly greater representational depth than VGG16 at a fraction of the computational cost.

### 3.6.2.4 MobileNetV2: Depthwise Separable Convolutions and Inverted Residuals

MobileNetV2 was specifically engineered for edge devices and mobile deployment constraints (Sandler et al., 2018). Its primary computational reduction technique is the **Depthwise Separable Convolution**, which factorises a standard convolution into two sequential operations:

1. **Depthwise Convolution:** A single $k \times k$ filter is applied independently to each input channel, capturing spatial information without mixing channels.
2. **Pointwise Convolution:** A $1 \times 1$ convolution then mixes the outputs across channels to produce the final feature maps.

For a standard convolution with kernel size $k$, input channels $C_{in}$, and output channels $C_{out}$, the computational cost is $\mathcal{O}(k^2 \cdot C_{in} \cdot C_{out} \cdot H \cdot W)$. The depthwise separable factorisation reduces this to $\mathcal{O}(k^2 \cdot C_{in} \cdot H \cdot W + C_{in} \cdot C_{out} \cdot H \cdot W)$, yielding a theoretical reduction factor of approximately $\frac{1}{C_{out}} + \frac{1}{k^2}$. For a $3 \times 3$ kernel, this translates to an **8–9× reduction** in FLOPs compared to a standard convolution (Howard et al., 2017).

Additionally, MobileNetV2 utilises **Inverted Residual Blocks** with linear bottlenecks. Unlike ResNet's bottleneck which compresses then expands, MobileNetV2 expands the channel dimensionality first (via a $1 \times 1$ expansion layer), applies the depthwise convolution in this high-dimensional space, and then compresses back down with a linear $1 \times 1$ projection. The skip connection bridges the narrow bottleneck layers, keeping the memory footprint of the residual connections minimal. The result is the lightest model in the ensemble at only 3.4 million parameters (approximately 14 MB).

### 3.6.2.5 EfficientNetB0: Compound Scaling and Squeeze-and-Excitation

EfficientNetB0 achieves its parameter efficiency through two key techniques (Tan and Le, 2019):

1. **Compound Scaling:** Rather than arbitrarily increasing network depth, width, or input resolution independently, EfficientNet uses a compound scaling coefficient $\phi$ to uniformly scale all three dimensions according to fixed ratios $\alpha$, $\beta$, and $\gamma$, subject to the constraint $\alpha \cdot \beta^2 \cdot \gamma^2 \approx 2$. This ensures that computational resources are allocated optimally across all dimensions simultaneously, avoiding the diminishing returns of scaling only one axis.

2. **Squeeze-and-Excitation (SE) Blocks:** Each Mobile Inverted Bottleneck (MBConv) block in EfficientNetB0 incorporates an SE module (Hu, Shen and Sun, 2018) that performs channel-wise attention. The SE block first squeezes the spatial dimensions via global average pooling to produce a channel descriptor, then learns channel-specific re-weighting factors through two small fully-connected layers. This allows the network to selectively amplify informative feature channels (e.g., those encoding lesion border irregularity) while suppressing uninformative ones (e.g., those encoding background skin texture), achieving higher accuracy without adding significant computational overhead.

The result is a highly optimised architecture with only 5.3 million parameters (approximately 20 MB) that achieves accuracy competitive with much larger models.

### 3.6.2.6 System-Level Optimisation: Lazy Loading Memory Architecture

Beyond the individual architecture-level optimisations described above, a critical system-level optimisation was engineered for the deployed web application. Because running all four models simultaneously would require loading approximately 660 MB of neural network weights into RAM — exceeding the memory limits of free cloud hosting platforms such as Streamlit Community Cloud and HuggingFace Spaces — a **Lazy Loading Memory Architecture** was implemented. Models are not instantiated at server boot time. Instead, a dictionary-based caching mechanism (`_get_or_load_model()`) loads each model into RAM strictly on-demand when a user requests inference. Once loaded, the model remains cached for subsequent requests. This reduces the baseline computational cost of the web application to under 150 MB during idle states, eliminating deployment timeouts and enabling complex medical AI to operate within severely resource-constrained environments.

---

## References for this Section

1. **Pan, S.J. and Yang, Q.** (2010). 'A Survey on Transfer Learning', *IEEE Transactions on Knowledge and Data Engineering*, 22(10), pp. 1345–1359.
   **DOI:** [https://doi.org/10.1109/TKDE.2009.191](https://doi.org/10.1109/TKDE.2009.191)

2. **Lin, M., Chen, Q. and Yan, S.** (2014). 'Network In Network', *International Conference on Learning Representations (ICLR)*.
   **Link:** [https://arxiv.org/abs/1312.4400](https://arxiv.org/abs/1312.4400)

3. **He, K., Zhang, X., Ren, S. and Sun, J.** (2016). 'Deep Residual Learning for Image Recognition', *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, pp. 770–778.
   **DOI:** [https://doi.org/10.1109/CVPR.2016.90](https://doi.org/10.1109/CVPR.2016.90)

4. **Howard, A.G., Zhu, M., Chen, B., Kalenichenko, D., Wang, W., Weyand, T., Andreetto, M. and Adam, H.** (2017). 'MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications', *arXiv preprint arXiv:1704.04861*.
   **Link:** [https://arxiv.org/abs/1704.04861](https://arxiv.org/abs/1704.04861)

5. **Sandler, M., Howard, A., Zhu, M., Zhmoginov, A. and Chen, L.** (2018). 'MobileNetV2: Inverted Residuals and Linear Bottlenecks', *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, pp. 4510–4520.
   **DOI:** [https://doi.org/10.1109/CVPR.2018.00474](https://doi.org/10.1109/CVPR.2018.00474)

6. **Tan, M. and Le, Q.V.** (2019). 'EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks', *Proceedings of the 36th International Conference on Machine Learning (ICML)*, pp. 6105–6114.
   **Link:** [https://arxiv.org/abs/1905.11946](https://arxiv.org/abs/1905.11946)

7. **Hu, J., Shen, L. and Sun, G.** (2018). 'Squeeze-and-Excitation Networks', *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, pp. 7132–7141.
   **DOI:** [https://doi.org/10.1109/CVPR.2018.00745](https://doi.org/10.1109/CVPR.2018.00745)
