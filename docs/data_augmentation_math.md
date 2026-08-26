# 3.5.5 Data Augmentation and Regularization — Mathematical Formulations

Below is the revised section with full mathematical expressions for every augmentation technique. Copy this directly into your Word document, replacing the existing Section 3.5.5.

---

## 3.5.5 Data Augmentation and Regularization

To actively combat the severe class imbalance and prevent the highly parameterized deep networks from overfitting to the dominant NV class, an aggressive, multi-layered data augmentation strategy was integrated directly into the batch-generation pipeline. Each technique is grounded in a formal mathematical transformation.

### 3.5.5.1 Spatial (Geometric) Augmentation

All spatial augmentations are instances of a **2D Affine Transformation** applied to every pixel coordinate $(x, y)$ in the input image to produce a new coordinate $(x', y')$. The general affine transformation is expressed in homogeneous coordinates as (Szeliski, 2022):

$$\begin{bmatrix} x' \\ y' \\ 1 \end{bmatrix} = \mathbf{A} \begin{bmatrix} x \\ y \\ 1 \end{bmatrix}$$     Eqn. (18)

where $\mathbf{A}$ is a $3 \times 3$ transformation matrix. The specific geometric augmentations applied in this study are decomposed as follows:

**1. Rotation (up to 30°):** A rotation by angle $\theta$ about the image centre is defined as:

$$\mathbf{A}_{rot} = \begin{bmatrix} \cos\theta & -\sin\theta & 0 \\ \sin\theta & \cos\theta & 0 \\ 0 & 0 & 1 \end{bmatrix}$$     Eqn. (19)

where $\theta$ is sampled uniformly from $[-30°, +30°]$.

**2. Translation (Width/Height Shift of 12%):** A horizontal shift by $t_x$ and vertical shift by $t_y$ pixels is defined as:

$$\mathbf{A}_{trans} = \begin{bmatrix} 1 & 0 & t_x \\ 0 & 1 & t_y \\ 0 & 0 & 1 \end{bmatrix}$$     Eqn. (20)

where $t_x \in [-0.12W, +0.12W]$ and $t_y \in [-0.12H, +0.12H]$, with $W$ and $H$ denoting the image width and height respectively.

**3. Shearing (10%):** A shear transformation by factor $s$ distorts the image along one axis:

$$\mathbf{A}_{shear} = \begin{bmatrix} 1 & s & 0 \\ 0 & 1 & 0 \\ 0 & 0 & 1 \end{bmatrix}$$     Eqn. (21)

where $s$ is sampled uniformly from $[-0.10, +0.10]$.

**4. Zoom (up to 20%):** A spatial zoom by factor $z$ scales the image about its centre:

$$\mathbf{A}_{zoom} = \begin{bmatrix} z & 0 & 0 \\ 0 & z & 0 \\ 0 & 0 & 1 \end{bmatrix}$$     Eqn. (22)

where $z$ is sampled uniformly from $[0.80, 1.20]$.

**5. Horizontal and Vertical Flipping:** A stochastic horizontal flip reflects the image about its vertical axis, while a vertical flip reflects about its horizontal axis:

$$\mathbf{A}_{hflip} = \begin{bmatrix} -1 & 0 & W \\ 0 & 1 & 0 \\ 0 & 0 & 1 \end{bmatrix}, \quad \mathbf{A}_{vflip} = \begin{bmatrix} 1 & 0 & 0 \\ 0 & -1 & H \\ 0 & 0 & 1 \end{bmatrix}$$     Eqn. (23)

Each flip is applied with a Bernoulli probability of $p = 0.5$. Pixels displaced beyond the image boundary by any of the above transformations are interpolated using the nearest-neighbour heuristic.

The **composite transformation** applied to each training image is the matrix product of all individual transformations:

$$\mathbf{A}_{composite} = \mathbf{A}_{rot} \cdot \mathbf{A}_{trans} \cdot \mathbf{A}_{shear} \cdot \mathbf{A}_{zoom}$$     Eqn. (24)

This process artificially expands the variance of the minority classes by synthesizing geometrically unique variations of existing lesions without requiring additional raw data.

### 3.5.5.2 Advanced Regularization: MixUp

MixUp (Zhang et al., 2018) computes a convex combination of two random training images $(x_i, x_j)$ and their corresponding one-hot labels $(y_i, y_j)$ based on a mixing coefficient $\lambda$ sampled from a Beta distribution:

$$\lambda \sim \text{Beta}(\alpha, \alpha)$$     Eqn. (25)

$$\tilde{x} = \lambda \cdot x_i + (1 - \lambda) \cdot x_j$$     Eqn. (26)

$$\tilde{y} = \lambda \cdot y_i + (1 - \lambda) \cdot y_j$$     Eqn. (27)

where $\alpha$ is the hyperparameter controlling the strength of mixing (typically $\alpha = 0.2$). When $\alpha \to 0$, $\lambda \to 1$ and no mixing occurs. When $\alpha = 1$, $\lambda$ is sampled uniformly from $[0, 1]$, producing maximum interpolation. This forces the network to predict linear combinations of labels when presented with linear combinations of input pixels, encouraging a smoother, more robust decision boundary between highly confusable classes such as MEL and NV.

### 3.5.5.3 Advanced Regularization: CutMix

CutMix (Yun et al., 2019) extracts a rectangular spatial patch from one training image $x_j$ and pastes it onto another image $x_i$, mixing the ground-truth labels proportionally to the area of the patch. The mixing ratio $\lambda$ is again sampled from a Beta distribution:

$$\lambda \sim \text{Beta}(\alpha, \alpha)$$     Eqn. (28)

A rectangular binary mask $\mathbf{M} \in \{0, 1\}^{W \times H}$ is generated, where the cut region has dimensions:

$$r_w = W\sqrt{1 - \lambda}, \quad r_h = H\sqrt{1 - \lambda}$$     Eqn. (29)

The centre of the rectangle $(c_x, c_y)$ is sampled uniformly within the image boundaries. The augmented image and label are then computed as:

$$\tilde{x} = \mathbf{M} \odot x_i + (1 - \mathbf{M}) \odot x_j$$     Eqn. (30)

$$\tilde{y} = \lambda \cdot y_i + (1 - \lambda) \cdot y_j$$     Eqn. (31)

where $\odot$ denotes element-wise (Hadamard) multiplication. This forces the convolutional filters to learn diagnostic features from the entirety of the lesion rather than over-focusing on a single discriminative pixel cluster, because part of the lesion is now occluded by a patch from a different class.

By combining these spatial augmentations with advanced blending algorithms, the model is forcibly discouraged from memorizing exact training samples and is instead pressured to learn generalizable pathological textures.

---

## References for this Section

1. **Szeliski, R.** (2022). *Computer Vision: Algorithms and Applications*. 2nd ed. Springer.
   **DOI:** [https://doi.org/10.1007/978-3-030-34372-9](https://doi.org/10.1007/978-3-030-34372-9)

2. **Zhang, H., Cisse, M., Dauphin, Y.N. and Lopez-Paz, D.** (2018). 'mixup: Beyond Empirical Risk Minimization', *International Conference on Learning Representations (ICLR)*.
   **DOI / Link:** [https://arxiv.org/abs/1710.09412](https://arxiv.org/abs/1710.09412)

3. **Yun, S., Han, D., Oh, S.J., Chun, S., Choe, J. and Yoo, Y.** (2019). 'CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features', *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, pp. 6023–6032.
   **DOI:** [https://doi.org/10.1109/ICCV.2019.00612](https://doi.org/10.1109/ICCV.2019.00612)
