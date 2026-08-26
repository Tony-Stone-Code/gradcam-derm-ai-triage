# Additional Evaluation Metrics: Macro and Weighted F1-Scores

Below are the mathematical formulas for Macro F1 and Weighted F1 scores, complete with their academic citations, so you can easily insert them into your Methodology chapter.

***

**5. Macro F1-Score:** This is the unweighted arithmetic mean of the individual F1-scores across all $K = 7$ classes. This metric treats the rarest class (Dermatofibroma) exactly equally to the most common class (Melanocytic Nevus), making it the harshest and most accurate measure of true multi-class competence on an imbalanced dataset (Opitz and Burst, 2019):
    $Macro\ F1 = \frac{1}{K} \sum_{i=1}^{K} F1_i$                                                Eqn. (14)

**6. Weighted F1-Score:** This calculates the F1-score for each class independently, but when calculating the final average, it weights each class score by its "support" $S_i$ (the actual number of true instances for that class in the test set) over the total number of test instances $N$ (Grandini, Bagli and Visani, 2020):
    $Weighted\ F1 = \sum_{i=1}^{K} \left( \frac{S_i}{N} \times F1_i \right)$                     Eqn. (15)

***

### References for the Bibliography:

**For Macro F1-Score:**
> Opitz, J. and Burst, S., 2019. Macro F1 and Macro F1. *arXiv preprint arXiv:1911.03347*.
> **DOI / Link:** [https://arxiv.org/abs/1911.03347](https://arxiv.org/abs/1911.03347)

**For Weighted F1-Score & Multi-Class Metrics:**
> Grandini, M., Bagli, E. and Visani, G., 2020. Metrics for multi-class classification: an overview. *arXiv preprint arXiv:2008.05756*.
> **DOI / Link:** [https://arxiv.org/abs/2008.05756](https://arxiv.org/abs/2008.05756)
