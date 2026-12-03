<div align="center">

<img src="Assets/banner.png" alt="Machine Learning Comparative Analysis" width="100%"/>

<br/>

[![Status: Complete](https://img.shields.io/badge/Status-Complete-brightgreen?style=for-the-badge)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)
[![Module](https://img.shields.io/badge/CM3015-Machine%20Learning%20%26%20Neural%20Networks-7c3aed?style=for-the-badge)]()
[![Assessment](https://img.shields.io/badge/Assessment-Midterm-7c3aed?style=for-the-badge)]()

[![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)]()
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)]()
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)]()
[![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white)]()
[![Matplotlib](https://img.shields.io/badge/Matplotlib-11557c?style=flat-square)]()
[![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)]()

**How far can you get without labels?**<br/>
PCA and K-Means implemented from scratch in NumPy, validated against scikit-learn, then pitted against a supervised Decision Tree on a medical dataset and a handwriting dataset.

[Results](#-results) •
[K-Means in Motion](#-k-means-in-motion) •
[From Scratch](#-built-from-scratch-verified-against-scikit-learn) •
[Experiments](#-experiments) •
[Quick Start](#-quick-start)

</div>

<br/>

## ✦ At a Glance

<table>
<tr>
<td align="center" width="25%"><h2>2</h2><sub>algorithms written<br/>from scratch (PCA, K-Means)</sub></td>
<td align="center" width="25%"><h2>2</h2><sub>real datasets<br/>medical + handwriting</sub></td>
<td align="center" width="25%"><h2>93.9 %</h2><sub>best accuracy<br/>Decision Tree · Breast Cancer</sub></td>
<td align="center" width="25%"><h2>90.9 %</h2><sub>K-Means agreement<br/>with zero labels</sub></td>
</tr>
</table>

<br/>

## 🏆 Results

<div align="center">
<img src="Assets/results-scoreboard.png" alt="Accuracy of K-Means and Decision Trees on both datasets" width="100%"/>
</div>

<br/>

| Dataset | K-Means · raw scaled | K-Means · PCA | Decision Tree · best depth |
|---|:-:|:-:|:-:|
| 🩺 **Breast Cancer** (569 × 30, 2 classes) | 90.5 % | 90.9 % *(2D)* | **93.9 %** *(depth 4)* |
| ✍️ **Digits** (1,797 × 64, 10 classes) | 61.7 % | 64.8 % *(10D)* | **82.2 %** *(full depth)* |

- **On Breast Cancer, structure does most of the work.** The two diagnoses separate so cleanly that unsupervised K-Means nearly matches a supervised tree.
- **On Digits, ten overlapping classes break K-Means.** On raw data it never forms a cluster for **5**, puts **145 of 180 nines** with the threes, and merges most **8s** into the 1s cluster.
- **PCA helps K-Means on both datasets** by stripping noisy dimensions, from 90.5 % to 90.9 % and from 61.7 % to 64.8 %.
- **Deep trees overfit.** On Breast Cancer, an unrestricted tree scores 100 % on training data but only 91.2 % on test. Capping the depth at 4 lifts test accuracy to 93.9 %.

> [!NOTE]
> K-Means accuracy is computed after mapping each cluster to its majority class and is scored over the full dataset. Decision Trees are scored on a held-out, stratified 20 % test split (`random_state = 42`).

<br/>

## 🎯 K-Means in Motion

<div align="center">
<img src="Assets/kmeans-convergence.gif" alt="The from-scratch K-Means converging on the Breast Cancer PCA projection" width="100%"/>
<sub><i>The notebook's own <code>my_kmeans</code> on the 2D PCA projection of Breast Cancer. The centroids (✕) start almost on top of each other and walk apart until they settle. It reaches the same final inertia as the notebook (5,333). The right panel shows the true diagnoses, which the algorithm never sees.</i></sub>
</div>

<br/>

## 🧪 Built From Scratch, Verified Against scikit-learn

<table>
<tr>
<td width="50%" valign="top">

### 📐 `my_pca`
1. Mean-centre the data
2. Covariance matrix
3. Eigen-decomposition (`np.linalg.eigh`)
4. Sort by eigenvalue
5. Project onto the top *k* eigenvectors

**Check:** explained-variance ratios match scikit-learn's `PCA` **to 8 decimal places**.
```
sklearn: [0.44272026 0.18971182 0.09393163 ...]
ours:    [0.44272026 0.18971182 0.09393163 ...]
```

</td>
<td width="50%" valign="top">

### 🎯 `my_kmeans`
1. Pick *k* random samples as centroids
2. Assign each point to its nearest centroid
3. Move centroids to their cluster means
4. Repeat until the shift is under `1e-4`
5. Report inertia

**Check:** inertia matches scikit-learn's `KMeans` to **within 0.002 %**.
```
sklearn inertia: 11595.683
ours:            11595.527
```

</td>
</tr>
</table>

<br/>

## 🔬 Experiments

```mermaid
flowchart LR
    A["📦 load_breast_cancer<br/>load_digits"] --> B["⚖️ StandardScaler"]
    B --> C["📐 my_pca<br/>explained variance · 2D projection"]
    B --> D["🎯 my_kmeans<br/>on raw scaled data"]
    C --> E["🎯 my_kmeans<br/>on PCA-reduced data"]
    D --> F["🏷️ map clusters to labels<br/>accuracy · confusion matrix"]
    E --> F
    B --> G["🌳 Decision Tree<br/>80/20 split · depth sweep 2→∞"]
    F --> H["📊 Compare"]
    G --> H
```

<details>
<summary><b>🩺 Breast Cancer figures</b> (PCA, elbow method, tree depth)</summary>
<br/>
<p align="center">
<img src="Assets/bc-explained-variance.png" alt="Breast Cancer explained variance" width="49%"/> <img src="Assets/bc-pca-2d.png" alt="Breast Cancer PCA 2D projection" width="49%"/>
</p>
<p align="center">
<img src="Assets/bc-elbow.png" alt="Breast Cancer elbow method" width="49%"/> <img src="Assets/bc-tree-depth.png" alt="Breast Cancer decision tree depth vs accuracy" width="49%"/>
</p>
The first principal component alone explains <b>44.3 %</b> of the variance, and the first two explain 63.2 %. Test accuracy peaks at depth 4 and drops once the tree starts memorising.
</details>

<details>
<summary><b>✍️ Digits figures</b> (PCA, elbow method, tree depth)</summary>
<br/>
<p align="center">
<img src="Assets/digits-explained-variance.png" alt="Digits explained variance" width="49%"/> <img src="Assets/digits-pca-2d.png" alt="Digits PCA 2D projection" width="49%"/>
</p>
<p align="center">
<img src="Assets/digits-elbow.png" alt="Digits elbow method" width="49%"/> <img src="Assets/digits-tree-depth.png" alt="Digits decision tree depth vs accuracy" width="49%"/>
</p>
Variance is spread much more thinly across the 64 pixels, which is why two dimensions overlap so heavily. Tree accuracy climbs from 31 % at depth 2 to 82 % unrestricted.
</details>

<br/>

## 🚀 Quick Start

```bash
git clone https://github.com/naveenlabs/Machine-Learning-Comparative-Analysis.git
cd Machine-Learning-Comparative-Analysis
pip install -r requirements.txt
jupyter notebook Notebooks/CM3015_ML_Analysis.ipynb
```

> [!TIP]
> No downloads needed. Both datasets ship with scikit-learn (`load_breast_cancer`, `load_digits`). The notebook is also saved already executed, so every result and figure is readable on GitHub.

<br/>

## 📁 Repository Structure

```
Machine-Learning-Comparative-Analysis/
├── Notebooks/
│   └── CM3015_ML_Analysis.ipynb      108 cells · 72 markdown · 36 code
├── Assets/                           README images
├── requirements.txt
└── LICENSE
```

<details>
<summary><b>📓 What's inside the notebook</b></summary>
<br/>

1. **Setup:** imports, fixed seed (`RANDOM_STATE = 42`), loading both datasets, standard scaling
2. **Algorithms:** PCA and K-Means from scratch, each sanity-checked and validated against scikit-learn, plus helpers for cluster-to-label mapping, accuracy and confusion matrices
3. **Breast Cancer experiments:** explained variance, 2D projection, K-Means on raw vs PCA data, elbow method, Decision Tree baseline and depth sweep
4. **Digits experiments:** the same pipeline on a 10-class problem
5. **Overall summary:** interpretation per dataset and a comparative evaluation

</details>

<br/>

## 👤 Author

**Dhanarasu Naveen** · BSc Computer Science, University of London (via SIM Singapore)

## 📝 License

Released under the [MIT License](LICENSE).

<div align="center">
<br/>
<sub>Built for <b>CM3015 Machine Learning and Neural Networks</b> (midterm) · BSc Computer Science, University of London</sub><br/>
<sub>The final for this module → <a href="https://github.com/naveenlabs/Network-Intrusion-Detection-Deep-Learning">Network Intrusion Detection</a></sub>
</div>
