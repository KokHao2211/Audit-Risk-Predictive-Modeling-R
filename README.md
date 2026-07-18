# Audit Risk Profiling & Classification Pipeline (R)

##  Project Overview
This project targets corporate risk management by leveraging both unsupervised and supervised machine learning techniques in R to flag fraudulent or high-risk internal audit categories. Using structural data profiling, PCA, and multi-model classification approaches, the pipeline evaluates distinct operational anomalies to assess organizational vulnerability.

##  Project Architecture & Pipeline

### 1. Data Ingestion & Preprocessing
- Cleaned and aligned columns between trial records and internal audit metrics.
- Handled structural scaling discrepancies and treated data sparsity utilizing localized median imputation techniques.
- Structured targets and high-cardinality predictors into analytical levels (factors).

### 2. Unsupervised Modeling & Dimension Reduction
- **Exploratory Analytics:** Modeled variable distributions, outlier boxes, and multicollinearity spaces via structural correlation plotting.
- **PCA:** Isolated primary variances across dimensions and established eigenvector loading contributions.
- **Clustering:** Evaluated structural partitions ($k=3$) comparing **K-Means** (elbow/silhouette metrics) vs. **Hierarchical Ward.D2** clustering models to profile localized risk concentrations.

### 3. Supervised Classification & Performance Evaluation
Evaluated and calculated operational accuracy and Area Under the Curve (AUC) across six standard statistical approaches:
- **Logistic Regression (GLM):** Established probability boundaries.
- **Decision Trees:** Pruned tree sizes dynamically via cross-validation misclassification rates to optimize structural tree paths.
- **Naive Bayes:** Calculated operational probabilistic likelihood benchmarks.
- **Linear Discriminant Analysis (LDA):** Separated target categories utilizing linear combinations of features.
- **K-Nearest Neighbors (KNN):** Iterated hyperparameter tuning across $k \in \{3, 5, 7, 9, 11\}$ to identify optimal accuracy parameters.
- **PCA-augmented Logistic Regression:** Modeled the primary 10 principal components to handle high-dimensional spaces.

##  Tech Stack & Libraries Used
- **Data Engineering:** `dplyr`, `tidyverse`
- **Visualization:** `corrplot`, `FactoMineR`, `factoextra`, `dendextend`
- **Modeling & Frameworks:** `caret`, `tree`, `e1071`, `MASS`, `kknn`, `pROC`, `cluster`

##  How to Execute
1. Download the script `audit_risk_analytics.R`.
2. Ensure `audit_risk.csv` and `trial.csv` datasets are set up in your working directory.
3. Execute the script to evaluate metrics summary and model comparison tables (`model_results`).

##  Results
<img width="750" height="750" alt="image" src="https://github.com/user-attachments/assets/5ea15ad2-f1e3-4630-a2f5-8fbe4d2466ec" />
<p align=center> Correlation heatmap </p>

<img width="750" height="750" alt="image" src="https://github.com/user-attachments/assets/9034b0ed-1c5f-4d6b-935e-12f18ad9787b" />
<p align=center> PCA Variable Contribution </p>

<img width="750" height="750" alt="image" src="https://github.com/user-attachments/assets/1508e712-acad-480c-bbec-c50d533dc68e" />
<p align=center> Elbow Method for Optimal K </p>

<img width="887" height="432" alt="image" src="https://github.com/user-attachments/assets/49933f0a-a37f-4180-b060-3dff8962884c" />
K-Means Cluster Plot

<img width="862" height="426" alt="image" src="https://github.com/user-attachments/assets/0c7c7aa9-2bf6-40b1-ba83-0a4e5e383c14" />
<p align=center> ROC-AUC of Naive Bayes </p>

<img width="313" height="93" alt="image" src="https://github.com/user-attachments/assets/a6e7ded4-67bf-4120-9fd7-e565dd761a5c" />
<p align=center> Model Comparison table </p>
