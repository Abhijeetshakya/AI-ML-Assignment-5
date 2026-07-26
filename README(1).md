# Assignment 5 — Employee Attrition Prediction using Decision Tree and Random Forest

**Author:** Abhijeet Shakya
**Registration Number:** 23BCE10383
**Application Number:** IN26010262
**Batch:** 2B

## Objective
Predict whether an employee is likely to leave the organization (attrition) based on demographic, professional, and work-related attributes, using **Decision Tree** and **Random Forest** classifiers, and compare their performance.

## Dataset Link
IBM HR Analytics Employee Attrition & Performance dataset (Kaggle):
https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset

> The dataset (`WA_Fn-UseC_-HR-Employee-Attrition.csv`, 1470 rows × 35 columns) is **not included in this repository**. Download it from the Kaggle link above and place it in the project root before running the notebook.

## Libraries Used
- `pandas`, `numpy` — data loading and manipulation
- `matplotlib`, `seaborn` — visualization (confusion matrices, feature importance, tuning curves)
- `scikit-learn` — `DecisionTreeClassifier`, `RandomForestClassifier`, train/test split, label encoding, and evaluation metrics

## Methodology
1. **Data Understanding** — loaded the dataset, inspected the first five records, identified numerical vs. categorical features, target variable (`Attrition`), and reviewed `.info()` / `.describe()`.
2. **Data Preprocessing**
   - Checked for missing values (none found).
   - Dropped uninformative columns: `EmployeeCount`, `StandardHours`, `Over18` (constant across all rows) and `EmployeeNumber` (unique ID).
   - Label-encoded the target (`Attrition`: Yes → 1, No → 0) and one-hot encoded the remaining categorical features.
   - Split the data 80/20 into training and testing sets (stratified on the target to preserve the class ratio).
3. **Model Development**
   - **Decision Tree Classifier** (default parameters, `random_state=42`)
   - **Random Forest Classifier** (`n_estimators=100`, `random_state=42`)
   - Both trained on the same training set and evaluated on the same held-out test set.
4. **Model Evaluation** — Accuracy, Precision, Recall, F1-score, confusion matrices for both models, and a feature importance plot for Random Forest.
5. **Bonus (optional)** — Tuned `n_estimators` (10, 50, 100, 200, 400) for Random Forest and compared accuracy/F1 across values.

## Results

| Model         | Accuracy | Precision | Recall | F1-Score |
|---------------|----------|-----------|--------|----------|
| Decision Tree | 0.7653   | 0.3103    | 0.3830 | 0.3429   |
| Random Forest | 0.8333   | 0.4167    | 0.1064 | 0.1695   |

*(Attrition is imbalanced — only ~16% of employees in the dataset actually left — which affects precision/recall on the minority "Yes" class for both models.)*

Confusion matrices and the Random Forest feature-importance plot are generated in the notebook (`confusion_matrices.png`, `feature_importance.png`).

## Model Comparison
- **Random Forest** achieved higher overall **accuracy (~83% vs ~77%)** and higher **precision** than the single Decision Tree, since averaging 100 trees reduces variance and produces more conservative, stable predictions.
- The **Decision Tree** achieved higher **recall** on the minority ("Yes"/leaves) class in this run — it flags more true attrition cases, but also produces more false positives (lower precision), consistent with a single, unrestricted tree overfitting to specific training patterns.
- This is a classic **precision–recall trade-off** under class imbalance: Random Forest is more accurate overall and more precise, but Decision Tree catches more actual leavers at the cost of more false alarms.
- Random Forest's feature-importance ranking is more reliable than reading splits off one tree, since it is aggregated over many bootstrapped trees and random feature subsets.

## Conclusion
Based on the evaluation metrics, the **Random Forest classifier performed better overall**, showing higher accuracy and precision than the single Decision Tree, though the Decision Tree recalled more true attrition cases in this specific run. This trade-off is expected: Random Forest builds 100 individual decision trees, each trained on a bootstrapped sample of the data with a random subset of features considered at every split, and combines their predictions by majority voting. This ensembling reduces variance — the errors of individual trees, which are often overfit to quirks in their specific training samples, tend to cancel out when averaged, giving a more stable and generalizable model.

A key limitation of a single **Decision Tree** is that it is highly prone to **overfitting**: it can keep splitting until it creates very deep, complex trees that fit noise in the training data rather than the true underlying pattern, and small changes in training data can produce an entirely different tree structure, making it unstable. **Random Forest** largely fixes this instability, but at the cost of **interpretability** — instead of one readable set of if-else rules, its prediction is the aggregate of 100 trees, effectively a "black box." It is also more computationally expensive to train and store, which matters when interpretability or lightweight deployment is a business requirement (e.g., explaining to HR *why* a specific employee was flagged as a flight risk).

## Bonus Challenge (Hyperparameter Tuning)
Tuned `n_estimators` for the Random Forest model:

| n_estimators | Accuracy | Precision | Recall | F1-Score |
|--------------|----------|-----------|--------|----------|
| 10           | 0.8435   | 0.5294    | 0.1915 | 0.2813   |
| 50           | 0.8469   | 0.5714    | 0.1702 | 0.2623   |
| 100          | 0.8333   | 0.4167    | 0.1064 | 0.1695   |
| 200          | 0.8265   | 0.3333    | 0.0851 | 0.1356   |
| 400          | 0.8299   | 0.3636    | 0.0851 | 0.1379   |

**Observation:** In this run, a smaller number of trees (10–50) actually gave slightly better precision and F1-score than 100+ trees, and performance generally plateaus/slightly degrades beyond ~50–100 estimators for this dataset size. This shows that more trees don't always monotonically improve results — beyond a certain point, additional estimators mainly add computation and memory cost without a meaningful accuracy gain, so tuning `n_estimators` (rather than assuming "more is always better") is worthwhile.

## Repository Contents
- `Assignment-5.ipynb` — full notebook with code, outputs, and plots
- `README.md` — this file
