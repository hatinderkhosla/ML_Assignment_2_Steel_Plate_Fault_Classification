# Machine Learning Assignment – 2

## Steel Plate Fault Classification

## 1. Problem Statement

Develop and compare five classification algorithms for identifying steel plate surface-fault categories, then expose the trained models through an interactive Streamlit application.

## 2. Dataset Description

The Steel Plates Faults dataset contains **1,941 observations**, **27 input features**, and **seven fault categories**. The data are sourced from the UCI Machine Learning Repository.

The seven fault categories are:

1. Pastry
2. Z_Scratch
3. K_Scratch
4. Stains
5. Dirtiness
6. Bumps
7. Other_Faults

## 3. Data Split

The dataset was divided using stratified sampling into approximately:

- **70% Training**
- **15% Validation**
- **15% Final Test**

The validation partition is used for model comparison and selection during development, while the final test partition remains held out until final evaluation.

Each model is refitted using the combined training and validation data before its final performance is measured on the untouched test partition.

## 4. Models Evaluated

The following five classification algorithms were implemented:

1. Logistic Regression
2. Decision Tree Classifier
3. K-Nearest Neighbors (kNN)
4. Gaussian Naive Bayes
5. Random Forest

## 5. Evaluation Metrics

The following six evaluation metrics were calculated for every model:

- Accuracy
- AUC
- Precision
- Recall
- F1 Score
- Matthews Correlation Coefficient (MCC)

For this seven-class classification problem, Precision, Recall and F1 use weighted averaging. AUC is calculated using one-vs-rest multiclass evaluation.

## 6. Model Comparison – Final Test Set

| ML Model | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.6610 | 0.8948 | 0.7134 | 0.6610 | 0.6539 | 0.6046 |
| Decision Tree | 0.6712 | 0.8419 | 0.6931 | 0.6712 | 0.6735 | 0.5942 |
| kNN | 0.7466 | 0.9106 | 0.7447 | 0.7466 | 0.7441 | 0.6749 |
| Naive Bayes | 0.6164 | 0.8835 | 0.6817 | 0.6164 | 0.6087 | 0.5540 |
| **Random Forest** | **0.7740** | **0.9391** | **0.7782** | **0.7740** | **0.7752** | **0.7105** |

## 7. Model Performance Observations

### Logistic Regression

Logistic Regression achieved **66.10% accuracy** and an **F1 score of 65.39%**. Its **AUC of 0.8948** indicates good overall class-separation capability. However, its classification performance was lower than kNN and Random Forest. The results indicate that Logistic Regression provides a reasonable baseline but may not fully capture the relationships between the input features and the seven fault classes.

### Decision Tree

The Decision Tree achieved **67.12% accuracy** and an **F1 score of 67.35%**, showing slightly better classification performance than Logistic Regression. However, its **AUC of 0.8419** was the lowest among the five models, indicating comparatively weaker class discrimination. Its **MCC of 0.5942** also indicates moderate predictive performance.

### kNN

kNN achieved a strong performance with **74.66% accuracy**, **74.41% F1 score**, and **0.9106 AUC**. The results suggest that observations with similar feature characteristics tend to have similar fault categories. kNN performed considerably better than Logistic Regression, Decision Tree and Naive Bayes, but its performance remained below Random Forest.

### Naive Bayes

Naive Bayes produced the lowest overall classification performance, with **61.64% accuracy**, **60.87% F1 score**, and **0.5540 MCC**. Although its **AUC of 0.8835** indicates reasonable class-separation capability, its lower Accuracy, F1 and MCC indicate weaker classification performance compared with the other evaluated models.

### Random Forest

Random Forest achieved the **best overall performance**, with **77.40% accuracy**, **0.9391 AUC**, **77.52% F1 score**, and **0.7105 MCC**. It achieved the highest Accuracy, AUC, F1 and MCC among all five models. The results indicate that the ensemble approach provided the strongest overall classification performance for this dataset.

## 8. Overall Winner

**Random Forest is the overall winner for this dataset.**

During model selection, the validation weighted F1 score was used to select the best-performing model without using the final test set for model selection.

After selection, the models were evaluated on the final held-out test dataset. Random Forest achieved the highest **Accuracy (77.40%)**, **AUC (0.9391)**, **F1 Score (77.52%)**, and **MCC (0.7105)** in the final test evaluation.

Therefore, Random Forest provides the strongest overall performance among the five evaluated classification models for the seven-class Steel Plates Faults classification problem.

## 9. Streamlit Application

The Streamlit application provides:

- CSV test-data upload
- Model selection
- Prediction output
- Accuracy
- AUC
- Precision
- Recall
- F1 Score
- Matthews Correlation Coefficient (MCC)
- Classification report
- Confusion matrix
- Stored held-out test performance

The application allows the user to upload labeled test data, select one of the trained classification models, generate predictions, and view the corresponding evaluation results.

## 10. Submission Links

- **GitHub Repository:** [ML_Assignment_2_Steel_Plate_Fault_Classification](https://github.com/hatinderkhosla/ML_Assignment_2_Steel_Plate_Fault_Classification)
- **Live Streamlit App:** [Steel Plate Fault Classification – Streamlit App](https://mlassignment2steelplatefaultclassification-b8vamppncmz7csra7gr.streamlit.app/)
- **BITS Virtual Lab Screenshot:** Included in the final PDF submission.

## 11. Pre-Submission Verification

Before submission, verify that:

- All five trained model files are generated.
- `results/test_results.csv` contains the actual final test metrics.
- The reported metrics in this document match the generated results.
- The GitHub repository contains the required source code, README, requirements file, test data and model files.
- The Streamlit application opens successfully.
- The BITS Virtual Lab screenshot demonstrates execution of the project.
- The GitHub repository link is updated.
- The live Streamlit application link is updated.
- The final PDF contains the required README content, links and BITS Virtual Lab screenshot.
