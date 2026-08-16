# BITS M.Tech AIML – Machine Learning Assignment 2

## Steel Plate Fault Classification

### 1. Problem Statement

Build and compare multiple classification models for identifying steel plate surface faults and deploy the models through an interactive Streamlit application.

### 2. Dataset Description

**Dataset:** Steel Plates Faults
**Source:** UCI Machine Learning Repository
**UCI ID:** 198
**Instances:** 1,941
**Input features:** 27
**Classes:** 7

**Classes:**

1. Pastry
2. Z_Scratch
3. K_Scratch
4. Stains
5. Dirtiness
6. Bumps
7. Other_Faults

The dataset satisfies the assignment minimum of 12 features and 500 instances.

### 3. Data Splitting Strategy

To make the experiment reproducible and avoid using the test set for model selection:

* **Training:** approximately 70%
* **Validation:** approximately 15%
* **Final Test:** approximately 15%

Both splits are **stratified** so that the seven fault classes are represented proportionally.

The validation set is used for comparing model performance during development. Each model is then refitted on **training + validation** and evaluated once on the untouched final test set.

The random seed is set to `1837`, and the model hyperparameters were selected and configured for this project.

### 4. Models Used

The following five classification models were implemented on the same dataset:

1. Logistic Regression
2. Decision Tree Classifier
3. K-Nearest Neighbors (kNN)
4. Gaussian Naive Bayes
5. Random Forest (Ensemble)

### 5. Evaluation Metrics

For every model, the following evaluation metrics are calculated:

* Accuracy
* AUC
* Precision
* Recall
* F1 Score
* Matthews Correlation Coefficient (MCC)

Because this is a seven-class problem, Precision, Recall and F1 use weighted averaging, and AUC uses one-vs-rest multiclass evaluation.

### 6. Model Performance Comparison

The following table presents the performance of all five classification models on the final held-out test dataset.

| ML Model            |   Accuracy |        AUC |  Precision |     Recall |         F1 |        MCC |
| ------------------- | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: |
| Logistic Regression |     0.6610 |     0.8948 |     0.7134 |     0.6610 |     0.6539 |     0.6046 |
| Decision Tree       |     0.6712 |     0.8419 |     0.6931 |     0.6712 |     0.6735 |     0.5942 |
| kNN                 |     0.7466 |     0.9106 |     0.7447 |     0.7466 |     0.7441 |     0.6749 |
| Naive Bayes         |     0.6164 |     0.8835 |     0.6817 |     0.6164 |     0.6087 |     0.5540 |
| **Random Forest**   | **0.7740** | **0.9391** | **0.7782** | **0.7740** | **0.7752** | **0.7105** |

### 7. Model Performance Observations

#### Logistic Regression

Logistic Regression achieved an accuracy of **66.10%** and an F1 score of **65.39%**. Its AUC of **0.8948** indicates good overall class-separation capability. However, its classification performance was lower than kNN and Random Forest. The results indicate that a linear classification model provides a reasonable baseline for this dataset but may not fully capture the relationships between the input features and the seven fault classes.

#### Decision Tree

The Decision Tree achieved **67.12% accuracy** and an F1 score of **67.35%**, showing slightly better classification performance than Logistic Regression. However, its AUC of **0.8419** was the lowest among the five models, indicating comparatively weaker class discrimination. Its MCC of **0.5942** also indicates moderate predictive performance.

#### kNN

kNN achieved a strong performance with **74.66% accuracy**, **74.41% F1 score**, and **0.9106 AUC**. The results suggest that observations with similar feature characteristics tend to have similar fault categories. kNN performed considerably better than Logistic Regression, Decision Tree and Naive Bayes, but its performance remained below Random Forest.

#### Naive Bayes

Naive Bayes produced the lowest overall classification performance, with **61.64% accuracy**, **60.87% F1 score**, and **0.5540 MCC**. Although its AUC of **0.8835** indicates reasonable class-separation capability, the lower Accuracy, F1 and MCC suggest that this model was less effective at correctly classifying the seven fault categories compared with the other models.

#### Random Forest

Random Forest achieved the **best overall performance**, with **77.40% accuracy**, **0.9391 AUC**, **77.52% F1 score**, and **0.7105 MCC**. It achieved the highest Accuracy, AUC, F1 and MCC among all five models. This indicates that the ensemble approach was effective at capturing the underlying patterns in the dataset and provided the most reliable classification performance among the evaluated models.

#### Overall Winner

**Random Forest is the overall winner for this dataset.** It achieved the highest Accuracy, AUC, F1 Score and MCC on the final held-out test dataset. Therefore, among the five classification models evaluated, Random Forest provides the strongest overall performance for the seven-class Steel Plates Faults classification problem.

### 8. Repository Structure

```text
ML_Assignment_2_Steel_Plates/
│
├── app.py
├── train_models.py
├── generate_report.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── train_data.csv
│   ├── validation_data.csv
│   └── test_data.csv
│
├── model/
│   ├── Logistic_Regression.joblib
│   ├── Decision_Tree.joblib
│   ├── kNN.joblib
│   ├── Naive_Bayes.joblib
│   ├── Random_Forest.joblib
│   ├── feature_names.json
│   └── class_names.json
│
└── results/
    ├── validation_results.csv
    ├── test_results.csv
    ├── split_summary.csv
    ├── class_distribution.csv
    └── metadata.json
```

### 9. How to Run

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Train and evaluate all models:

```bash
python train_models.py
```

This command downloads the UCI dataset, creates the train/validation/test partitions, trains all five models, evaluates them, and saves the model files and results.

Generate the report:

```bash
python generate_report.py
```

Run the Streamlit application:

```bash
streamlit run app.py
```

### 10. Streamlit Features

The application includes:

* CSV test-data upload
* Model-selection dropdown
* Prediction output
* Accuracy
* AUC
* Precision
* Recall
* F1 Score
* Matthews Correlation Coefficient (MCC)
* Classification report
* Confusion matrix
* Stored held-out test results

The application allows the user to upload test data, select one of the trained classification models, generate predictions and view the corresponding evaluation results.

### 11. Final Submission Links

**GitHub Repository:** [ML_Assignment_2_Steel_Plate_Fault_Classification](https://github.com/hatinderkhosla/ML_Assignment_2_Steel_Plate_Fault_Classification)

**Live Streamlit App:** [Steel Plate Fault Classification – Streamlit App](https://mlassignment2steelplatefaultclassification-b8vamppncmz7csra7gr.streamlit.app/)

**BITS Virtual Lab Screenshot:** Included in the final PDF submission.

### 12. Pre-Submission Checklist

Run the complete pipeline in BITS Virtual Lab and verify:

* [ ] All model files are generated.
* [ ] `results/test_results.csv` contains the actual final metrics.
* [ ] `final_report.md` contains the actual values.
* [ ] GitHub repository contains the required files.
* [ ] Streamlit application opens successfully.
* [ ] Screenshot proves execution on BITS Virtual Lab.
* [ ] Repository names, comments, UI wording and observations are customized and understood by the student.
* [ ] The model observations accurately interpret the final test results and identify Random Forest as the overall winner.
* [ ] GitHub Repository and Streamlit App links are updated before submitting the final PDF.
