# home-loan-default-risk-prediction
End-to-end machine learning project for home loan default risk prediction using seven interconnected datasets, exploratory data analysis, feature engineering, and model comparison.
# Home Loan Default – Risk Management

## Project Overview

This project focuses on analysing customer financial information and developing machine learning models to predict the likelihood of home loan default.

The objective is to help financial institutions identify potential credit risks by analysing customer application details, previous credit history, repayment behaviour and financial indicators.

The project uses seven interconnected datasets from the Home Credit Default Risk dataset and applies exploratory data analysis, feature engineering and machine learning techniques to develop a predictive credit-risk assessment model.

## Business Problem

Financial institutions face challenges in identifying customers who may default on their loans. Traditional credit assessment methods may not capture all relevant patterns in customer financial and repayment histories.

This project aims to analyse historical customer data and predict the probability of loan default, supporting better-informed credit-risk assessment.

## Project Objectives

- Perform exploratory data analysis on all seven datasets.
- Identify patterns and factors associated with loan default.
- Handle missing values, categorical variables and outliers.
- Aggregate historical customer records and integrate multiple datasets.
- Perform feature engineering to create meaningful predictive variables.
- Train and compare multiple machine learning algorithms.
- Evaluate model performance using appropriate classification metrics.
- Identify important features influencing default predictions.

## Dataset Information

The project uses the following seven datasets:

| Dataset | Description |
|---|---|
| application_train.csv | Customer application information and target variable |
| bureau.csv | Previous credit information from other financial institutions |
| bureau_balance.csv | Monthly credit bureau balance information |
| previous_application.csv | Historical loan application records |
| POS_CASH_balance.csv | Point-of-sale and cash loan repayment information |
| credit_card_balance.csv | Historical credit card balance information |
| installments_payments.csv | Previous loan installment and repayment records |

**Dataset source:** [Kaggle – Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data)

The original CSV files are not included in this repository because of their large size. Refer to the dataset source above to download them.

Place the downloaded CSV files inside the `data/` directory before running the notebook.

## Technologies and Libraries

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost

## Project Workflow

1. **Data Loading and Inspection:** Loaded and examined all seven datasets.
2. **Exploratory Data Analysis:** Analysed distributions, missing values, categorical variables and relationships with loan default.
3. **Data Preprocessing:** Handled missing values and prepared numerical and categorical features.
4. **Feature Engineering:** Aggregated historical credit and repayment information at customer level.
5. **Dataset Integration:** Combined application information with historical customer records using the customer identifier.
6. **Model Preparation:** Performed stratified train-test splitting and built preprocessing pipelines.
7. **Model Development:** Trained Logistic Regression, Decision Tree, Random Forest, Gradient Boosting and XGBoost.
8. **Model Evaluation:** Compared accuracy, precision, recall, F1-score, ROC-AUC and PR-AUC.
9. **Threshold Tuning:** Adjusted the XGBoost classification threshold using validation data to improve default detection.
10. **Feature Importance:** Identified important variables contributing to model predictions.

## Model Performance

The following table summarises the performance of the evaluated models.

| Model | Accuracy | Default Precision | Default Recall | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 70.15% | 17% | 70% | 0.7662 | 0.2491 |
| Decision Tree | 65.85% | 15% | 66% | 0.7085 | 0.1960 |
| Random Forest | 73.59% | 18% | 63% | 0.7524 | 0.2311 |
| Gradient Boosting | 91.98% | 62% | 2% | 0.7687 | 0.2609 |
| XGBoost (Default Threshold) | 72.52% | 18% | 68% | 0.7755 | 0.2718 |
| XGBoost (Tuned Threshold) | 65.21% | 16% | 76.41% | 0.7755 | 0.2718 |

**Note:** Precision and recall refer to the defaulter class (`TARGET = 1`).

## Final Model Selection

XGBoost was selected as the preferred model candidate for further evaluation because it achieved the highest ROC-AUC (0.7755) and PR-AUC (0.2718) among the evaluated models.

After threshold tuning, the model achieved a default recall of 76.41%, improving its ability to identify potential defaulters.

However, the tuned model also produced a substantial number of false-positive predictions. Further optimisation, probability calibration, fairness assessment and validation are required before real-world deployment.

## Key Findings

- The dataset contains a significant class imbalance, with approximately 8.07% of applicants belonging to the defaulter class.
- External credit-related scores were among the most influential predictive features.
- Historical repayment behaviour provided additional information for assessing credit risk.
- Aggregating historical datasets helped create a more comprehensive customer-level dataset.
- Threshold tuning improved default detection but increased false-positive predictions.

## Project Limitations

- The target dataset is highly imbalanced.
- The tuned model produces a considerable number of false-positive predictions.
- Missing values and incomplete historical records may affect predictive performance.
- The model requires additional fairness and regulatory assessment.
- Earlier exploratory threshold analysis involved the test set, so the final test results are not a completely untouched evaluation.

## Repository Structure

```text
home-loan-default-risk-prediction/
│
├── data/
│   └── README.md
│
├── HomeLoanProject_FinalReview.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## How to Run the Project

1. Clone this repository:

   ```bash
   git clone <your-repository-url>
   ```

2. Navigate to the project directory:

   ```bash
   cd home-loan-default-risk-prediction
   ```

3. Install the required libraries:

   ```bash
   pip install -r requirements.txt
   ```

4. Download the datasets from Kaggle and place the CSV files inside the `data/` directory.

5. Open the Jupyter Notebook:

   ```bash
   jupyter notebook
   ```

6. Open `HomeLoanProject_FinalReview.ipynb` and execute the notebook.

**Note:** Dataset paths in the notebook may need to be adjusted to match your local directory structure.

## Conclusion

This project demonstrates an end-to-end machine learning workflow for home loan default risk prediction, from exploratory data analysis and historical data integration to model development, evaluation and threshold optimisation.

The results demonstrate how customer application information, credit history and repayment behaviour can be used to support credit-risk assessment and identify potential loan defaulters.

---

**Project Type:** Machine Learning | Classification | Credit Risk Analysis

**Domain:** Banking and Financial Services

**Developed using:** Python and Machine Learning
