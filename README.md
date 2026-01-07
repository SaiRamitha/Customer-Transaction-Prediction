# Customer Transaction Prediction
## Project Overview

In the banking domain, identifying customers who are likely to make transactions in the future is crucial for customer engagement, risk analysis, and business planning.
This project focuses on building an end-to-end machine learning pipeline to predict whether a customer will make a transaction, using anonymized transactional data.

The project is designed to be production-aware, emphasizing:

- Data preprocessing
- Handling class imbalance
- Model comparison
- Business-driven evaluation metrics

##  Problem Statement

To build a predictive system that helps a bank identify which customers are likely to make a transaction in the future, irrespective of the transaction amount.

Target Variable:

- 0 → Customer will not make a transaction
- 1 → Customer will make a transaction

## Dataset Description

- Domain: Banking
- Rows: ~200,000
- Features: 200 anonymized numerical features

## Additional Columns:
- ID_code – Unique customer identifier
- target – Binary outcome

## Tech Stack

- Programming Language: Python
- Libraries: Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn
- Environment: VS Code, Jupyter Notebook
- Version Control: Git & GitHub

Customer-Transaction-Protection/
│
├── data/
│   └── train.csv
│
├── notebooks/
│   └── customer_transaction_prediction.ipynb
│
├── sql/
│   └── table_schema.sql
│
├── requirements.txt
├── README.md
└── .gitignore

## Project Workflow
1. Data loading and inspection
2. Class imbalance analysis
3. Feature-target separation
4. Train–test split with stratification
5. Feature scaling (where applicable)
6. Model training and evaluation
7. Model comparison and selection
8. Production recommendation

### Class Imbalance Insight
The dataset is highly imbalanced:
- ~90% → No transaction
- ~10% → Transaction

Because of this:
- Accuracy is misleading
- ROC-AUC and Recall are used as primary evaluation metrics

### Models Implemented

- Logistic Regression (Baseline & Final Model)
- Random Forest
- Random Forest with Class Weighting
- Gradient Boosting

| Model               | ROC-AUC  | Recall (Class 1) | Key Observation              |
| ------------------- | -------- | ---------------- | ---------------------------- |
| Logistic Regression | **0.86** | **0.26**         | Best balance & interpretable |
| Random Forest       | 0.82     | 0.00             | Biased to majority class     |
| RF (Balanced)       | 0.78     | Improved         | Trade-off observed           |
| Gradient Boosting   | 0.82     | 0.02             | High precision, low recall   |


## Final Model Selection
### Logistic Regression was selected for production because:

- Highest ROC-AUC score
- Better recall for minority class
- Stable performance on high-dimensional data
- High interpretability (important for banking & regulatory use cases)
- Faster training and inference

## Challenges Faced & Solutions

### Class Imbalance:
Handled by using ROC-AUC as the primary metric and experimenting with class weighting.

## High Dimensionality:
Used feature scaling and regularized models to ensure stability.

### Anonymized Features:
Focused on statistical learning rather than domain-driven assumptions.

### Training Time:
Optimized ensemble model parameters to balance performance and efficiency.

## How to run the project
# Create virtual environment
python -m venv venv

# Activate environment (Windows)
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Launch Jupyter Notebook
jupyter notebook

notebooks/customer_transaction_prediction.ipynb

## 🎓 Role-Based Relevance

**Data Analyst**
- Data understanding and class imbalance analysis
- Business-focused metric interpretation
- Insight-driven evaluation using ROC-AUC

**Data Scientist**
- Feature preprocessing and model comparison
- Handling imbalanced classification problems
- Model evaluation and selection

**Data Engineer**
- Structured project organization
- Reproducible environment setup
- Pipeline-oriented workflow design


## 📌 Key Takeaway
This project demonstrates the importance of balancing model performance, interpretability, and business objectives when working with imbalanced and anonymized banking data in real-world production systems.

