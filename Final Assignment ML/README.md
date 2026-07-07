# Payment Fraud Detection — ML Assignment

A machine learning project detecting fraudulent financial transactions, built as a final assignment for the Introduction to Machine Learning course at Inholland University of Applied Sciences.

**Authors:** Alaa Al-Ghurbani, Ankita B.K., Irdina Ahmed

## What this project does

- Explores and cleans a large-scale financial transactions dataset (~6.3M rows)
- Performs statistical analysis (chi-square tests for categorical features)
- Builds and compares multiple classification models:
  - Dummy baseline classifier
  - Logistic Regression
  - Decision Tree (with hyperparameter tuning via GridSearchCV)
- Validates models with stratified cross-validation
- Evaluates performance using precision, recall, F1-score, and confusion matrices
- Generates visualizations: fraud rate by transaction type, amount distribution by fraud label, correlation heatmap, and target class distribution

## Project structure

```
Final Assignment ML/
├── payment_fraud_assignment.py   # Main analysis and modeling script
├── outputs/                      # Generated charts (from a full run)
│   ├── target_distribution.png
│   ├── fraud_rate_by_type.png
│   ├── amount_by_fraud_boxplot.png
│   └── correlation_heatmap.png
└── README.md
```

## Dataset

This project uses the **PaySim synthetic financial dataset** (mobile money transaction simulator), a public dataset commonly used for fraud detection research. It is not included in this repository due to file size (~490MB).

To run this project yourself:
1. Download the dataset — search "PaySim" or "Online Payments Fraud Detection Dataset" on Kaggle
2. Place the CSV in this folder, named `payment fraud.csv`
3. Run the script (see below)

## How to run

```bash
pip install -r requirements.txt
python payment_fraud_assignment.py
```

Output charts will be saved to the `outputs/` folder.

## Tech stack

Python · pandas · scikit-learn · scipy · matplotlib · seaborn
