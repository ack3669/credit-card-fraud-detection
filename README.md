# Credit Card Fraud Detection

## Project Overview
This project detects fraudulent credit card transactions using Machine Learning. 
Due to extreme class imbalance (only 0.17% fraud cases), techniques such as 
SMOTE were used to improve detection performance.

## Dataset
Source: Kaggle Credit Card Fraud Detection Dataset

- Total Transactions: 284,807
- Fraud Cases: 492

## Technologies Used
- Python
- Pandas
- Scikit-learn
- Matplotlib
- Imbalanced-learn (SMOTE)

## Model
Logistic Regression was used to classify transactions as fraud or legitimate.

## Workflow
1. Data preprocessing
2. Feature scaling
3. Handling class imbalance using SMOTE
4. Train Logistic Regression model
5. Evaluate using Precision-Recall Curve

## Results
Average Precision (AUPRC): **0.724**

The model successfully identifies fraudulent transactions and can act as a first-line fraud detection system.

## How to Run

```bash
pip install -r requirements.txt
python main.py