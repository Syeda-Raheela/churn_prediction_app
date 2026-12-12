# 📉 Customer Churn Prediction System

An end-to-end machine learning application that predicts whether a telecom customer is likely to leave (churn), based on the customer's details. Built as **Task 04** of the AI/ML Internship at **Devixo Solutions**.

🔗 **Live App:** https://churnpredictionapp-2yzbjexqcrtdpj8miqrbxh.streamlit.app

## 📌 Project Overview
The app takes customer information as input, processes it, and shows the churn probability, the risk level and the main risk factors through an interactive Streamlit interface.

## 📊 Dataset
Telco Customer Churn dataset from Kaggle (7,043 customers, 21 columns).

## 🛠️ Technologies
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Streamlit, Joblib, Git & GitHub, Google Colab

## ⚙️ Workflow
1. **Data Processing:** dropped the ID column, fixed data types, filled 11 missing values (median), removed 22 duplicates, checked outliers (IQR), one-hot encoding, standard scaling
2. **Feature Engineering:** `AvgChargePerMonth`, `NumServices`, `TenureGroup`
3. **Model Development:** trained 4 models (Logistic Regression, Random Forest, Gradient Boosting, KNN) and compared them using Accuracy, Precision, Recall, F1-score, Confusion Matrix and ROC-AUC
4. **Hyperparameter Tuning:** GridSearchCV on the best model (Logistic Regression), with a before/after comparison
5. **Model Saving:** final model saved using Joblib
6. **Deployment:** Streamlit Community Cloud

## 🏆 Results
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.740 | 0.505 | 0.761 | 0.607 | 0.842 |
| Gradient Boosting | 0.800 | 0.657 | 0.511 | 0.575 | 0.840 |
| Random Forest | 0.779 | 0.618 | 0.430 | 0.507 | 0.811 |
| KNN | 0.744 | 0.520 | 0.465 | 0.491 | 0.766 |

**Best model:** Logistic Regression (highest ROC-AUC).

**Before vs after tuning (Logistic Regression):**
| Metric | Before | After |
|---|---|---|
| Accuracy | 0.740 | 0.809 |
| Precision | 0.505 | 0.683 |
| Recall | 0.761 | 0.516 |
| F1 | 0.607 | 0.588 |
| ROC-AUC | 0.842 | 0.842 |

## ✨ App Features
- Churn prediction with probability and risk level
- Risk factors for each customer
- Feature importance
- Data visualization page
- Model performance page
- Multiple model selection

## ▶️ Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 📁 Project Structure
```
├── app.py              # Streamlit application
├── features.py         # Feature engineering function
├── metrics.json        # Saved model results
├── requirements.txt    # Dependencies
├── data/clean.csv      # Cleaned dataset
└── models/             # Saved models (.joblib)
```

## 👩‍💻 Author
Syeda Raheela
