
# 🕵️‍♀️ Credit Card Fraud Detection — Imbalanced Classification

## 📘 Overview
This project focuses on detecting fraudulent credit card transactions using supervised machine learning techniques. The dataset is highly imbalanced, containing **284,315 non-fraudulent** and **492 fraudulent** transactions (~0.17% fraud rate).  
The goal was to build a model that accurately identifies fraudulent transactions while minimizing false alarms.

---

## 🎯 Objectives
- Handle class imbalance effectively using **SMOTE** and **class weights**.  
- Train robust machine learning models for fraud detection.  
- Evaluate performance using metrics that focus on fraud recall and ROC-AUC.  
- Interpret model behavior through **feature importance** and insights visualization.

---

## 🧠 Key Insights
- Fraudulent transactions are typically **lower in amount** than legitimate ones.  
- Transaction times show **peaks around specific periods** of the day.  
- Features such as **V17, V14, and Amount_Scaled** were identified as the strongest fraud indicators.

---

## ⚙️ Tech Stack
- **Languages:** Python  
- **Libraries:** pandas, NumPy, scikit-learn, imbalanced-learn, seaborn, matplotlib  
- **Algorithms:** Random Forest Classifier, Logistic Regression (baseline)  
- **Balancing Techniques:** SMOTE, Class Weighting  
- **Scaling:** StandardScaler  

---

## 📊 Dataset
- **Source:** [Kaggle Credit Card Fraud Detection Dataset](https://www.kaggle.com/mlg-ulb/creditcardfraud)  
- **Size:** 284,807 transactions × 31 features  
- **Class Distribution:**  
  - Non-fraud: 99.83%  
  - Fraud: 0.17%

---

## 🧩 Approach
1. **Data Exploration & Visualization:**  
   - Checked class imbalance and transaction patterns over time.  
   - Visualized fraud vs. non-fraud amount distributions and correlations.

2. **Preprocessing:**  
   - Dropped non-informative features (`Time`).  
   - Scaled `Amount` using **StandardScaler**.  
   - Split data into train/test sets using `stratify=y`.

3. **Balancing:**  
   - Applied **SMOTE** to oversample minority class in training data.  
   - Used `class_weight='balanced_subsample'` for Random Forest.

4. **Modeling:**  
   - Trained **Random Forest Classifier** (`n_estimators=50`, `max_depth=10`).  
   - Tuned hyperparameters for speed vs. recall trade-off.  

5. **Evaluation:**  
   - Metrics: **Precision, Recall, F1-score, ROC-AUC.**  
   - Achieved strong fraud recall and separation ability.  

---

## 📈 Results

| Metric | Value |
|:-------|:------:|
| **Accuracy** | 0.997 |
| **Precision (Fraud)** | 0.38 |
| **Recall (Fraud)** | 0.88 |
| **F1-Score (Fraud)** | 0.53 |
| **ROC-AUC** | **0.988** |

🟩 **Confusion Matrix**
```
[[56723   141]
 [   12    86]]
```

🧠 **Feature Importance**
Top predictors of fraud: **V17, V14, V12, V10, Amount_Scaled**

---

## 🚀 Future Improvements
- Implement **XGBoost/LightGBM** for faster training and potentially higher recall.  
- Use **threshold tuning** to adjust precision-recall trade-off.  
- Deploy model as an API using **FastAPI or Flask**.  
- Integrate a streaming fraud detection dashboard (real-time updates).  

---

## 📂 Project Structure
```
FraudDetection/
│
├── fraud_detection.ipynb        # Main Jupyter Notebook
├── fraud_detection_model.pkl    # Saved model
├── README.md                    # Project documentation
├── requirements.txt             # Dependencies
└── /images                      # Plots (heatmaps, confusion matrix, etc.)
```

---

## 💡 Key Takeaways
- Successfully tackled a **heavily imbalanced classification** problem.  
- Applied both **statistical** and **sampling** methods to improve recall.  
- Delivered an interpretable and production-ready fraud detection pipeline.  

---

## 🔗 Links
- 📊 **Dataset:** [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/mlg-ulb/creditcardfraud)  
- 💻 **Code Repository:** [GitHub Repository](https://github.com/sudhasai783/CreditCard-Fraud-Detection) *(update after upload)*  
