
#  HR Analytics - Employee Status Prediction

##  Overview
This project focuses on analyzing a **real-world HR dataset** and building **machine learning models** to predict the **Employee Status** (Active, Terminated, Future Start, etc.).  
The workflow includes data cleaning, feature engineering, model comparison, and performance evaluation.

---

##  Dataset
- **Rows:** 3150  
- **Columns:** 39  
- **Target:** `EmployeeStatus`  
- **Examples of columns:** Department, Position, Pay Rate, Manager Name, Recruitment Source, etc.

---

##  Steps Performed

### 1.  Data Cleaning
- Filled missing values:
  - **Categorical columns:** with mode  
  - **Numerical columns:** with median  
- Optimized memory by converting datatypes (`int8`, `float32`)
- Dropped irrelevant columns:  
  `['Unnamed: 0','FirstName','LastName','Supervisor','ADEmail','LocationCode','Employee ID','Trainer']`

---

### 2. Exploratory Data Analysis (EDA)
- Visualized distributions and outliers using **Seaborn** and **Matplotlib**
- Checked relationships between each feature and the target
- Generated boxplots and scatterplots for numerical columns

---

### 3. Outlier Detection
Used **IQR method** to detect outliers in numerical columns:
```python
def find_outliers(series):
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    return series[(series < lower) | (series > upper)]
````

---

### 4. Feature Encoding

* Applied **One-Hot Encoding** using:

  ```python
  df = pd.get_dummies(df, drop_first=True)
  ```

---

### 5. Feature Scaling

Used **RobustScaler** to normalize data while being resistant to outliers.

---

### 6. Feature Selection

* Trained a **RandomForestClassifier** to determine feature importances
* Selected the **Top 5 features** based on their contribution to the model

---

### 7. Model Training & Evaluation

Compared multiple models:

| Model               | F1 Score   | Accuracy         |
| ------------------- | ---------- | ---------------- |
| Logistic Regression |  Highest   | Best performance |
| Random Forest       | Good       | -                |
| Gradient Boosting   | Good       | -                |
| XGBoost             | Moderate   | -                |
| SVM                 | Lower      | -                |

---

### 8. Evaluation Metrics

* **ROC-AUC Curve** for both Binary and Multi-class classification
* **Confusion Matrix**
* **Classification Report**

Example ROC-AUC snippet:

```python
fpr, tpr, _ = roc_curve(y_test, y_prob)
auc = roc_auc_score(y_test, y_prob)
plt.plot(fpr, tpr, label=f'AUC = {auc:.2f}')
plt.plot([0,1],[0,1],'k--')
```

---

### 9. Model Saving

Exported the final **Logistic Regression** model and **Scaler** for future use:

```python
joblib.dump(model, 'Model.pkl')
joblib.dump(scaler, 'scaler.pkl')
```

---

## Libraries Used

```python
numpy, pandas, matplotlib, seaborn,
scikit-learn, xgboost, lightgbm, catboost,
joblib
```

---

## Insights

* Most employees fall into the **Active** and **Voluntarily Terminated** categories.
* Employee rating and department strongly influence status.
* Logistic Regression achieved the best trade-off between accuracy and interpretability.

---

##  Next Steps

* Try **SMOTE** for class imbalance handling
* Perform **Hyperparameter Tuning** (GridSearchCV)
* Deploy model via **Streamlit / Flask API**

---

## Author

**Nau Raa**
*Data Science & AI Enthusiast*
*Egypt*

---

##  If you find this useful

Don’t forget to **star**  this repository and share it with others interested in **HR Analytics & ML!**
