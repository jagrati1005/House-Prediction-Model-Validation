# House-Prediction-Model-Validation
# 🤖Model Validation, Overfitting Control & Hyperparameter Tuning

---

## 📌 Project Overview
This project focuses on enhancing the **House Price Prediction System** (California Housing Dataset) by addressing overfitting, applying K-Fold Cross-Validation, and executing hyperparameter tuning using `GridSearchCV`. 

The core goal is to transition from a model that simply memorizes training data to an optimized, well-regularized Decision Tree Regressor that generalizes effectively to unseen test data.

---

## 🎯 Key Objectives
1. **Detect Overfitting:** Train an unconstrained Decision Tree Regressor to demonstrate the gap between training and testing performance.
2. **Implement Cross-Validation:** Evaluate baseline stability using 5-Fold Cross-Validation (`cross_val_score`).
3. **Hyperparameter Tuning:** Use `GridSearchCV` to optimize tree depth (`max_depth`) and node split thresholds (`min_samples_split`).
4. **Benchmark Models:** Compare performance against baseline models (**Linear Regression** & **Ridge Regression**).
5. **Model Selection & Export:** Justify the final model based on evaluation metrics ($RMSE$ & $R^2$) and persist the model using `joblib`.

---

## 🛠️ Tech Stack & Libraries
* **Python 3.x**
* **Data Handling:** `pandas`, `numpy`
* **Machine Learning:** `scikit-learn` (`LinearRegression`, `Ridge`, `DecisionTreeRegressor`, `StandardScaler`, `GridSearchCV`, `cross_val_score`)
* **Visualization:** `matplotlib`
* **Model Persistence:** `joblib`

---

## 📊 Performance & Model Comparison

| Model | Train RMSE | Test RMSE | Test R² Score |
| :--- | :---: | :---: | :---: |
| **Linear Regression** | — | `0.7514` | `0.5871` |
| **Ridge Regression** | — | `0.7514` | `0.5872` |
| **Untuned Decision Tree** | `0.0000` | `0.7502` | `0.5885` |
| **Tuned Decision Tree (Best)** | `0.4869` | **`0.6532`** | **`0.6880`** |

### 🔍 Key Findings:
* **Untuned Decision Tree:** Reached a Train $RMSE$ of `0.0000` but a Test $RMSE$ of `0.7502`. This massive gap is a textbook example of **overfitting** (memorization vs. generalization).
* **GridSearchCV Tuning Results:** 
  * Best Parameters: `{'max_depth': 10, 'min_samples_split': 10}`
  * Best Cross-Validation $RMSE$: `0.6349`
* **Final Model Impact:** Limiting tree depth reduced the Train-Test gap significantly while boosting the overall $R^2$ score to **0.6880** and dropping Test $RMSE$ to **0.6532**.

---

## 💡 Model Justification & Trade-offs
* **Overfitting Control:** Constraining `max_depth` and raising `min_samples_split` forced the tree to stop splitting on fine-grained noise, ensuring better generalization.
* **Why Decision Tree over Linear/Ridge?** Linear and Ridge Regression are simpler and highly interpretable, but they underfit non-linear relationships in housing data ($R^2 \approx 0.587$). The tuned Decision Tree captures non-linear features effectively, delivering higher predictive accuracy ($R^2 \approx 0.688$) with minimal added complexity.

---

## 🚀 How to Run locally

### 1. Clone the repository
```bash
git clone [https://github.com/your-username/your-repository-name.git](https://github.com/your-username/your-repository-name.git)
cd your-repository-name
