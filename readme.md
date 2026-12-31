# 🚢 Titanic Survival Prediction — GDGOC AI/ML Induction Task

An end-to-end Machine Learning project that predicts passenger survival on the Titanic using **Exploratory Data Analysis (EDA)**, **Logistic Regression**, and an interactive **Streamlit** web application.

---

## 📌 Project Overview
The objective of this project is to analyze passenger demographics and ticket details from the Titanic dataset, build a clean preprocessing and classification pipeline, evaluate model performance across key classification metrics, and deploy a user-friendly prediction form.

### 🌐 Live Demo

Try the interactive Titanic Survival Prediction form live on Streamlit Community Cloud:  
👉 **[Launch Titanic Survival Predictor](https://titanic-survival-prediction-task.streamlit.app/)**

### Repository Structure
```text
titanic-project/
├── titanic.csv              # Dataset
├── titanic_eda.ipynb        # Complete EDA, preprocessing, model training & evaluation
├── titanic_model.pkl        # Saved Logistic Regression model, scaler & feature columns
├── app.py                   # Streamlit web application for live predictions
├── requirements.txt         # Project dependencies
└── README.md                # Project documentation
```

---

## 🔍 Key Insights & Decisions

### 1. Exploratory Data Analysis & Feature Selection
* **Selected Features (`Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `Embarked`):**
  * **`Sex` & `Pclass`:** Strongest predictors of survival—female passengers and 1st-class travelers had substantially higher survival rates.
  * **`Fare`:** Retained alongside `Pclass` (`r = -0.55` correlation) as it captures cabin location and ticket tier differences within the same passenger class (`r = +0.26` with survival).
  * **`Age`, `SibSp`, `Parch`, `Embarked`:** Captured higher survival rates among young children, small family groups, and passengers boarding at Cherbourg (`C`).
* **Dropped Features (`Cabin`, `Name`, `Ticket`, `PassengerId`):**
  * `Cabin` was excluded due to **~77% missing values**; `Name`, `Ticket`, and `PassengerId` were excluded as high-cardinality identifiers.

### 2. Preprocessing & Model Training
* **Leakage-Free Splitting:** Performed an 80/20 stratified train-test split (`random_state=42`) *before* imputation and scaling so test statistics never leaked into training.
* **Imputation:** Filled missing `Age` values (~20%) with the training **median** (robust to skewed outliers) and missing `Embarked` entries with the **mode** (`'S'`).
* **Encoding & Scaling:** Applied One-Hot Encoding (`drop_first=True`) to `Sex` and `Embarked`, and standardized numerical features (`StandardScaler`) for optimal Logistic Regression convergence.

---

## 📊 Model Performance (Test Set)

| Metric | Score |
| :--- | :---: |
| **Accuracy** | **[0.80]** |
| **Precision** | **[0.79]** |
| **Recall** | **[0.66]** |
| **F1-Score** | **[0.72]** |

*(Detailed confusion matrix and classification report are available inside `titanic_eda.ipynb`.)*

---

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone <your-github-repo-url>
   cd titanic-project
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit prediction app:**
   ```bash
   streamlit run app.py
   ```

---

## 🛠️ Tech Stack
* **Language:** Python 3.11
* **Data Analysis & Visualization:** Pandas, NumPy, Matplotlib, Seaborn
* **Machine Learning:** Scikit-Learn, Joblib
* **Deployment:** Streamlit
