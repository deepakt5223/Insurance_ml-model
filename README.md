# 🏥 Insurance Premium Prediction

A machine learning-based application that predicts health insurance premiums based on health factors. Built with scikit-learn and deployed using Streamlit for an interactive user experience.

> **Model Performance**: Achieved **96% R² score** on test data with Random Forest Regressor

---

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Methodology](#methodology)
- [Model Performance](#model-performance)
- [Key Findings](#key-findings)
- [Future Improvements](#future-improvements)

---

## 🎯 Overview

This project aims to build a predictive model that estimates insurance premiums based on customer health profiles and demographics. The application analyzes historical insurance data to identify patterns and relationships between various factors (age, BMI, smoking status, etc.) and insurance charges.

**Key Features:**
- ✅ Comprehensive exploratory data analysis with statistical insights
- ✅ outlier handling
- ✅ Multiple model comparison and tuning
- ✅ Interactive web interface for real-time predictions

---

## 📊 Dataset

**Source**: Insurance Claims Dataset(syntetic dataset)

**Features:**
| Feature | Type | Description |
|---------|------|-------------|
| Age | Numeric | Customer age (1-80 years) |
| BMI | Numeric | Body Mass Index |
| Children | Numeric | Number of dependent children |
| Sex | Categorical | Male / Female |
| Smoker | Categorical | Yes / No |
| Region | Categorical | Northwest / Southeast / Southwest |
| Charges | Numeric | Insurance premium (Target Variable) |

**Data Insights:**
- Removing duplicates
- No missing values in dataset
- Outliers present in charges and BMI columns
- Smoking status is the strongest predictor of premium charges

---

## 📁 Project Structure

```
├── ml_project.ipynb              # Complete ML pipeline and analysis
├── app.py                        # Streamlit web application
├── random_forest_model.joblib    # Trained model (serialized)
├── columns.joblib                # Feature column names
├── star_health_logo.png          # App logo
└── README.md                     # This file
```


## 💻 Usage

### Running the Web Application

```bash
streamlit run app.py
```

### Using the Interface

1. **Input your information:**
   - Enter your age (1-80 years)
   - Specify height in feet and inches (auto-calculates BMI)
   - Enter weight in kilograms
   - Select gender
   - Indicate smoking status

2. **Get Prediction:**
   - Click "Get Premium" button
   - View your estimated insurance premium in INR

### Programmatic Usage (Python)

```python
import joblib
import pandas as pd

# Load model and features
model = joblib.load("random_forest_model.joblib")
cols = joblib.load("columns.joblib")

# Prepare input
input_data = {
    'age': 35,
    'bmi': 24.5,
    'children': 1,
    'sex_male': 1,
    'smoker_yes': 0,
    'region_northwest': 0,
    'region_southeast': 1,
    'region_southwest': 0
}

# Make prediction
input_df = pd.DataFrame([input_data])[cols]
prediction = model.predict(input_df)[0]
print(f"Predicted Premium: ₹{prediction:.2f}")
```

---

## 🔬 Methodology

### 1. **Exploratory Data Analysis**
   - Statistical summary and data profiling
   - Null value and duplicate detection
   - Distribution analysis of numerical features
   - Categorical feature value counts
   - Correlation analysis between features and target

### 2. **Data Preprocessing**
   - **Outlier Detection**: Used both Z-Score (normal distribution) and IQR (skewed distribution) methods
   - **Outlier Handling**: Applied capping technique for BMI outliers
   - **Feature Encoding**: One-hot encoding for categorical variables (sex, smoker, region)
   - **Feature Scaling**: StandardScaler normalization tested

### 3. **Model Exploration**
   Three regression models were trained and compared:

   **a) Linear Regression (Baseline)**
   - Simple and interpretable
   - Test R²: 0.95

   **b) Decision Tree Regressor**
   - Initial Test R²: 0.92
   - **Hyperparameter Tuning:**
     - max_depth: 5
     - min_samples_leaf: 5
   - After Tuning Test R²: 0.96

   **c) Random Forest Regressor** ⭐ *Selected Model*
   - Ensemble of 100 decision trees
   - Configuration:
     ```python
     RandomForestRegressor(
         n_estimators=100,
         max_depth=10,
         random_state=42,
         n_jobs=-1
     )
     ```
   - Test R²: 0.96+
   - MAE: 1524 (Approx)

### 4. **Feature Selection**
Based on statistical significance (p-values < 0.05):
- ✅ Age - Strong positive correlation with charges
- ✅ BMI - Moderate positive correlation
- ✅ Children - Weak positive correlation
- ✅ Smoker Status - Strongest predictor
- ❌ Sex - Minimal impact on charges
- ❌ Region - Minimal impact on charges


## 💡 Key Findings

### From EDA Analysis

1. **Smoking is the Dominant Factor**
   - Smokers pay ~3x more premium than non-smokers
   - Average smoker charge: ₹32,000
   - Average non-smoker charge: ₹8,500

2. **Age Impact**
   - Positive correlation with charges
   - Charges increase steadily with age
   - Steeper increase after age 45

3. **BMI Relationship**
   - Moderate positive correlation with charges
   - Most high charges occur when BMI > 26
   - Outliers prevalent in high BMI range

4. **Minimal Gender Effect**
   - No significant difference between male/female premiums
   - Both genders have similar average charges

5. **Regional Variation**
   - Slight differences across regions
   - Southeast region slightly higher premiums
   - Not a strong predictor variable

---

## 🎓 Technical Highlights

- **Data Preprocessing**: Handled outliers with statistical methods (Z-Score, IQR)
- **Feature Engineering**: One-hot encoding for categorical variables
- **Model Evaluation**: Multiple metrics (R², MAE)
- **Deployment**: Streamlit web framework for interactive predictions
- **Serialization**: Joblib for model persistence


⭐ If you found this project helpful, please star the repository!
