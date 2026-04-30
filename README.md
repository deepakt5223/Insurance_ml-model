# Health Insurance Charges Prediction Model

A machine learning project that predicts health insurance charges using regression analysis. The model analyzes customer demographics and health information to estimate insurance premium costs.

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Model Performance](#model-performance)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Key Findings](#key-findings)
- [Requirements](#requirements)
- [Results](#results)
- [Future Improvements](#future-improvements)
- [Contributing](#contributing)
- [License](#license)

## 🎯 Project Overview

This project implements a machine learning pipeline to predict health insurance charges based on customer-related features. The solution employs multiple regression algorithms and identifies **Random Forest** as the optimal model for accurate and stable predictions.

**Key Achievements:**
- Test R² Score: **0.9623** (96.23% accuracy)
- Mean Absolute Error: **$1,584.96**
- Smoking status identified as the primary cost driver (88.36% feature importance)

## 📌 Problem Statement

Insurance companies face critical challenges in determining appropriate premium amounts due to:
- Varying risk factors among customers
- Complex relationships between features and insurance costs
- Need for accurate pricing to avoid financial losses
- Market competitiveness requirements

This model addresses these challenges by providing data-driven insurance charge predictions.

## 📊 Dataset

**Dataset Size:** 151,338 records × 7 features

**Features:**

| Feature | Description | Type |
|---------|-------------|------|
| `age` | Age of the primary beneficiary | Integer |
| `sex` | Gender (male/female) | Categorical |
| `bmi` | Body Mass Index | Float |
| `children` | Number of children/dependents | Integer |
| `smoker` | Smoking status (yes/no) | Categorical |
| `region` | US region (northeast, southeast, northwest, southwest) | Categorical |
| `charges` | Individual medical costs (Target Variable) | Float |

**Dataset Source:** Insurance dataset containing customer demographics and health information

## 🔧 Methodology

### 1. Data Preprocessing
- Data cleaning and handling missing values
- Exploratory Data Analysis (EDA)
- Statistical analysis of feature distributions

### 2. Feature Engineering
- Categorical variable encoding
- Feature scaling and normalization
- Train-test split (80-20)

### 3. Model Development
Three regression models were trained and compared:
- **Linear Regression** - Baseline model
- **Decision Tree Regressor** - Non-linear approach
- **Random Forest Regressor** - Ensemble method (Final Model)

### 4. Model Evaluation
- R² Score (coefficient of determination)
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Cross-validation analysis

## 📈 Model Performance

### Final Model: Random Forest Regressor

```
Parameters:
- n_estimators: 100
- max_depth: 10
- random_state: 42
- n_jobs: -1 (parallel processing)
```

### Results:

| Metric | Value |
|--------|-------|
| Train R² Score | 0.9646 |
| Test R² Score | **0.9623** |
| Mean Absolute Error (MAE) | $1,584.96 |

### Feature Importance:

| Feature | Importance | % |
|---------|-----------|---|
| Smoking Status | 0.8836 | **88.36%** |
| Age | 0.0926 | 9.26% |
| BMI | 0.0226 | 2.26% |
| Children | 0.0008 | 0.08% |
| Region (Southeast) | 0.0001 | 0.01% |
| Sex (Male) | 0.0001 | 0.01% |
| Region (Northwest) | 0.0001 | 0.01% |
| Region (Southwest) | 0.0001 | 0.01% |

**Key Insight:** Smoking status is the dominant predictor of insurance charges, accounting for 88.36% of the model's decision-making process.

## 💻 Installation

### Prerequisites
- Python 3.7 or higher
- pip package manager

### Setup

1. **Clone the repository:**
```bash
git clone https://github.com/yourusername/health-insurance-charges-prediction.git
cd health-insurance-charges-prediction
```

2. **Create a virtual environment (recommended):**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

## 🚀 Usage

### Running the Jupyter Notebook

```bash
jupyter notebook ml_project.ipynb
```

### Making Predictions

```python
import joblib
import pandas as pd

# Load the trained model and feature columns
model = joblib.load('random_forest_model.joblib')
columns = joblib.load('columns.joblib')

# Prepare your data
data = pd.DataFrame({
    'age': [35],
    'sex': ['male'],
    'bmi': [25.5],
    'children': [2],
    'smoker': ['no'],
    'region': ['northeast']
})

# Encode categorical variables (same encoding as training)
# Make predictions
prediction = model.predict(data)
print(f"Predicted Insurance Charge: ${prediction[0]:,.2f}")
```

## 📁 Project Structure

```
health-insurance-charges-prediction/
│
├── ml_project.ipynb                 # Main Jupyter notebook with full analysis
├── insurance_data.csv               # Dataset (151,338 records)
├── random_forest_model.joblib       # Trained model
├── columns.joblib                   # Feature columns for predictions
├── requirements.txt                 # Python dependencies
└── README.md                        # This file
```

## 🔍 Key Findings

1. **Smoking Status Dominates:** Smokers pay significantly higher premiums, with smoking status being the most important predictor (88.36% feature importance).

2. **Age is Secondary Factor:** Age is the second most important feature (9.26%), showing a positive correlation with insurance charges.

3. **BMI Impact:** BMI contributes 2.26% to predictions, indicating moderate influence on insurance costs.

4. **Geographic Variation:** Region has minimal impact on predictions (<0.1% combined importance).

5. **Gender Neutrality:** Gender has negligible predictive power (<0.01%).

6. **Dependent Coverage:** Number of children shows minimal correlation with charges (0.08%).

## 📋 Requirements

All required packages are listed in `requirements.txt`:

```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=0.24.0
matplotlib>=3.4.0
seaborn>=0.11.0
joblib>=1.0.0
jupyter>=1.0.0
```

Install with:
```bash
pip install -r requirements.txt
```

## ✅ Results Summary

### Model Comparison

| Model | Test R² | MAE | Generalization |
|-------|---------|-----|-----------------|
| Linear Regression | 0.790 | Higher | Good |
| Decision Tree | 0.960 | $1,600 | Very Good |
| **Random Forest** | **0.9623** | **$1,585** | **Excellent** |

**Why Random Forest?**
- Highest R² score (0.9623)
- Best generalization to unseen data
- Reduced overfitting compared to Decision Tree
- Ensemble approach provides stability
- Interpretable feature importance

## 🚀 Future Improvements

1. **Hyperparameter Tuning**
   - Use GridSearchCV for optimal parameters
   - Implement RandomizedSearchCV for faster optimization

2. **Advanced Models**
   - Gradient Boosting (XGBoost, LightGBM)
   - Neural Networks (Deep Learning)
   - SVR (Support Vector Regression)

3. **Feature Engineering**
   - Create interaction features
   - Polynomial features
   - Domain-specific feature creation

4. **Data Enhancement**
   - Collect additional features (medical history, lifestyle factors)
   - Improve class balance if needed

5. **Model Deployment**
   - REST API using Flask/FastAPI
   - Web interface for predictions
   - Production-ready containerization (Docker)

6. **Explainability**
   - SHAP values for feature importance
   - LIME for individual prediction explanations
   - PDP (Partial Dependence Plots)

## 🤝 Contributing

Contributions are welcome! Please feel free to:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## 👤 Author

**Your Name**
- GitHub: [@yourusername](https://github.com/yourusername)
- Email: your.email@example.com

## 📞 Support

For questions or issues, please:
- Open an issue on GitHub
- Contact via email
- Check existing documentation

## 🙏 Acknowledgments

- Dataset source: Insurance industry data
- Scikit-learn documentation and tutorials
- ML community for best practices and insights

---

**Last Updated:** 2024
**Project Status:** Complete ✅
