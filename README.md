# Telco Customer Churn Prediction - Complete ML Pipeline

A production-ready machine learning pipeline for predicting customer churn in telecom industry. This project covers the entire ML lifecycle from data loading to model deployment.

---

## 📋 Project Overview

**Problem**: Predict which customers are likely to churn (leave the service)

**Dataset**: Telco Customer Churn Dataset (7,043 customers, 20 features)

**Target**: Binary classification (Churn: Yes/No)

**Best Model**: Logistic Regression with 84.26% AUC-ROC score

---

## 🏗️ Project Structure

```
telco_churn_prediction/
│
├── data/
│   ├── raw/
│   │   └── WA_Fn-UseC_-Telco-Customer-Churn.csv  (Original dataset)
│   └── processed/
│       ├── X_train_scaled.csv        (Training features)
│       ├── X_test_scaled.csv         (Test features)
│       ├── y_train.csv               (Training target)
│       ├── y_test.csv                (Test target)
│       └── telco_churn_clean.csv     (Full processed dataset)
│
├── notebooks/
│   ├── eda.ipynb                     (Exploratory Data Analysis)
│   ├── feature_engineering.ipynb     (Feature Engineering)
│   └── model_experiments.ipynb       (Model Experimentation)
│
├── src/
│   ├── __init__.py                   (Package marker)
│   ├── preprocess.py                 (Data preprocessing pipeline)
│   ├── train.py                      (Model training with CV)
│   ├── evaluate.py                   (Model evaluation & analysis)
│   └── model.py                      (Inference utilities)
│
├── artifacts/
│   ├── best_model.pkl                (Trained model)
│   ├── best_model_metadata.pkl       (Model metadata)
│   └── scaler.pkl                    (Feature scaler)
│
├── reports/
│   ├── confusion_matrix.png          (Confusion matrix plot)
│   ├── roc_curve.png                 (ROC-AUC curve)
│   ├── precision_recall_curve.png    (PR curve)
│   └── feature_importance.png        (Feature importance plot)
│
├── tests/
│   ├── __init__.py
│   └── tests.py                      (Unit tests for preprocessing)
│
├── conftest.py                       (Pytest configuration)
├── requirements.txt                  (Python dependencies)
└── README.md                         (This file)
```

---

## 📊 Pipeline Stages (13 Steps)

### 1. **Problem Definition** ✅
- Predict customer churn for telecom company
- Binary classification problem (Yes/No)
- Goal: Identify at-risk customers for retention campaigns

### 2. **Data Loading** ✅
- Source: `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`
- 7,043 rows × 20 features
- Function: `preprocess.load_raw()`

### 3. **Data Inspection** ✅
- See `notebooks/eda.ipynb` for complete analysis
- Data types, missing values, distributions
- Bivariate analysis with target variable

### 4. **Data Cleaning** ✅
- Handle missing values in `TotalCharges` (11 rows → filled with 0)
- Drop identifier column (`customerID`)
- Remove duplicate rows (if any)
- Function: `preprocess.clean_data()`

### 5. **Category Standardization** ✅
- Standardize "No internet service" → "No"
- Standardize "No phone service" → "No"
- Consistent feature encoding
- Function: `preprocess.clean_data()`

### 6. **Encoding** ✅
- **Churn** (target): No=0, Yes=1
- **Binary columns** (11): Yes/No → 0/1
- **Gender**: Male/Female → 1/0 (label encoding)
- **Contract**: Month-to-month/One year/Two year → 1/2/3 (ordinal)
- **InternetService & PaymentMethod**: One-hot encoding (5 dummy variables)
- Function: `preprocess.encode_features()`

### 7. **Train-Test Split** ✅
- **Stratified split** (80/20)
- Training set: 5,634 samples
- Test set: 1,409 samples
- Preserves class distribution
- Function: `preprocess.split_scale()`

### 8. **Feature Scaling** ✅
- **StandardScaler** (zero mean, unit variance)
- Fit on training data only
- Applied to both train and test
- Numeric columns only
- Function: `preprocess.split_scale()`

### 9. **Model Training** ✅
- **6 model configurations**:
  - Logistic Regression (default)
  - Logistic Regression (L2 regularization)
  - Random Forest (100 trees)
  - Random Forest (200 trees, tuned)
  - XGBoost (default)
  - XGBoost (tuned)
- Cross-validation for each model
- MLflow experiment tracking
- Function: `train.run_training_experiments()`

### 10. **Evaluation** ✅
- **Test metrics**: Accuracy, Precision, Recall, F1, AUC-ROC
- **Confusion matrix**: TP, TN, FP, FN
- **Classification report**: Per-class metrics
- Function: `evaluate.print_classification_report()`

### 11. **Cross-Validation** ✅
- **5-fold stratified CV**
- Scores for: Accuracy, Precision, Recall, F1, AUC-ROC
- Mean ± Std Dev for each metric
- Reduces overfitting risk
- Function: `train.compute_cv_scores()`, `evaluate.perform_cross_validation()`

### 12. **Feature Importance** ✅
- **Logistic Regression**: Absolute coefficients
- **Top features**:
  1. Tenure (1.247)
  2. Internet Service - Fiber optic (1.008)
  3. Internet Service - No (0.999)
  4. Contract (0.579)
  5. Total Charges (0.523)
- Function: `evaluate.extract_feature_importance()`

### 13. **Model Comparison** ✅
- Compare all 6 models side-by-side
- Metrics: AUC-ROC, F1, Precision, Recall
- Visualizations in reports directory
- Function: `evaluate.plot_model_comparison()`

---

## 🚀 Quick Start Guide

### Prerequisites
- Python 3.8+
- pip or conda
- Virtual environment recommended

### Installation

**1. Clone/Download the project**
```bash
cd "Telco customer churn prediction dataset"
```

**2. Create virtual environment**
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
source .venv/bin/activate  # Mac/Linux
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Verify installation**
```bash
python -c "import pandas, sklearn, xgboost, mlflow; print('All packages installed!')"
```

---

## 📈 Running the Complete Pipeline

### Option A: Run All Steps Sequentially

**Step 1: Data Preprocessing**
```bash
python src/preprocess.py
```
Outputs:
- `data/processed/X_train_scaled.csv`
- `data/processed/X_test_scaled.csv`
- `data/processed/y_train.csv`
- `data/processed/y_test.csv`
- `artifacts/scaler.pkl`

**Step 2: Model Training (with Cross-Validation)**
```bash
python src/train.py
```
Outputs:
- 6 trained models logged to MLflow
- `artifacts/best_model.pkl` (Best model)
- `artifacts/best_model_metadata.pkl` (Model info)
- Console output: Performance summary

**Step 3: Model Evaluation**
```bash
python src/evaluate.py
```
Outputs:
- Detailed classification metrics
- `reports/confusion_matrix.png`
- `reports/roc_curve.png`
- `reports/precision_recall_curve.png`
- `reports/feature_importance.png`
- Cross-validation analysis

**Step 4: Run Unit Tests**
```bash
pytest tests/tests.py -v
```
Outputs:
- Test results (21 tests)
- Coverage report

---

## 🔬 Model Performance Summary

**Best Model: Logistic Regression - Default**

| Metric | Test Set | Cross-Validation |
|--------|----------|------------------|
| Accuracy | 80.20% | 80.30% ± 1.21% |
| Precision | 64.98% | 65.49% ± 2.78% |
| Recall | 55.08% | 54.52% ± 4.06% |
| F1 Score | 59.62% | 59.43% ± 2.99% |
| AUC-ROC | **84.26%** | **84.63% ± 1.24%** |

**Confusion Matrix (Test Set)**
- True Negatives: 924 (customers correctly identified as retained)
- True Positives: 206 (customers correctly identified as churned)
- False Positives: 111 (false alarms)
- False Negatives: 168 (missed churn cases)

---

## 📌 Key Insights

### Top Predictive Features
1. **Tenure** (1.247): Longer tenure = lower churn risk
2. **Internet Service Type** (1.008): Fiber optic users more likely to churn
3. **Contract Type** (0.579): Month-to-month contracts = higher risk
4. **Total Charges** (0.523): Higher lifetime value = lower churn
5. **Payment Method** (0.381): Electronic check = higher risk

### Model Characteristics
- **Logistic Regression won** despite simpler models typically underperforming
- Cross-validation scores match test scores (no overfitting)
- Model generalizes well to unseen data
- High AUC-ROC (0.8426) indicates good discrimination

---

## 💡 Using the Model for Predictions

### Single Customer Prediction
```python
from src.model import predict_single_customer

customer = {
    'gender': 'Male',
    'SeniorCitizen': 0,
    'Partner': 'Yes',
    'tenure': 12,
    'MonthlyCharges': 65.5,
    'TotalCharges': '786',
    # ... other features
}

result = predict_single_customer(customer)
print(f"Churn Prediction: {result['churn_label']}")
print(f"Probability: {result['churn_probability']:.4f}")
```

### Batch Predictions
```python
from src.model import batch_predict
import pandas as pd

new_customers = pd.read_csv('new_customers.csv')
predictions = batch_predict(new_customers)
predictions.to_csv('predictions.csv', index=False)
```

---

## 🧪 Testing

Run unit tests for preprocessing module:
```bash
pytest tests/tests.py -v
```

Tests cover:
- Data cleaning (6 tests)
- Feature encoding (6 tests)
- Train-test split & scaling (5 tests)
- Integration pipeline (2 tests)
- File I/O (2 tests)

---

## 📂 Generated Artifacts

**Models:**
- `artifacts/best_model.pkl` - Trained model (80 KB)
- `artifacts/best_model_metadata.pkl` - Model info (1 KB)
- `artifacts/scaler.pkl` - Feature scaler (5 KB)

**Visualizations:**
- `reports/confusion_matrix.png` - 8x6" heatmap
- `reports/roc_curve.png` - ROC curve with AUC
- `reports/precision_recall_curve.png` - PR curve
- `reports/feature_importance.png` - Top 15 features

**Data:**
- `data/processed/X_train_scaled.csv` - 5,634 × 21
- `data/processed/X_test_scaled.csv` - 1,409 × 21
- `data/processed/y_train.csv` - 5,634 target labels
- `data/processed/y_test.csv` - 1,409 target labels

---

## 🔍 Troubleshooting

### Import Error: "ModuleNotFoundError: No module named 'src'"
**Solution**: Make sure you're running from project root directory and `conftest.py` exists

### Error: "need at least one array to stack"
**Solution**: Ensure y_train and y_test are loaded correctly (not empty)

### plots not showing/saving
**Solution**: Make sure `reports/` directory exists; script creates it automatically

### Low model performance
**Solution**: Review EDA notebook for data quality issues or class imbalance

---

## 📚 File Descriptions

### Data Files
- **preprocess.py**: Loading, cleaning, encoding, scaling, splitting
- **Data input**: `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **Data output**: Processed CSVs in `data/processed/`

### Model Files
- **train.py**: Training 6 models with cross-validation and hyperparameter tuning
- **evaluate.py**: Comprehensive evaluation with metrics, curves, importances
- **model.py**: Inference utilities for single/batch predictions

### Testing
- **tests.py**: 21 unit tests covering all preprocessing functions
- **conftest.py**: Pytest configuration

---

## 📊 Project Metrics

| Metric | Value |
|--------|-------|
| Total Samples | 7,043 |
| Training Samples | 5,634 (80%) |
| Test Samples | 1,409 (20%) |
| Features (numeric) | 21 |
| Target Classes | 2 (binary) |
| Class Distribution | 73.5% Retained, 26.5% Churned |
| Best AUC-ROC | 0.8426 |
| Training Time | ~5 seconds |
| Cross-Validation Folds | 5 |

---

## 🎯 Next Steps / Future Improvements

1. **Hyperparameter Optimization**
   - Grid search or Bayesian optimization
   - Deeper tuning of XGBoost parameters

2. **Ensemble Methods**
   - Stacking models
   - Voting classifier

3. **Advanced Techniques**
   - SHAP for local explanations
   - Partial dependence plots

4. **Production Deployment**
   - FastAPI endpoint for real-time predictions
   - Docker containerization
   - CI/CD pipeline

5. **Monitoring**
   - Data drift detection
   - Model performance tracking
   - Retraining schedule

---

## 📝 Documentation Standards

### Code Comments
- Every function has docstring with purpose, args, returns
- Complex logic has inline comments explaining "why"
- Type hints on all function signatures

### Naming Conventions
- Variables: `snake_case` (e.g., `customer_data`)
- Classes: `PascalCase` (e.g., `CustomerPreprocessor`)
- Constants: `UPPER_CASE` (e.g., `MAX_ITER`)
- Functions: `verb_noun` (e.g., `load_raw`, `train_model`)

### Code Organization
- Related functions grouped into sections
- Section headers with `# ============` dividers
- Imports organized: stdlib → third-party → local

---

## 📄 License & Attribution

Dataset: [Kaggle - Telco Customer Churn](https://www.kaggle.com/blastchar/telco-customer-churn)

---

## ✅ Verification Checklist

Before considering project complete, verify:

- [ ] All 13 pipeline steps implemented and tested
- [ ] All 21 unit tests passing
- [ ] Model trained and saved to artifacts/
- [ ] Evaluation plots generated in reports/
- [ ] Cross-validation scores computed and displayed
- [ ] Feature importance extracted and visualized
- [ ] Model comparison showing all 6 models
- [ ] README complete with all sections
- [ ] Code follows documentation standards
- [ ] Predictions working for single and batch cases

---

## 🤝 Contributing

To extend this project:

1. Create new branch for your feature
2. Add tests for new functionality
3. Update documentation
4. Run full pipeline to verify
5. Submit with clear explanation

---

## 📞 Support

For issues or questions:
1. Check the Troubleshooting section
2. Review notebook comments
3. Check function docstrings
4. Examine test cases for usage examples

---

**Project Status**: ✅ **COMPLETE** - All 13 pipeline stages implemented and tested

**Last Updated**: March 6, 2026

**Version**: 1.0.0
