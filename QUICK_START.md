# QUICK START GUIDE - STEP BY STEP

## 🚀 OPTION 1: RUN EVERYTHING IN ONE COMMAND (Recommended)

```bash
python run_pipeline.py
```

**What it does:**
- Loads raw data (7,043 customers)
- Cleans and encodes all features
- Splits into train/test (80/20)
- Scales features with StandardScaler
- Trains 6 different models
- Evaluates with cross-validation (5-fold)
- Generates visualizations
- Runs unit tests (21 tests)
- **Total time: ~70 seconds**

---

## 📋 OPTION 2: RUN STEP-BY-STEP

### Step 1️⃣: Setup (Do this once)
```bash
# Create virtual environment
python -m venv .venv

# Activate it
.venv\Scripts\activate  # Windows
# or
source .venv/bin/activate  # Mac/Linux

# Install dependencies
pip install -r requirements.txt
```

### Step 2️⃣: Data Preprocessing
```bash
python src/preprocess.py
```
✅ Creates:
- `data/processed/X_train_scaled.csv` (5,634 samples)
- `data/processed/X_test_scaled.csv` (1,409 samples)  
- `data/processed/y_train.csv`
- `data/processed/y_test.csv`
- `artifacts/scaler.pkl`

### Step 3️⃣: Train Models
```bash
python src/train.py
```
✅ Creates:
- `artifacts/best_model.pkl` (Best model)
- `artifacts/best_model_metadata.pkl` (Model info)
- Training output with 6 model comparisons
- MLflow experiment logs

### Step 4️⃣: Evaluate Model
```bash
python src/evaluate.py
```
✅ Creates:
- `reports/confusion_matrix.png`
- `reports/roc_curve.png`
- `reports/precision_recall_curve.png`
- `reports/feature_importance.png`
- Detailed classification metrics
- Cross-validation analysis

### Step 5️⃣: Run Tests
```bash
pytest tests/tests.py -v
```
✅ Runs 21 unit tests
✅ All should pass (PASSED 21/21)

### Step 6️⃣: View Experiment Tracking
```bash
mlflow ui
```
Visit: http://localhost:5000
✅ See all 6 models with metrics

---

## 📊 EXPECTED OUTPUT

### After `python run_pipeline.py`:

```
████████████████████████████████████████████████████████████████████████████████
█                 TELCO CUSTOMER CHURN PREDICTION - COMPLETE ML PIPELINE       █
████████████████████████████████████████████████████████████████████████████████

STEP 1-8: DATA PREPROCESSING PIPELINE
================================================================================
[1] Loading raw data...
    ✓ Loaded 7043 rows × 21 columns

[2-5] Cleaning & standardizing data...
    ✓ Cleaned data

[6] Encoding categorical features...
    ✓ Encoded data: (7043, 23)

[7-8] Splitting data (80/20) and scaling features...
    ✓ Training: 5634 samples
    ✓ Test: 1409 samples

STEP 9-13: MODEL TRAINING & EVALUATION
================================================================================
[9] Training 6 models with hyperparameter tuning...

Best Model: Logistic Regression - Default
Best Test AUC-ROC: 0.8426

[10-13] Model comparison...
                          Model AUC-ROC     F1 Precision Recall
  Logistic Regression - Default  0.8426 0.5962    0.6498 0.5508
  Logistic Regression - L2 Strong  0.8417 0.5971    0.6519 0.5508
  Random Forest - 100 Trees  0.8422 0.6276    0.5583 0.7166
  ...

✅ SUMMARY:
  Preprocessing: ✓ SUCCESS
  Model Training: ✓ SUCCESS
  Evaluation: ✓ SUCCESS
  Unit Tests: ✓ SUCCESS (21/21 PASSED)

📊 OUTPUTS:
  Data: data/processed/
  Models: artifacts/
  Reports: reports/
```

---

## 📁 FILE LOCATIONS

After running the pipeline, you'll have:

```
data/processed/
├── X_train_scaled.csv       ← Training features
├── X_test_scaled.csv        ← Test features
├── y_train.csv              ← Training labels
├── y_test.csv               ← Test labels
└── telco_churn_clean.csv    ← Full processed data

artifacts/
├── best_model.pkl           ← Your trained model (80 KB)
├── best_model_metadata.pkl  ← Model info
└── scaler.pkl               ← Feature scaler

reports/
├── confusion_matrix.png     ← Confusion matrix plot
├── roc_curve.png            ← ROC curve (AUC=0.8426)
├── precision_recall_curve.png
└── feature_importance.png   ← Top features
```

---

## 🎯 MODEL PERFORMANCE

**Best Model Results:**

| Metric | Score |
|--------|-------|
| 🎯 AUC-ROC | **84.26%** |
| ✅ Accuracy | 80.20% |
| 🎯 Precision | 64.98% |
| 🎯 Recall | 55.08% |
| 📊 F1 Score | 59.62% |

---

## 💻 MAKING PREDICTIONS

### Single Customer Prediction

```python
from src.model import predict_single_customer

# Define customer
customer = {
    'gender': 'Male',
    'SeniorCitizen': 0,
    'Partner': 'Yes',
    'tenure': 12,
    'MonthlyCharges': 65.5,
    'TotalCharges': '786',
    # ... include all features from training
}

# Get prediction
result = predict_single_customer(customer)

# Results
print(f"Prediction: {result['churn_label']}")  # Yes or No
print(f"Probability: {result['churn_probability']:.2%}")  # 0-100%
print(f"Confidence: {result['confidence']:.2%}")  # Model confidence
```

### Batch Predictions

```python
from src.model import batch_predict
import pandas as pd

# Load new customers
customers = pd.read_csv('new_customers.csv')

# Get predictions for all
predictions = batch_predict(customers)

# Save results
predictions.to_csv('predictions.csv', index=False)

# Print summary
from src.model import print_prediction_summary
print_prediction_summary(predictions)
```

---

## 📚 FEATURES IN THE MODEL

The model uses these 21 features:

**Numeric:**
- tenure (how long customer with company)
- MonthlyCharges (monthly bill)
- TotalCharges (total paid)

**Binary (Yes/No → 1/0):**
- Partner, Dependents, PhoneService, MultipleLines
- OnlineSecurity, OnlineBackup, DeviceProtection
- TechSupport, StreamingTV, StreamingMovies
- PaperlessBilling

**Categorical Encoded:**
- gender (Male/Female → 1/0)
- SeniorCitizen (0 or 1)
- Contract (1=Month-to-month, 2=One year, 3=Two year)
- InternetService_Fiber_optic, InternetService_No (one-hot)
- PaymentMethod_Credit_card, PaymentMethod_Electronic_check, PaymentMethod_Mailed_check (one-hot)

---

## 🔍 UNDERSTANDING THE OUTPUT

### Confusion Matrix (from `evaluate.py`)
```
                 Predicted No  Predicted Yes
Actual No        924 (TN)     111 (FP)
Actual Yes       168 (FN)     206 (TP)

- True Negatives (TN): 924 ✓ Correctly predicted no churn
- True Positives (TP): 206 ✓ Correctly predicted churn
- False Positives (FP): 111 ✗ Wrongly predicted churn
- False Negatives (FN): 168 ✗ Missed churn cases
```

### Feature Importance (Top 5)
1. **tenure** (1.247) - Strong negative indicator (longer = less churn)
2. **Internet Service - Fiber optic** (1.008) - High churn risk
3. **Internet Service - No** (0.999) - Low churn risk
4. **Contract Type** (0.579) - Month-to-month = high risk
5. **Total Charges** (0.523) - High value customers = low risk

---

## 🛠️ TROUBLESHOOTING

### Error: "ModuleNotFoundError: No module named 'src'"
**Solution:** Make sure you're in the project directory:
```bash
cd "Telco customer churn prediction dataset"
```

### Error: "FileNotFoundError: raw data not found"
**Solution:** Check data/raw/ has the CSV file with exact name:
```
data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

### Error: "need at least one array to stack"
**Solution:** Run preprocessing first:
```bash
python src/preprocess.py
```

### Plots not appearing/saving
**Solution:** The `reports/` directory is auto-created, verify it exists:
```bash
mkdir reports
```

---

## ⏱️ TYPICAL EXECUTION TIME

| Step | Time |
|------|------|
| Preprocessing (steps 1-8) | ~5 seconds |
| Model Training (steps 9) | ~40 seconds |
| Evaluation (steps 10-13) | ~15 seconds |
| Unit Tests | ~3 seconds |
| **Total** | **~70 seconds** |

---

## 📖 MORE INFORMATION

- **Complete Documentation:** See `README.md`
- **Project Summary:** See `PROJECT_SUMMARY.md`
- **Code Comments:** Check each `.py` file (heavily commented)
- **Jupyter Notebooks:** See `notebooks/` for interactive exploration
- **Example Predictions:** Run `python src/model.py`

---

## ✅ VERIFICATION

After running `run_pipeline.py`, check:

- [ ] `data/processed/X_train_scaled.csv` exists
- [ ] `data/processed/X_test_scaled.csv` exists
- [ ] `artifacts/best_model.pkl` exists (80 KB)
- [ ] `reports/confusion_matrix.png` exists
- [ ] `reports/roc_curve.png` exists
- [ ] All tests in output show "PASSED"

If all ✅, **YOUR PROJECT IS READY TO USE!**

---

**Happy Predicting! 🎯**
