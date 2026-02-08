# Housing Price Predictor

Regression with XGBoost GPU acceleration and SHAP interpretability for predicting housing prices.

---

## Development Philosophy

### Test-Driven Development (TDD)
- Tests written FIRST in `tests/` directory
- RED -> GREEN -> REFACTOR cycle
- Minimum 80% code coverage

### Bayesian Hyperparameter Optimization
- Optuna for XGBoost/LightGBM tuning
- Learning rate, tree depth, regularization
- Early stopping optimization

### Hardware Optimization
- **GPU**: RTX 5090 FE - XGBoost/LightGBM GPU training (15x speedup)
- **CPU**: Intel Core Ultra 9 285K - SHAP computation, `n_jobs=-1`

---

## Project Overview

Predicting continuous values (house prices) with:
- Advanced feature selection
- Ensemble methods (XGBoost, LightGBM, Stacking)
- SHAP values for model interpretability

### Dataset
- Ames Housing Dataset (preferred over Boston for ethical reasons)
- 79 explanatory variables
- Target: SalePrice

---

## Hardware Optimization

### GPU Optimization (RTX 5090 FE)

```python
import xgboost as xgb
import lightgbm as lgb

# XGBoost with GPU
xgb_model = xgb.XGBRegressor(
    tree_method='gpu_hist',
    predictor='gpu_predictor',
    gpu_id=0,
    n_estimators=2000,
    early_stopping_rounds=50
)

# LightGBM with GPU
lgb_model = lgb.LGBMRegressor(
    device='gpu',
    gpu_platform_id=0,
    gpu_device_id=0,
    n_estimators=2000
)

# SHAP with GPU (if using TreeExplainer)
import shap
explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(X_test)  # Uses GPU internally
```

### CPU Optimization (Ultra 9 285K)

```python
# Parallel SHAP computation for large datasets
shap_values = explainer.shap_values(X_test, check_additivity=False)

# Parallel feature importance
from sklearn.inspection import permutation_importance
result = permutation_importance(model, X_test, y_test, n_jobs=-1, n_repeats=10)
```

---

## Project Structure

```
housing_price_predictor/
|-- tests/
|   |-- __init__.py
|   |-- test_data_loading.py
|   |-- test_preprocessing.py
|   |-- test_model.py
|   |-- test_evaluation.py
|   |-- test_optimization.py
|   +-- test_interpretability.py
|-- src/
|   |-- __init__.py
|   |-- data_loader.py
|   |-- preprocessing.py
|   |-- model.py
|   |-- evaluation.py
|   |-- optimization.py
|   +-- interpretability.py
|-- data/
|   |-- train.csv
|   |-- test.csv
|   |-- sample_submission.csv
|   +-- data_description.txt
|-- results/                    (gitignored)
|-- .gitignore
|-- LICENSE
|-- README.md
|-- requirements.txt
+-- main.py
```

---

## Getting Started

```bash
cd housing_price_predictor
pip install -r requirements.txt

# Run tests first (TDD!)
pytest tests/ -v

# Run the project
python main.py
```

---

## Expected Results

| Metric | Target |
|--------|--------|
| RMSE | < $25,000 |
| R-squared | > 0.90 |
| MAE | < $15,000 |
| Test coverage | > 80% |

---

## Skills Demonstrated

- Regression modeling
- XGBoost/LightGBM with GPU
- SHAP interpretability
- Feature engineering
- Ensemble methods
- Bayesian optimization

---

## Overfitting Prevention

### Required Tests
- Train/test RMSE gap < 15%
- Cross-validation variance < 10%
- Learning curve convergence analysis
- SHAP value consistency across folds

### Key Checks
```python
# Train/test gap check for regression
train_rmse = np.sqrt(mean_squared_error(y_train, model.predict(X_train)))
test_rmse = np.sqrt(mean_squared_error(y_test, model.predict(X_test)))
gap = (test_rmse - train_rmse) / train_rmse
assert gap < 0.15, f"Overfitting: train_rmse=${train_rmse:,.0f}, test_rmse=${test_rmse:,.0f}"

# CV stability check
cv_scores = cross_val_score(model, X, y, cv=5, scoring='neg_root_mean_squared_error')
assert cv_scores.std() < 5000, f"High variance: std=${cv_scores.std():,.0f}"

# XGBoost/LightGBM early stopping
model = xgb.XGBRegressor(
    n_estimators=2000,
    early_stopping_rounds=50,
    tree_method='gpu_hist'
)
```

### Why SHAP Helps Detect Overfitting
- Unstable feature importances across folds = overfitting
- Extremely high importance on one feature = potential leakage
- SHAP values should be consistent between train and test

---

## Status: COMPLETE
- 141 tests passing

## Author
Logan - AI/ML Engineer
