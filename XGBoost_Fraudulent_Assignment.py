import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    precision_recall_curve,
    auc as sk_auc
)
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
import optuna

# ────────────────────────────────────────────────
# Load the already cleaned dataset
# ────────────────────────────────────────────────
print("Loading cleaned dataset...")
cleaned_path = "C:/Users/harsh/Downloads/cleaned_Fraud.csv"
df = pd.read_csv(cleaned_path, low_memory=False)
print("Loaded shape:", df.shape)
print("Columns:", df.columns.tolist())
print("Fraud rate:", df['isFraud'].mean().round(6))

# ────────────────────────────────────────────────
# Time-based split (train early, test later)
# ────────────────────────────────────────────────
train = df[df['step'] <= 500]
test  = df[df['step'] > 500]

X_train = train.drop('isFraud', axis=1)
y_train = train['isFraud']
X_test  = test.drop('isFraud', axis=1)
y_test  = test['isFraud']

print("\nTrain shape:", X_train.shape, "| Test shape:", X_test.shape)
print("Fraud rate train:", y_train.mean().round(6), "| Test:", y_test.mean().round(6))

# ────────────────────────────────────────────────
# Scale numerical columns
# ────────────────────────────────────────────────
num_cols = [
    col for col in X_train.columns
    if col not in ['isFraud', 'isFlaggedFraud'] and X_train[col].dtype in ['float64', 'float32', 'int64', 'int32']
]

scaler = StandardScaler()
X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test[num_cols]  = scaler.transform(X_test[num_cols])

print(f"Scaled {len(num_cols)} numerical columns")

# ────────────────────────────────────────────────
# Imbalance ratio
# ────────────────────────────────────────────────
fraud_ratio = y_train.value_counts()
scale_pos_weight = fraud_ratio[0] / fraud_ratio[1] if fraud_ratio[1] > 0 else 1
print("Scale pos weight:", round(scale_pos_weight, 2))

# ────────────────────────────────────────────────
# Optuna hyperparameter tuning (20 trials on CPU)
# ────────────────────────────────────────────────
def objective(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 500),
        'max_depth': trial.suggest_int('max_depth', 3, 8),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'scale_pos_weight': scale_pos_weight,
        'objective': 'binary:logistic',
        'eval_metric': 'aucpr',
        'random_state': 42,
        'tree_method': 'hist'  # CPU mode
    }

    model = xgb.XGBClassifier(**params)

    pipeline = Pipeline([
        ('smote', SMOTE(random_state=42)),
        ('xgb', model)
    ])

    tscv = TimeSeriesSplit(n_splits=3)
    scores = cross_val_score(pipeline, X_train, y_train, cv=tscv, scoring='f1_macro')
    return scores.mean()

print("\nStarting Optuna tuning (20 trials) on CPU...")
study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=20)
print("\nBest params:", study.best_params)
print("Best CV F1-score:", round(study.best_value, 4))

# ────────────────────────────────────────────────
# Train final model with best parameters
# ────────────────────────────────────────────────
best_params = study.best_params
best_params.update({
    'scale_pos_weight': scale_pos_weight,
    'objective': 'binary:logistic',
    'eval_metric': 'aucpr',
    'random_state': 42,
    'tree_method': 'hist'
})

best_model = xgb.XGBClassifier(**best_params)

pipeline = Pipeline([
    ('smote', SMOTE(random_state=42)),
    ('xgb', best_model)
])

print("\nTraining final model with best params...")
pipeline.fit(X_train, y_train)
print("Training finished")

# ────────────────────────────────────────────────
# Evaluation
# ────────────────────────────────────────────────
y_pred = pipeline.predict(X_test)
y_prob = pipeline.predict_proba(X_test)[:, 1]

print("\nClassification Report (default threshold 0.5):")
print(classification_report(y_test, y_pred, digits=4))

roc_auc = roc_auc_score(y_test, y_prob)
print("ROC-AUC:", round(roc_auc, 6))

precision, recall, _ = precision_recall_curve(y_test, y_prob)
auc_pr = sk_auc(recall, precision)
print("AUC-PR:", round(auc_pr, 6))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix (default threshold)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ────────────────────────────────────────────────
# Business cost evaluation
# ────────────────────────────────────────────────
avg_fraud_amount = df[df['isFraud'] == 1]['amount'].mean()
fn_cost = avg_fraud_amount
fp_cost = 50

tn, fp, fn, tp = cm.ravel()
total_cost = (fn * fn_cost) + (fp * fp_cost)
savings = (tp * fn_cost) - total_cost

print("\nBusiness Impact:")
print(f"Avg fraud amount: ${avg_fraud_amount:,.0f}")
print(f"Total cost (FN + FP): ${total_cost:,.0f}")
print(f"Estimated fraud loss prevented: ${savings:,.0f}")

# ────────────────────────────────────────────────
# Threshold tuning – high recall focus
# ────────────────────────────────────────────────
print("\nThreshold Tuning – High Recall Focus")
print(f"{'Th':>8} | {'Recall':>8} | {'Prec':>8} | {'F1':>8} | {'FP':>8} | {'FN':>8}")
for th in [0.5, 0.4, 0.3, 0.2, 0.1]:
    preds = (y_prob >= th).astype(int)
    cm_th = confusion_matrix(y_test, preds)
    tn, fp, fn, tp = cm_th.ravel()
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
    print(f"{th:8.2f} | {rec:8.4f} | {prec:8.4f} | {f1:8.4f} | {fp:8,} | {fn:8,}")

# ────────────────────────────────────────────────
# XGBoost importance (SHAP skipped due to previous error)
# ────────────────────────────────────────────────
xgb.plot_importance(best_model, max_num_features=10)
plt.title("XGBoost Feature Importance")
plt.show()

print("\nDone. XGBoost model trained, tuned, and evaluated.")