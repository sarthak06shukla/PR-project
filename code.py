# Imports, Config, Versions (Code

# General
import os, sys, time, json, warnings
from pathlib import Path

# Data + viz
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Sklearn core
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, cross_validate, GridSearchCV
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, ConfusionMatrixDisplay
)
from sklearn.dummy import DummyClassifier

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

# Saving
import joblib

warnings.filterwarnings("ignore")
np.random.seed(42)

print("Python:", sys.version)
import sklearn, scipy
print("pandas:", pd.__version__)
print("numpy:", np.__version__)
print("scipy:", scipy.__version__)
print("sklearn:", sklearn.__version__)

from pathlib import Path
import pandas as pd

# Root directory
DATA_ROOT = Path("/content/sample_data")

# Look for directories under DATA_ROOT
candidates = [p for p in DATA_ROOT.iterdir() if p.is_dir()]

dataset_dir = None

# Check subdirectories first
for p in candidates:
    if (p / "train.csv").exists() and (p / "test.csv").exists():
        dataset_dir = p
        break

# Fallback: if train.csv and test.csv are directly under sample_data
if dataset_dir is None and (DATA_ROOT / "train.csv").exists() and (DATA_ROOT / "test.csv").exists():
    dataset_dir = DATA_ROOT

# Optional additional fallback (as in your original code)
if dataset_dir is None:
    fallback = DATA_ROOT / "human-activity-recognition-with-smartphones"
    if (fallback / "train.csv").exists() and (fallback / "test.csv").exists():
        dataset_dir = fallback

# Final check
assert dataset_dir is not None, "Could not find dataset directory with train.csv/test.csv."

print("Dataset directory:", dataset_dir)

# Read CSVs
train_df = pd.read_csv(dataset_dir / "train.csv")
test_df  = pd.read_csv(dataset_dir / "test.csv")

print("Train shape:", train_df.shape, "| Test shape:", test_df.shape)
display(train_df.head(3))

print("Columns:", len(train_df.columns))
print(sorted(train_df.columns[:10]), "...")

# Guess the label column (common names)
label_candidates = ["Activity", "activity", "ActivityName", "Activity_Label", "target", "Label", "class", "Class"]
label_col = None
for c in label_candidates:
    if c in train_df.columns:
        label_col = c
        break

# If still None, assume last column is label
if label_col is None:
    label_col = train_df.columns[-1]
    print("Label column not found in common list; using last column:", label_col)
else:
    print("Detected label column:", label_col)

# Subject column (often present) should be excluded from features
subject_col = "subject" if "subject" in train_df.columns else None

# Quick NA check
na_train = train_df.isna().sum().sum()
na_test  = test_df.isna().sum().sum()
print(f"Missing values → train: {na_train}, test: {na_test}")

# Class distribution in train
print("\nTrain class distribution:")
display(train_df[label_col].value_counts().to_frame("count"))

feature_cols = [c for c in train_df.columns if c != label_col and c != subject_col]
X_train_df = train_df[feature_cols].copy()
X_test_df  = test_df[feature_cols].copy()

# Label encoding (train fit, test transform)
le = LabelEncoder()
y_train = le.fit_transform(train_df[label_col])
y_test  = le.transform(test_df[label_col])

print("n_features:", len(feature_cols))
print("Classes:", list(le.classes_))

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = {"acc": "accuracy", "f1": "f1_macro"}

def evaluate_cv(name, pipeline, X, y):
    t0 = time.time()
    cvres = cross_validate(pipeline, X, y, cv=cv, scoring=scoring, n_jobs=-1, return_train_score=False)
    out = {
        "model": name,
        "cv_acc_mean": cvres["test_acc"].mean(),
        "cv_acc_std":  cvres["test_acc"].std(),
        "cv_f1_mean":  cvres["test_f1"].mean(),
        "cv_f1_std":   cvres["test_f1"].std(),
        "fit+score_s": time.time() - t0
    }
    return out

results = []

# Dummy
pipe_dummy = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", DummyClassifier(strategy="stratified", random_state=42))
])
results.append(evaluate_cv("Dummy (stratified)", pipe_dummy, X_train_df, y_train))

# Logistic Regression
pipe_lr = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=300, multi_class="auto"))
])
results.append(evaluate_cv("LogisticRegression", pipe_lr, X_train_df, y_train))

results_df = pd.DataFrame(results).sort_values("cv_acc_mean", ascending=False)
display(results_df)

candidates = {
    "LinearSVC": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LinearSVC(C=1.0, random_state=42))
    ]),
    "SVC_RBF": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", C=10, gamma="scale", probability=False, random_state=42))
    ]),
    "KNN": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", KNeighborsClassifier(n_neighbors=5, weights="distance"))
    ]),
    "RandomForest": Pipeline([
        ("clf", RandomForestClassifier(n_estimators=300, max_depth=None, random_state=42, n_jobs=-1))
    ]),
    "HistGB": Pipeline([
        ("scaler", StandardScaler()),  # HGB is tree-based, scaling not required, but harmless here
        ("clf", HistGradientBoostingClassifier(max_depth=None, learning_rate=0.1, random_state=42))
    ])
}

for name, pipe in candidates.items():
    results.append(evaluate_cv(name, pipe, X_train_df, y_train))

results_df = pd.DataFrame(results).sort_values("cv_acc_mean", ascending=False)
display(results_df.reset_index(drop=True))

pipe_svc = Pipeline([
    ("scaler", StandardScaler()),
    ("reduce", "passthrough"),
    ("clf", SVC(kernel="rbf", probability=False, random_state=42))
])

param_svc = [
    {
        "reduce": ["passthrough", PCA(n_components=0.95, random_state=42)],
        "clf__C": [1, 10, 100],
        "clf__gamma": ["scale", 0.01, 0.001]
    }
]

gsvc = GridSearchCV(
    estimator=pipe_svc,
    param_grid=param_svc,
    scoring="accuracy",
    cv=cv,
    n_jobs=-1,
    verbose=0
)
gsvc.fit(X_train_df, y_train)
print("Best SVC params:", gsvc.best_params_)
print("Best SVC CV accuracy:", gsvc.best_score_)

# RandomForest
pipe_rf = Pipeline([
    ("clf", RandomForestClassifier(random_state=42, n_jobs=-1))
])

param_rf = {
    "clf__n_estimators": [200, 400],
    "clf__max_depth": [None, 20, 40],
    "clf__max_features": ["sqrt", "log2"]
}

grf = GridSearchCV(
    estimator=pipe_rf,
    param_grid=param_rf,
    scoring="accuracy",
    cv=cv,
    n_jobs=-1,
    verbose=0
)
grf.fit(X_train_df, y_train)
print("Best RF params:", grf.best_params_)
print("Best RF CV accuracy:", grf.best_score_)

# Choose the better by CV accuracy
best_estimator, best_name, best_cv = (
    (gsvc.best_estimator_, "SVC_RBF (tuned)", gsvc.best_score_)
    if gsvc.best_score_ >= grf.best_score_ else
    (grf.best_estimator_, "RandomForest (tuned)", grf.best_score_)
)
print(f"\nSelected for final training: {best_name} (CV acc={best_cv:.4f})")

# Fit on full train
best_estimator.fit(X_train_df, y_train)

# Predict on test
y_pred = best_estimator.predict(X_test_df)

acc = accuracy_score(y_test, y_pred)
f1  = f1_score(y_test, y_pred, average="macro")
print(f"Test Accuracy: {acc:.4f}")
print(f"Test Macro-F1: {f1:.4f}")

print("\nClassification report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# Confusion matrix
fig, ax = plt.subplots(figsize=(7.5, 6))
disp = ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=le.classes_, cmap="Blues", ax=ax, xticks_rotation=45
)
ax.set_title("Confusion Matrix — Test Set")
plt.tight_layout()
plt.show()

from sklearn.model_selection import learning_curve

def plot_learning_curve(estimator, X, y, title="Learning Curve"):
    train_sizes, train_scores, val_scores = learning_curve(
        estimator, X, y, cv=cv, scoring="accuracy", n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 6), shuffle=True, random_state=42
    )
    train_mean = train_scores.mean(axis=1)
    val_mean   = val_scores.mean(axis=1)

    plt.figure(figsize=(7.5, 5))
    plt.plot(train_sizes, train_mean, marker="o", label="Train")
    plt.plot(train_sizes, val_mean, marker="o", label="CV")
    plt.xlabel("Training samples"); plt.ylabel("Accuracy")
    plt.title(title); plt.grid(True); plt.legend()
    plt.tight_layout(); plt.show()

plot_learning_curve(best_estimator, X_train_df, y_train, title=f"Learning Curve — {best_name}")

ARTIFACT = "har_model.joblib"
joblib.dump({
    "pipeline": best_estimator,
    "label_encoder_classes": le.classes_,
    "feature_columns": feature_cols
}, ARTIFACT)
print(f"Saved model → {ARTIFACT}")

# Demo: predict first 5 samples
sample = X_test_df.iloc[:5]
pred_ids = best_estimator.predict(sample)
pred_labels = le.inverse_transform(pred_ids)

demo_df = pd.DataFrame({
    "pred_label": pred_labels,
    "true_label": le.inverse_transform(y_test[:5])
})
display(demo_df)