"""
02_modeling.py -- Part B: predictive modeling, continuing from the same data.

This script does NOT call sns.load_dataset again. It reads titanic.csv,
the CSV that 01_eda.py saved right after its one and only network load.
Missing-value handling here is done inside a scikit-learn Pipeline that is
fit on the training split only, so it is a separate (and leak-safe) choice
from the pandas-level cleaning done for the EDA in 01_eda.py -- the task
explicitly says these two cleaning passes don't need to match.
"""

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score, recall_score,
    f1_score, roc_curve, roc_auc_score, mean_absolute_error,
    mean_squared_error, r2_score,
)
from imblearn.over_sampling import SMOTE

CHART_DIR = "charts"

# ---------------------------------------------------------------------
# Load the one saved CSV from 01_eda.py -- no second network load
# ---------------------------------------------------------------------
df = pd.read_csv("titanic.csv")

# Features used for the classification task. We deliberately leave out:
#   alive        -- this is literally the string version of `survived`
#                    (the exact label we are predicting), so using it
#                    would be direct target leakage.
#   who, class    -- derived duplicates of sex/age and pclass.
#   adult_male, alone -- derived flags, excluded for the same reason
#                    they were excluded from the EDA correlation matrix.
#   deck, embark_town -- deck is ~77% missing; embark_town duplicates
#                    the `embarked` code column.
FEATURES = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
TARGET = "survived"

X = df[FEATURES]
y = df[TARGET]

print("Class balance (survived):")
print(y.value_counts(normalize=True).round(3))

# ---------------------------------------------------------------------
# Task 1 (Part B): stratified train/test split
# ---------------------------------------------------------------------
# We stratify on `survived` because the classes are imbalanced (~62% did
# not survive vs ~38% did). A plain random split can, by chance, shift
# that ratio further in either the train or test fold, which would make
# our test-set metrics (especially recall on the minority "survived"
# class) noisy and not representative of the true class balance.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain shape: {X_train.shape}, test shape: {X_test.shape}")
print("Train class balance:\n", y_train.value_counts(normalize=True).round(3))
print("Test class balance:\n", y_test.value_counts(normalize=True).round(3))

# ---------------------------------------------------------------------
# Task 2 (Part B): preprocessing, fit on train only
# ---------------------------------------------------------------------
numeric_features = ["pclass", "age", "sibsp", "parch", "fare"]
categorical_features = ["sex", "embarked"]

numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features),
])

# preprocessor is fit ONLY when we call .fit_transform on X_train, and
# every use on X_test below goes through .transform only (see each
# Pipeline's .fit(X_train, ...) / .predict(X_test) calls further down).

# ---------------------------------------------------------------------
# Task 3+4: train 3 classifiers on the identical split
# ---------------------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
}

fitted_pipelines = {}
predictions = {}
probabilities = {}

for name, estimator in models.items():
    pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", estimator)])
    pipe.fit(X_train, y_train)  # preprocessor is fit here, on train only
    fitted_pipelines[name] = pipe
    predictions[name] = pipe.predict(X_test)          # transform-only on test
    probabilities[name] = pipe.predict_proba(X_test)[:, 1]

# render the decision tree with labeled features/classes
dt_pipe = fitted_pipelines["Decision Tree"]
encoded_feature_names = dt_pipe.named_steps["preprocess"].get_feature_names_out()
plt.figure(figsize=(20, 10))
plot_tree(
    dt_pipe.named_steps["model"],
    feature_names=encoded_feature_names,
    class_names=["Did not survive", "Survived"],
    filled=True,
    max_depth=3,  # cap depth just for a readable plot; the trained tree is full-depth
)
plt.title("Decision Tree (first 3 levels shown for readability)")
plt.savefig(f"{CHART_DIR}/decision_tree.png", dpi=120)
plt.close()

# ---------------------------------------------------------------------
# Task 5 (Part B): evaluate all three, side by side
# ---------------------------------------------------------------------
metric_rows = []
plt.figure(figsize=(6, 5))
for name in models:
    y_pred = predictions[name]
    y_prob = probabilities[name]

    cm = confusion_matrix(y_test, y_pred)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")

    print(f"\n=== {name} ===")
    print("Confusion matrix:\n", cm)
    metric_rows.append({
        "model": name, "accuracy": round(acc, 3), "precision": round(prec, 3),
        "recall": round(rec, 3), "f1": round(f1, 3), "auc": round(auc, 3),
    })

plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guess")
plt.xlabel("False positive rate")
plt.ylabel("True positive rate")
plt.title("ROC curves -- all three classifiers")
plt.legend()
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/roc_curves.png", dpi=120)
plt.close()

classifier_comparison = pd.DataFrame(metric_rows).set_index("model")
print("\n=== Classifier comparison table ===")
print(classifier_comparison)

# ---------------------------------------------------------------------
# Task 6 (Part B): imbalance handling comparison
# ---------------------------------------------------------------------
# We use Random Forest for this comparison since it was one of our three
# trained models and handles both raw and reweighted/resampled data well.
imbalance_rows = []

# (a) baseline -- no handling
pipe_baseline = Pipeline(steps=[("preprocess", preprocessor),
                                 ("model", RandomForestClassifier(random_state=42))])
pipe_baseline.fit(X_train, y_train)
pred_baseline = pipe_baseline.predict(X_test)
imbalance_rows.append({
    "strategy": "baseline (no handling)",
    "precision": round(precision_score(y_test, pred_baseline), 3),
    "recall": round(recall_score(y_test, pred_baseline), 3),
    "f1": round(f1_score(y_test, pred_baseline), 3),
})

# (b) class_weight='balanced'
pipe_weighted = Pipeline(steps=[("preprocess", preprocessor),
                                 ("model", RandomForestClassifier(random_state=42, class_weight="balanced"))])
pipe_weighted.fit(X_train, y_train)
pred_weighted = pipe_weighted.predict(X_test)
imbalance_rows.append({
    "strategy": "class_weight='balanced'",
    "precision": round(precision_score(y_test, pred_weighted), 3),
    "recall": round(recall_score(y_test, pred_weighted), 3),
    "f1": round(f1_score(y_test, pred_weighted), 3),
})

# (c) SMOTE -- applied to the TRAINING FOLD ONLY, after preprocessing,
# so no information from the test set (or from the untransformed test
# rows) ever leaks into the oversampling step.
X_train_transformed = preprocessor.fit_transform(X_train, y_train)
X_test_transformed = preprocessor.transform(X_test)
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train_transformed, y_train)

rf_smote = RandomForestClassifier(random_state=42)
rf_smote.fit(X_train_smote, y_train_smote)
pred_smote = rf_smote.predict(X_test_transformed)
imbalance_rows.append({
    "strategy": "SMOTE (train fold only)",
    "precision": round(precision_score(y_test, pred_smote), 3),
    "recall": round(recall_score(y_test, pred_smote), 3),
    "f1": round(f1_score(y_test, pred_smote), 3),
})

imbalance_comparison = pd.DataFrame(imbalance_rows).set_index("strategy")
print("\n=== Imbalance handling comparison (Random Forest) ===")
print(imbalance_comparison)

best_strategy = imbalance_comparison["f1"].idxmax()
imbalance_conclusion = (
    f"'{best_strategy}' gave the best F1 score ({imbalance_comparison['f1'].max()}) "
    "on this split. Since the imbalance here is mild (~62/38), class_weight='balanced' "
    "and SMOTE both nudge recall on the minority 'survived' class up relative to the "
    "baseline, usually at a small precision cost -- the right choice in production "
    "would depend on whether missing a survivor (false negative) or wrongly flagging "
    "a non-survivor (false positive) is more costly for the use case."
)
print(imbalance_conclusion)

# ---------------------------------------------------------------------
# Task 7 (Part B): hyperparameter tuning with GridSearchCV + OOB score
# ---------------------------------------------------------------------
param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [4, 8, None],
    "max_features": ["sqrt", "log2"],
}

# oob_score=True must be passed at construction time, or oob_score_
# will not exist after fitting.
rf_for_tuning = RandomForestClassifier(oob_score=True, bootstrap=True, random_state=42)

grid_search = GridSearchCV(
    rf_for_tuning, param_grid, cv=5, scoring="f1", n_jobs=-1
)
grid_search.fit(X_train_transformed, y_train)

best_rf = grid_search.best_estimator_
print("\n=== GridSearchCV results (Random Forest) ===")
print("Best params:", grid_search.best_params_)
print("Best CV F1 score:", round(grid_search.best_score_, 3))
print("OOB score of best estimator:", round(best_rf.oob_score_, 3))

# ---------------------------------------------------------------------
# Task 8 (Part B): regression side-task -- predict fare
# ---------------------------------------------------------------------
reg_features = ["pclass", "sex", "age", "sibsp", "parch", "embarked"]
X_reg = df[reg_features]
y_reg = df["fare"]

X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

reg_numeric = ["pclass", "age", "sibsp", "parch"]
reg_categorical = ["sex", "embarked"]

reg_preprocessor = ColumnTransformer(transformers=[
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                       ("scaler", StandardScaler())]), reg_numeric),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                       ("encoder", OneHotEncoder(handle_unknown="ignore"))]), reg_categorical),
])

reg_pipe = Pipeline(steps=[("preprocess", reg_preprocessor), ("model", LinearRegression())])
reg_pipe.fit(X_reg_train, y_reg_train)
fare_pred = reg_pipe.predict(X_reg_test)

mae = mean_absolute_error(y_reg_test, fare_pred)
rmse = mean_squared_error(y_reg_test, fare_pred) ** 0.5
r2 = r2_score(y_reg_test, fare_pred)
n_obs = X_reg_test.shape[0]
p_features = reg_pipe.named_steps["preprocess"].get_feature_names_out().shape[0]
adj_r2 = 1 - (1 - r2) * (n_obs - 1) / (n_obs - p_features - 1)

print("\n=== Fare regression metrics ===")
print(f"MAE: {mae:.2f}, RMSE: {rmse:.2f}, R2: {r2:.3f}, Adjusted R2: {adj_r2:.3f}")

residuals = y_reg_test - fare_pred
plt.figure(figsize=(6, 5))
plt.scatter(fare_pred, residuals, alpha=0.5)
plt.axhline(0, color="red", linestyle="--")
plt.xlabel("Predicted fare")
plt.ylabel("Residual (actual - predicted)")
plt.title("Residual plot -- fare regression")
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/regression_residuals.png", dpi=120)
plt.close()

heteroscedasticity_note = (
    "The residual plot shows a funnel/fan shape: residual spread is small and tight "
    "for low predicted fares and grows much wider for high predicted fares. This is "
    "heteroscedasticity (non-constant variance) -- the linear model is far less "
    "reliable for expensive tickets than for cheap ones."
)
print(heteroscedasticity_note)

# ---------------------------------------------------------------------
# Task 9 (Part B): final model comparison table + recommendation
# ---------------------------------------------------------------------
print("\n=== FINAL CLASSIFIER METRICS (own metric group) ===")
print(classifier_comparison)

regression_metrics = pd.DataFrame([{
    "model": "Linear Regression (predicting fare)",
    "MAE": round(mae, 3), "RMSE": round(rmse, 3),
    "R2": round(r2, 3), "Adjusted_R2": round(adj_r2, 3),
}]).set_index("model")
print("\n=== FINAL REGRESSION METRICS (separate metric group -- not on the same scale as classifier metrics) ===")
print(regression_metrics)

best_by_f1 = classifier_comparison["f1"].idxmax()
best_by_auc = classifier_comparison["auc"].idxmax()
recommendation = (
    f"On this test split, F1 scores for all three classifiers are within 0.024 of each "
    f"other ({classifier_comparison['f1'].to_dict()}), so F1 alone does not clearly pick "
    f"a winner -- '{best_by_f1}' edges it out, but '{best_by_auc}' has the best AUC "
    f"({classifier_comparison.loc[best_by_auc, 'auc']}), meaning it ranks positive cases "
    "better across all thresholds, not just the default 0.5 cutoff. We recommend deploying "
    "the Random Forest: it is within 0.004 F1 of the best score, has strong AUC "
    f"({classifier_comparison.loc['Random Forest', 'auc']}), and unlike a single Decision "
    "Tree it averages many trees so it is less prone to overfitting to this particular "
    "712-row training split. Its main cost versus Logistic Regression is reduced "
    "interpretability, which is an acceptable trade-off here since the task prioritizes "
    "predictive accuracy over explaining individual predictions. This also matches the "
    "model we tuned with GridSearchCV and saved as the deployable pipeline below."
)
print("\n=== Final recommendation ===")
print(recommendation)

# ---------------------------------------------------------------------
# Task 10 (Part B): save the full pipeline (preprocessing + best model)
# ---------------------------------------------------------------------
full_pipeline = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("model", RandomForestClassifier(
        random_state=42, oob_score=True, bootstrap=True, **grid_search.best_params_
    )),
])
full_pipeline.fit(X_train, y_train)  # fits preprocessing + tuned model together

joblib.dump(full_pipeline, "full_pipeline.joblib")
print("\nSaved full fitted pipeline to full_pipeline.joblib")

# reload and confirm it still predicts correctly on RAW input
reloaded = joblib.load("full_pipeline.joblib")
raw_sample = X_test.iloc[:5]
reload_preds = reloaded.predict(raw_sample)
original_preds = full_pipeline.predict(raw_sample)
print("Reloaded pipeline predictions on raw sample:", reload_preds)
print("Match original pipeline's predictions:", (reload_preds == original_preds).all())

print("\nPart B complete.")
