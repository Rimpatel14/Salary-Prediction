"""
train.py
Preprocessing → Linear Regression + Random Forest → Evaluation → Save model
"""

import os, joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

os.makedirs("models", exist_ok=True)
os.makedirs("reports/figures", exist_ok=True)

# ── Load data ──────────────────────────────────────────────────────────────
df = pd.read_csv("data/salary_data.csv")

FEATURES = ["Age", "Gender", "Education Level", "Job Title", "Years of Experience"]
TARGET   = "Salary"

X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── Preprocessing ──────────────────────────────────────────────────────────
# Education uses ordinal encoding (natural order matters)
edu_order = [["High School", "Bachelor's", "Master's", "PhD"]]

numeric_features     = ["Age", "Years of Experience"]
ordinal_features     = ["Education Level"]
categorical_features = ["Gender", "Job Title"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num",     StandardScaler(),                              numeric_features),
        ("ord",     OrdinalEncoder(categories=edu_order),         ordinal_features),
        ("cat",     OneHotEncoder(handle_unknown="ignore",
                                  sparse_output=False),            categorical_features),
    ]
)

# ── Models ─────────────────────────────────────────────────────────────────
models = {
    "Linear Regression": Pipeline([
        ("preprocessor", preprocessor),
        ("regressor",    LinearRegression()),
    ]),
    "Random Forest": Pipeline([
        ("preprocessor", preprocessor),
        ("regressor",    RandomForestRegressor(
            n_estimators=200, max_depth=20,
            min_samples_split=4, random_state=42, n_jobs=-1
        )),
    ]),
}

results = {}

for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    mae  = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2   = r2_score(y_test, preds)
    results[name] = {"MAE": mae, "RMSE": rmse, "R2": r2, "preds": preds}
    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"  MAE  : ₹{mae:,.0f}")
    print(f"  RMSE : ₹{rmse:,.0f}")
    print(f"  R²   : {r2:.4f}")

# ── Save best model (Random Forest) ───────────────────────────────────────
best_model = models["Random Forest"]
joblib.dump(best_model, "models/salary_model.pkl")

# Save label info for the app
import json
label_info = {
    "job_titles":       sorted(df["Job Title"].unique().tolist()),
    "education_levels": ["High School", "Bachelor's", "Master's", "PhD"],
    "genders":          ["Male", "Female"],
    "age_range":        [int(df["Age"].min()), int(df["Age"].max())],
    "exp_range":        [int(df["Years of Experience"].min()),
                         int(df["Years of Experience"].max())],
}
with open("models/label_info.json", "w") as f:
    json.dump(label_info, f, indent=2)

print("\n\nModel saved → models/salary_model.pkl")

# ── Evaluation Plots ───────────────────────────────────────────────────────
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 120})
COLOR = "#4f46e5"

# 1. Actual vs Predicted (RF)
rf_preds = results["Random Forest"]["preds"]
fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(y_test / 100000, rf_preds / 100000, alpha=0.3, s=10, color=COLOR)
lims = [min(y_test.min(), rf_preds.min()) / 100000,
        max(y_test.max(), rf_preds.max()) / 100000]
ax.plot(lims, lims, "r--", linewidth=1.5, label="Perfect Prediction")
ax.set_xlabel("Actual Salary (₹K)")
ax.set_ylabel("Predicted Salary (₹K)")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"₹{x:.0f}L"))
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"₹{x:.0f}L"))
ax.set_title("Random Forest — Actual vs Predicted", fontsize=13, fontweight="bold")
ax.legend()
plt.tight_layout()
plt.savefig("reports/figures/07_actual_vs_predicted.png")
plt.close()

# 2. Residual Distribution
residuals = y_test.values - rf_preds
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(residuals / 100000, bins=60, color=COLOR, edgecolor="white", linewidth=0.4)
ax.axvline(0, color="red", linestyle="--", linewidth=1.2)
ax.set_xlabel("Residual (₹K)")
ax.set_title("Residuals Distribution (RF)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("reports/figures/08_residuals.png")
plt.close()

# 3. Model Comparison Bar Chart
metrics_names = ["MAE", "RMSE"]
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for idx, metric in enumerate(metrics_names):
    vals  = [results[m][metric] / 100000 for m in results]
    bars  = axes[idx].bar(list(results.keys()), vals,
                           color=["#a5b4fc", COLOR])
    axes[idx].set_title(f"{metric} (₹K)", fontweight="bold")
    axes[idx].set_ylabel("INR (thousands)")
    for bar in bars:
        axes[idx].text(bar.get_x() + bar.get_width()/2,
                       bar.get_height() + 0.3,
                       f"₹{bar.get_height():.1f}L",
                       ha="center", fontsize=10)

plt.suptitle("Model Comparison", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("reports/figures/09_model_comparison.png")
plt.close()

# 4. Feature Importance (RF)
rf_pipeline    = models["Random Forest"]
rf_regressor   = rf_pipeline.named_steps["regressor"]
ohe            = rf_pipeline.named_steps["preprocessor"].named_transformers_["cat"]
ohe_feat_names = ohe.get_feature_names_out(categorical_features)
all_feat_names = numeric_features + ordinal_features + list(ohe_feat_names)

importances = pd.Series(rf_regressor.feature_importances_, index=all_feat_names)
top_feats   = importances.sort_values(ascending=True).tail(15)

fig, ax = plt.subplots(figsize=(9, 6))
ax.barh(top_feats.index, top_feats.values, color=COLOR)
ax.set_title("Top 15 Feature Importances (Random Forest)", fontsize=13, fontweight="bold")
ax.set_xlabel("Importance")
plt.tight_layout()
plt.savefig("reports/figures/10_feature_importances.png")
plt.close()

print("All evaluation figures saved to reports/figures/")
print(f"\nFinal R²  — LR: {results['Linear Regression']['R2']:.4f}  |  RF: {results['Random Forest']['R2']:.4f}")
