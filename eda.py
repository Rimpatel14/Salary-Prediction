"""
eda.py
Exploratory Data Analysis for the Employee Salary dataset.
Saves charts to reports/figures/
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

os.makedirs("reports/figures", exist_ok=True)

# ── Style ──────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 120,
})
PALETTE = "viridis"
COLOR = "#4f46e5"

df = pd.read_csv("data/salary_data.csv")

print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)
print(f"Shape        : {df.shape}")
print(f"Missing vals : {df.isnull().sum().sum()}")
print(f"\nDtypes:\n{df.dtypes}")
print(f"\nDescriptive stats:\n{df.describe()}")

# ── 1. Salary Distribution ─────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 4))
ax.hist(df["Salary"] / 100000, bins=60, color=COLOR, edgecolor="white", linewidth=0.4)
ax.set_xlabel("Salary (₹ Lakhs)")
ax.set_ylabel("Count")
ax.set_title("Salary Distribution", fontsize=14, fontweight="bold")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.0f}K"))
plt.tight_layout()
plt.savefig("reports/figures/01_salary_distribution.png")
plt.close()

# ── 2. Salary by Education ─────────────────────────────────────────────────
edu_order = ["High School", "Bachelor's", "Master's", "PhD"]
fig, ax = plt.subplots(figsize=(9, 4))
sns.boxplot(data=df, x="Education Level", y="Salary", order=edu_order,
            palette="Blues", ax=ax)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/100000:.0f}K"))
ax.set_title("Salary by Education Level", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("reports/figures/02_salary_by_education.png")
plt.close()

# ── 3. Salary by Gender ────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 4))
sns.boxplot(data=df, x="Gender", y="Salary", palette={"Male": "#6366f1", "Female": "#ec4899"}, ax=ax)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/100000:.0f}K"))
ax.set_title("Salary by Gender", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("reports/figures/03_salary_by_gender.png")
plt.close()

# ── 4. Top 10 Job Titles by Avg Salary ────────────────────────────────────
top_jobs = (df.groupby("Job Title")["Salary"].mean()
              .sort_values(ascending=True).tail(10))
fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(top_jobs.index, top_jobs.values / 100000, color=COLOR)
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.0f}K"))
ax.set_title("Top 10 Job Titles by Average Salary", fontsize=14, fontweight="bold")
ax.set_xlabel("Average Salary (₹ Lakhs)")
plt.tight_layout()
plt.savefig("reports/figures/04_salary_by_job.png")
plt.close()

# ── 5. Salary vs Years of Experience ──────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 4))
sample = df.sample(1000, random_state=42)
sc = ax.scatter(sample["Years of Experience"], sample["Salary"] / 100000,
                c=sample["Salary"], cmap="viridis", alpha=0.5, s=12)
plt.colorbar(sc, ax=ax, label="Salary (USD)")
ax.set_xlabel("Years of Experience")
ax.set_ylabel("Salary (₹ Lakhs)")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.0f}K"))
ax.set_title("Salary vs Years of Experience", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("reports/figures/05_salary_vs_experience.png")
plt.close()

# ── 6. Correlation Heat-map ────────────────────────────────────────────────
numeric = df.select_dtypes(include="number")
fig, ax = plt.subplots(figsize=(6, 4))
sns.heatmap(numeric.corr(), annot=True, fmt=".2f", cmap="coolwarm",
            ax=ax, square=True, linewidths=0.5)
ax.set_title("Correlation Matrix", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("reports/figures/06_correlation_matrix.png")
plt.close()

print("\nAll EDA figures saved to reports/figures/")
