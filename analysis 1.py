# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
from statsmodels.formula.api import logit

# 1. Read and Prepare the Data
# ----------------------------
# Adjust filename and delimiter as appropriate.
df = pd.read_csv('dataset.csv')

# Optionally, clean/trim column names (remove extra whitespace)
df.columns = df.columns.str.strip()

# Convert all columns to numeric (nonconverting strings become NaN)
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Optionally, drop rows with critical missing values or impute (here we drop any row that has NA in key columns):
key_cols = ['Age','sex', 'scintific rank', 'experience duration in years', 
            'working hours/day', 'work day/week','weight in KG', 'Hight in CM', 'BMI']
df.dropna(subset=key_cols, inplace=True)

# 2. Descriptive Statistics
# ---------------------------
print("Descriptive statistics for continuous variables:\n")
print(df[["Age", "experience duration in years", "working hours/day", 
          "work day/week", "weight in KG", "Hight in CM", "BMI",
          "exercising day /week", "exercising hours/day"]].describe())

# For binary/categorical variables, print value counts.
cat_vars = ["sex", "scintific rank", "collage", "Extra work", "Exercise"]
for col in cat_vars:
    if col in df.columns:
        print(f"\nValue counts for {col}:")
        print(df[col].value_counts())

# For each pain outcome and its “prevent activity” and “occur last 7 days” variables,
# create a list of those columns (adjust the names exactly as in your dataset).
pain_vars = [
    "Neck pain", "neck pain prevent activity", "Neck pain occuer last 7 days",
    "Sholder pain", "Shoulder pain prevent activity", "Shoulder pain occuer last 7 days",
    "Elbow pain", "Elbow pain prevent activity", "Elbow pain occuer last 7 days",
    "Wrist pain", "Wrist pain prevent activity", "Wrist  pain occuer last 7 days",
    "Thorathic spin pain", "Thorathic pain prevent activity", "Thorathic pain occuer last 7 days",
    "Low back pain", "Low back pain prevent activity", "Low back pain occuer last 7 days",
    "Hip pain", "Hip pain prevent activity", "Hip pain occuer last 7 days",
    "Knee pain", "Knee pain prevent activity", "Knee  pain occuer last 7 days",
    "Ankle pain", "Ankle pain prevent activity", "Ankle pain occuer last 7 days"
]

print("\nCounts of pain indicators:")
for col in pain_vars:
    if col in df.columns:
        print(f"{col}:")
        print(df[col].value_counts())

# 3. Correlation Analysis
# -------------------------
# Compute Pearson correlation matrix for all numeric columns.
corr_matrix = df.corr()

# Print the correlation matrix.
print("\nCorrelation matrix:\n")
print(corr_matrix)

# Visualize the correlation matrix using a heatmap.
plt.figure(figsize=(18, 16))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Matrix for All Variables")
plt.show()

# Interpretation (example):
print("\nKey Observations:")
# For instance, weight and BMI are expected to be highly correlated.
if "weight in KG" in corr_matrix and "BMI" in corr_matrix:
    print(f"Correlation between weight and BMI: {corr_matrix.loc['weight in KG','BMI']:.2f}")

# Experience duration and age are expected to be positively correlated.
if "Age" in corr_matrix and "experience duration in years" in corr_matrix:
    print(f"Correlation between Age and experience duration in years: {corr_matrix.loc['Age','experience duration in years']:.2f}")

# Many of the pain outcomes may correlate with each other (e.g., Neck pain and Shoulder pain).
if "Neck pain" in corr_matrix and "Sholder pain" in corr_matrix:
    print(f"Correlation between Neck pain and Sholder pain: {corr_matrix.loc['Neck pain','Sholder pain']:.2f}")

# 4. Additional Statistical Tests (Examples)
# --------------------------------------------
# (a) Chi-square test—for example, testing if extra work is associated with neck pain occurrence.
if "Extra work" in df.columns and "Neck pain occuer last 7 days" in df.columns:
    contingency_table = pd.crosstab(df["Extra work"], df["Neck pain occuer last 7 days"])
    chi2, p, dof, expected = stats.chi2_contingency(contingency_table)
    print("\nChi-square test for Extra work vs. Neck pain occuer last 7 days:")
    print(f"Chi2 statistic = {chi2:.2f}, p-value = {p:.4f}")

# (b) Logistic Regression Example:
# We can model, for instance, the occurrence of low back pain as a function of age, BMI, and working hours/day.
if "Low back pain occuer last 7 days" in df.columns:
    # First, drop rows that might have NaN in the variables used in the model.
    model_df = df.dropna(subset=["Low back pain occuer last 7 days", "Age", "BMI", "working hours/day"])
    # Use a formula (assuming “Low back pain occuer last 7 days” is coded as 0/1)
    formula = "Q('Low back pain occuer last 7 days') ~ Age + BMI + Q('working hours/day')"
    model = logit(formula=formula, data=model_df).fit(disp=False)
    print("\nLogistic Regression Summary for predicting low back pain occuer last 7 days:")
    print(model.summary())