from lazypredict.Supervised import LazyClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import LabelEncoder
import warnings
import numpy as np

# Suppress warnings
warnings.filterwarnings("ignore")

# Load data
try:
    dataset = pd.read_csv("Dataset.csv")
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: 'Dataset.csv' file not found. Please ensure the file exists in the current directory.")
    exit()

# Check if the target column exists
target_column = 'Thorathic spin pain'
if target_column not in dataset.columns:
    print(f"Error: Target column '{target_column}' not found in the dataset.")
    exit()

# Check for missing values in the target column
if dataset[target_column].isnull().any():
    print(f"Error: Target column '{target_column}' contains missing values. Please handle missing values before proceeding.")
    exit()

# Prepare features and target
X = dataset.drop([target_column], axis=1)
y = dataset[target_column]

# Encode target variable
le = LabelEncoder()
y = le.fit_transform(y.astype(str))

# Check shapes of X and y
print(f"Shape of X: {X.shape}")
print(f"Shape of y: {y.shape}")

# Ensure X and y have the same number of samples
if X.shape[0] != y.shape[0]:
    print("Error: Number of samples in X and y do not match. Please check the dataset.")
    exit()

# Split data into training and testing sets (stratified split)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.27, random_state=123, stratify=y)

# Check shapes after splitting
print(f"Shape of X_train: {X_train.shape}")
print(f"Shape of y_train: {y_train.shape}")
print(f"Shape of X_test: {X_test.shape}")
print(f"Shape of y_test: {y_test.shape}")

# Initialize LazyClassifier
clf = LazyClassifier(verbose=0, ignore_warnings=True, custom_metric=None)
models, predictions = clf.fit(X_train, X_test, y_train, y_test)

# Cross-validation using StratifiedKFold
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=123)
cv_scores = {}

for name, model in models.items():
    try:
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
        cv_scores[name] = scores.mean()
        print(f"{name} - Cross-validation accuracy: {scores.mean():.4f} (±{scores.std():.4f})")
    except Exception as e:
        print(f"Error during cross-validation for {name}: {e}")

# Plot ROC curves
plt.figure(figsize=(8, 8))
plt.plot([0, 1], [0, 1], 'k--')

# Filter out models with mismatched predictions
for name, y_pred in predictions.items():
    if len(y_pred) != len(y_test):
        print(f"Skipping {name} due to mismatched prediction shape: {len(y_pred)} != {len(y_test)}")
        continue
    fpr, tpr, _ = roc_curve(y_test, y_pred)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label='{} ({:.2f})'.format(name, roc_auc))

plt.xlabel('False positive rate')
plt.ylabel('True positive rate')
plt.title('Receiver operating characteristic curve')
plt.legend(loc='best')

# Save the ROC curve plot
roc_curve_path = 'ROC_Curve.png'
plt.savefig(roc_curve_path)
print(f"ROC curve saved to {roc_curve_path}")
plt.show()

# Save results to a text file
results_path = 'Results.txt'
try:
    with open(results_path, 'w') as f:
        f.write("Model Performance Metrics:\n")
        f.write(models.to_string())
        f.write("\n\n")

        f.write("Cross-validation Scores:\n")
        for name, score in cv_scores.items():
            f.write(f"{name}: {score:.4f}\n")
        f.write("\n")

        f.write("Predictions:\n")
        for name, y_pred in predictions.items():
            f.write(f"{name}:\n")
            f.write(f"{y_pred}\n")
            f.write("\n")
    print(f"Results saved to {results_path}")
except Exception as e:
    print(f"Error saving results to {results_path}: {e}")