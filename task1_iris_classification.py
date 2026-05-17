# ============================================================
# TASK 1: Iris Flower Classification
# CodeAlpha Data Science Internship
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)
import warnings
warnings.filterwarnings('ignore')

# ── 1. LOAD DATASET ──────────────────────────────────────────
# If you have a CSV file, replace the line below with:
# df = pd.read_csv("iris.csv")
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

print("=" * 55)
print("          IRIS FLOWER CLASSIFICATION")
print("=" * 55)
print(f"\nDataset Shape : {df.shape}")
print(f"Features      : {list(iris.feature_names)}")
print(f"Target Classes: {list(iris.target_names)}")
print(f"\nClass Distribution:\n{df['species'].value_counts()}")
print(f"\nMissing Values:\n{df.isnull().sum()}")
print(f"\nFirst 5 Rows:\n{df.head()}")
print(f"\nStatistical Summary:\n{df.describe()}")

# ── 2. EXPLORATORY DATA ANALYSIS ─────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Iris Dataset — Exploratory Data Analysis', fontsize=16, fontweight='bold')

# Pair plot — replaced with scatter matrix
colors = {'setosa': '#e74c3c', 'versicolor': '#2ecc71', 'virginica': '#3498db'}
color_map = df['species'].map(colors)

features = iris.feature_names
for i, ax in enumerate(axes.flat):
    feat = features[i]
    for species, color in colors.items():
        subset = df[df['species'] == species]
        ax.hist(subset[feat], bins=15, alpha=0.6, color=color, label=species)
    ax.set_title(feat, fontweight='bold')
    ax.set_xlabel('Value (cm)')
    ax.set_ylabel('Frequency')
    ax.legend()

plt.tight_layout()
plt.savefig('iris_eda.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n[INFO] EDA plot saved as 'iris_eda.png'")

# Correlation heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(df.drop('species', axis=1).corr(), annot=True, fmt='.2f',
            cmap='coolwarm', center=0, linewidths=0.5)
plt.title('Feature Correlation Heatmap', fontweight='bold', fontsize=13)
plt.tight_layout()
plt.savefig('iris_correlation.png', dpi=150, bbox_inches='tight')
plt.show()
print("[INFO] Correlation plot saved as 'iris_correlation.png'")

# ── 3. FEATURE ENGINEERING & PREPROCESSING ───────────────────
X = df.drop('species', axis=1)
y = df['species']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"\nTraining Samples : {X_train.shape[0]}")
print(f"Testing  Samples : {X_test.shape[0]}")

# ── 4. TRAIN & EVALUATE MULTIPLE MODELS ──────────────────────
models = {
    'Logistic Regression' : LogisticRegression(max_iter=200, random_state=42),
    'Decision Tree'       : DecisionTreeClassifier(random_state=42),
    'Random Forest'       : RandomForestClassifier(n_estimators=100, random_state=42),
    'SVM'                 : SVC(kernel='rbf', random_state=42),
    'K-Nearest Neighbors' : KNeighborsClassifier(n_neighbors=5),
}

print("\n" + "=" * 55)
print("          MODEL COMPARISON")
print("=" * 55)

results = {}
for name, model in models.items():
    model.fit(X_train_sc, y_train)
    y_pred  = model.predict(X_test_sc)
    acc     = accuracy_score(y_test, y_pred)
    cv_mean = cross_val_score(model, X_train_sc, y_train, cv=5).mean()
    results[name] = {'Test Accuracy': acc, 'CV Accuracy': cv_mean}
    print(f"\n{name}:")
    print(f"  Test Accuracy : {acc:.4f} ({acc*100:.2f}%)")
    print(f"  CV  Accuracy  : {cv_mean:.4f} ({cv_mean*100:.2f}%)")

# ── 5. BEST MODEL — DETAILED REPORT ──────────────────────────
best_name = max(results, key=lambda k: results[k]['Test Accuracy'])
best_model = models[best_name]
y_pred_best = best_model.predict(X_test_sc)

print("\n" + "=" * 55)
print(f"  BEST MODEL: {best_name}")
print("=" * 55)
print(f"\nClassification Report:\n")
print(classification_report(y_test, y_pred_best))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred_best, labels=best_model.classes_)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=best_model.classes_)
fig, ax = plt.subplots(figsize=(7, 6))
disp.plot(ax=ax, colorbar=False, cmap='Blues')
ax.set_title(f'Confusion Matrix — {best_name}', fontweight='bold', fontsize=13)
plt.tight_layout()
plt.savefig('iris_confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.show()
print("[INFO] Confusion matrix saved as 'iris_confusion_matrix.png'")

# ── 6. MODEL ACCURACY BAR CHART ──────────────────────────────
plt.figure(figsize=(10, 5))
names  = list(results.keys())
scores = [v['Test Accuracy'] * 100 for v in results.values()]
bars   = plt.bar(names, scores, color=['#3498db', '#e74c3c', '#2ecc71', '#9b59b6', '#f39c12'])
plt.ylim(90, 102)
plt.title('Model Accuracy Comparison', fontweight='bold', fontsize=13)
plt.ylabel('Accuracy (%)')
plt.xticks(rotation=15, ha='right')
for bar, score in zip(bars, scores):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
             f'{score:.1f}%', ha='center', va='bottom', fontweight='bold')
plt.tight_layout()
plt.savefig('iris_model_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print("[INFO] Model comparison plot saved as 'iris_model_comparison.png'")

# ── 7. FEATURE IMPORTANCE (Random Forest) ────────────────────
rf_model = models['Random Forest']
importances = pd.Series(rf_model.feature_importances_, index=iris.feature_names)
importances_sorted = importances.sort_values(ascending=True)

plt.figure(figsize=(8, 4))
importances_sorted.plot(kind='barh', color='#27ae60')
plt.title('Feature Importances — Random Forest', fontweight='bold', fontsize=13)
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig('iris_feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()
print("[INFO] Feature importance plot saved as 'iris_feature_importance.png'")

print("\n" + "=" * 55)
print("  TASK 1 COMPLETE — Iris Flower Classification")
print("=" * 55)
