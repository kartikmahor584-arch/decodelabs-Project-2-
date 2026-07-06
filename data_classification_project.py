"""
Project 2: Data Classification Using AI
=========================================
Goal: Build a basic classification model using a small dataset.

Key Requirements covered:
1. Load and understand a dataset
2. Split data into training and testing sets
3. Apply a simple classification algorithm

Key Skills demonstrated:
- Data handling
- Supervised learning basics
- Model training
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# -------------------------------------------------------------------
# STEP 1: Load and Understand the Dataset
# -------------------------------------------------------------------
# We use the classic Iris dataset — 150 flower samples, 4 features each,
# 3 species (classes). It's small, clean, and perfect for learning.

iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["species"] = pd.Categorical.from_codes(iris.target, iris.target_names)

print("=" * 60)
print("STEP 1: DATASET OVERVIEW")
print("=" * 60)
print(f"\nShape of dataset: {df.shape}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nColumn info:\n{df.dtypes}")
print(f"\nClass distribution:\n{df['species'].value_counts()}")
print(f"\nBasic statistics:\n{df.describe()}")

# Quick visualization to understand feature relationships
sns.pairplot(df, hue="species", corner=True)
plt.suptitle("Iris Dataset - Feature Relationships by Species", y=1.02)
plt.savefig("/home/claude/dataset_overview.png", dpi=100, bbox_inches="tight")
plt.close()
print("\n[Saved] dataset_overview.png - visual look at feature relationships")

# -------------------------------------------------------------------
# STEP 2: Split Data into Training and Testing Sets
# -------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 2: TRAIN/TEST SPLIT")
print("=" * 60)

X = df[iris.feature_names]      # Features (inputs)
y = df["species"]               # Target (what we want to predict)

# 80% training, 20% testing — a common standard split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training samples: {len(X_train)}")
print(f"Testing samples:  {len(X_test)}")
print(f"Train/test ratio: {len(X_train)/len(df):.0%} / {len(X_test)/len(df):.0%}")

# -------------------------------------------------------------------
# STEP 3: Apply a Simple Classification Algorithm
# -------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 3: TRAINING CLASSIFICATION MODELS")
print("=" * 60)

# Model A: K-Nearest Neighbors (simple, intuitive algorithm)
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
knn_preds = knn.predict(X_test)
knn_acc = accuracy_score(y_test, knn_preds)

# Model B: Decision Tree (another simple, interpretable algorithm)
tree = DecisionTreeClassifier(max_depth=3, random_state=42)
tree.fit(X_train, y_train)
tree_preds = tree.predict(X_test)
tree_acc = accuracy_score(y_test, tree_preds)

print(f"\nK-Nearest Neighbors Accuracy: {knn_acc:.2%}")
print(f"Decision Tree Accuracy:       {tree_acc:.2%}")

print("\n--- KNN Classification Report ---")
print(classification_report(y_test, knn_preds))

print("--- Decision Tree Classification Report ---")
print(classification_report(y_test, tree_preds))

# -------------------------------------------------------------------
# STEP 4: Visualize Results (Confusion Matrix)
# -------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, preds, title in [
    (axes[0], knn_preds, "KNN Confusion Matrix"),
    (axes[1], tree_preds, "Decision Tree Confusion Matrix"),
]:
    cm = confusion_matrix(y_test, preds, labels=iris.target_names)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=iris.target_names, yticklabels=iris.target_names, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

plt.tight_layout()
plt.savefig("/home/claude/confusion_matrices.png", dpi=100, bbox_inches="tight")
plt.close()
print("\n[Saved] confusion_matrices.png - shows correct vs incorrect predictions")

# -------------------------------------------------------------------
# STEP 5: Try It Yourself - Predict a New Sample
# -------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 5: PREDICTING A NEW SAMPLE")
print("=" * 60)

new_flower = [[5.1, 3.5, 1.4, 0.2]]  # sepal_len, sepal_wid, petal_len, petal_wid
prediction = knn.predict(new_flower)
print(f"New flower measurements: {new_flower[0]}")
print(f"Predicted species (KNN): {prediction[0]}")

print("\nProject complete. Two PNG files were generated for visual analysis.")
