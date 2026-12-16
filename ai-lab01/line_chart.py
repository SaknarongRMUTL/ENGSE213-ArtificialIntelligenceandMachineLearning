import matplotlib.pyplot as plt
import numpy as np

# Data: Performance comparison of machine learning models on the testing set
models = [
    "KNN",
    "Gradient\nBoosting",
    "MLP",
    "CatBoost",
    "Logistic\nRegression",
    "SVM\n(RBF)",
    "LightGBM",
    "XGBoost",
    "Random\nForest",
]

model_names_full = [
    "K-Nearest Neighbors",
    "Gradient Boosting",
    "Multi-Layer Perceptron",
    "CatBoost",
    "Logistic Regression",
    "SVM (RBF Kernel)",
    "LightGBM",
    "XGBoost",
    "Random Forest",
]

f1_score = np.array([0.8972, 0.8955, 0.8938, 0.8933, 0.8916, 0.8916, 0.8905, 0.8900, 0.8895])
roc_auc  = np.array([0.9904, 0.9913, 0.9901, 0.9905, 0.9907, 0.9867, 0.9903, 0.9900, 0.9906])
pr_auc   = np.array([0.8370, 0.8687, 0.8110, 0.8462, 0.8503, 0.7571, 0.8537, 0.8489, 0.8409])
mcc      = np.array([0.8908, 0.8895, 0.8883, 0.8872, 0.8861, 0.8861, 0.8840, 0.8829, 0.8803])

tp = np.array([179, 180, 181, 180, 181, 181, 179, 178, 173])
fn = np.array([2,   1,   0,   1,   0,   0,   2,   3,   8])
fp = np.array([39,  41,  43,  42,  44,  44,  42,  41,  35])
tn = np.array([1794, 1792, 1790, 1791, 1789, 1789, 1791, 1792, 1798])

x = np.arange(len(models))

# Print summary to terminal
print("=== Summary of Model Performance Metrics ===")
for name, vals in [("F1-Score", f1_score), ("ROC-AUC", roc_auc), ("PR-AUC", pr_auc), ("MCC", mcc)]:
    max_i = int(np.argmax(vals))
    min_i = int(np.argmin(vals))
    print(f"{name:10s} | Max: {vals[max_i]:.4f} ({model_names_full[max_i]}) | Min: {vals[min_i]:.4f} ({model_names_full[min_i]})")

# Create figure with 2 subplots (Metrics & Confusion Matrix)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9))

# Subplot 1: Evaluation Metrics (Line Chart)
ax1.plot(x, f1_score, marker="o", linewidth=2, color="#1f77b4", label="F1-Score")
ax1.plot(x, roc_auc,  marker="s", linewidth=2, color="#ff7f0e", label="ROC-AUC")
ax1.plot(x, pr_auc,   marker="^", linewidth=2, color="#2ca02c", label="PR-AUC (PR Curve)")
ax1.plot(x, mcc,      marker="d", linewidth=2, color="#d62728", label="MCC")

ax1.set_title("Line Chart: Performance Metrics Comparison of ML Models (Testing Set)", fontsize=14, fontweight="bold")
ax1.set_ylabel("Score", fontsize=11)
ax1.set_xticks(x)
ax1.set_xticklabels(models, fontsize=9)
ax1.set_ylim(0.73, 1.02)
ax1.grid(True, linestyle="--", alpha=0.6)
ax1.legend(loc="lower left", ncol=4, fontsize=9)

# Subplot 2: Confusion Matrix Counts (Line Chart)
ax2.plot(x, tp, marker="o", linewidth=2, color="#2ca02c", label="TP")
ax2.plot(x, fn, marker="s", linewidth=2, color="#d62728", label="FN")
ax2.plot(x, fp, marker="^", linewidth=2, color="#ff7f0e", label="FP")
ax2.plot(x, tn, marker="d", linewidth=2, color="#1f77b4", label="TN")

ax2.set_title("Line Chart: Confusion Matrix Values (TP, FN, FP, TN) by Model", fontsize=14, fontweight="bold")
ax2.set_xlabel("Machine Learning Models", fontsize=11)
ax2.set_ylabel("Count", fontsize=11)
ax2.set_xticks(x)
ax2.set_xticklabels(models, fontsize=9)
ax2.grid(True, linestyle="--", alpha=0.6)
ax2.legend(loc="center right", ncol=4, fontsize=9)

plt.tight_layout()
plt.show()
