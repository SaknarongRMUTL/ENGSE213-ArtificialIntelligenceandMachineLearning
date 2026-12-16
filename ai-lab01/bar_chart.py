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

f1_score = np.array([0.8972, 0.8955, 0.8938, 0.8933, 0.8916, 0.8916, 0.8905, 0.8900, 0.8895])
roc_auc  = np.array([0.9904, 0.9913, 0.9901, 0.9905, 0.9907, 0.9867, 0.9903, 0.9900, 0.9906])
pr_auc   = np.array([0.8370, 0.8687, 0.8110, 0.8462, 0.8503, 0.7571, 0.8537, 0.8489, 0.8409])
mcc      = np.array([0.8908, 0.8895, 0.8883, 0.8872, 0.8861, 0.8861, 0.8840, 0.8829, 0.8803])

tp = np.array([179, 180, 181, 180, 181, 181, 179, 178, 173])
fn = np.array([2,   1,   0,   1,   0,   0,   2,   3,   8])
fp = np.array([39,  41,  43,  42,  44,  44,  42,  41,  35])
tn = np.array([1794, 1792, 1790, 1791, 1789, 1789, 1791, 1792, 1798])

x = np.arange(len(models))
width = 0.2

# Print confusion matrix summary to terminal
print("=== Confusion Matrix Summary ===")
print(f"{'Model':20s} | {'TP':>4s} | {'FN':>4s} | {'FP':>4s} | {'TN':>5s} | {'Total':>5s}")
print("-" * 55)
for i in range(len(models)):
    label = models[i].replace("\n", " ")
    total = tp[i] + fn[i] + fp[i] + tn[i]
    print(f"{label:20s} | {tp[i]:4d} | {fn[i]:4d} | {fp[i]:4d} | {tn[i]:5d} | {total:5d}")

# Create figure with 2 subplots (Grouped Bar Charts)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 9.5))

# Subplot 1: Evaluation Metrics (Grouped Bar Chart)
ax1.bar(x - 1.5 * width, f1_score, width, label="F1-Score", color="#1f77b4")
ax1.bar(x - 0.5 * width, roc_auc,  width, label="ROC-AUC", color="#ff7f0e")
ax1.bar(x + 0.5 * width, pr_auc,   width, label="PR-AUC (PR Curve)", color="#2ca02c")
ax1.bar(x + 1.5 * width, mcc,      width, label="MCC", color="#d62728")

ax1.set_title("Grouped Bar Chart: Performance Metrics Comparison of ML Models (Testing Set)", fontsize=14, fontweight="bold")
ax1.set_ylabel("Score", fontsize=11)
ax1.set_xticks(x)
ax1.set_xticklabels(models, fontsize=9)
ax1.set_ylim(0.70, 1.03)
ax1.grid(axis="y", linestyle="--", alpha=0.6)
ax1.legend(loc="upper right", ncol=4, fontsize=9)

# Subplot 2: Confusion Matrix Values (Grouped Bar Chart)
b_tp = ax2.bar(x - 1.5 * width, tp, width, label="TP", color="#2ca02c")
b_fn = ax2.bar(x - 0.5 * width, fn, width, label="FN", color="#d62728")
b_fp = ax2.bar(x + 0.5 * width, fp, width, label="FP", color="#ff7f0e")
b_tn = ax2.bar(x + 1.5 * width, tn, width, label="TN", color="#1f77b4")

for bars in (b_tp, b_fn, b_fp, b_tn):
    ax2.bar_label(bars, fontsize=7, padding=2)

ax2.set_title("Grouped Bar Chart: Confusion Matrix Values (TP, FN, FP, TN) by Model", fontsize=14, fontweight="bold")
ax2.set_xlabel("Machine Learning Models", fontsize=11)
ax2.set_ylabel("Count", fontsize=11)
ax2.set_xticks(x)
ax2.set_xticklabels(models, fontsize=9)
ax2.set_ylim(0, 2150)
ax2.grid(axis="y", linestyle="--", alpha=0.6)
ax2.legend(loc="upper right", ncol=4, fontsize=9)

plt.tight_layout()
plt.show()
