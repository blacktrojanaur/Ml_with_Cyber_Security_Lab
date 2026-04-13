# ============================================================
# EXPERIMENT 3: SOC Alert Analysis (Intrusion Detection)
# Technique: Decision Tree + SVM
# Dataset: datasets/alerts.csv
# ============================================================

import os, sys, warnings
warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.exceptions import ConvergenceWarning, UndefinedMetricWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_curve, auc,
                             precision_recall_curve, average_precision_score)

# ── Utility: pure-matplotlib confusion-matrix heatmap ───────
def plot_cm(ax, cm, labels, title, cmap='Blues'):
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.get_cmap(cmap))
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ticks = range(len(labels))
    ax.set_xticks(ticks); ax.set_xticklabels(labels)
    ax.set_yticks(ticks); ax.set_yticklabels(labels)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                    color='white' if cm[i, j] > thresh else 'black',
                    fontsize=13, fontweight='bold')
    ax.set_title(title); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")

# ── Utility: pure-matplotlib correlation heatmap ────────────
def plot_corr(ax, corr, title):
    im = ax.imshow(corr.values, interpolation='nearest', cmap='coolwarm',
                   vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    labels = list(corr.columns)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha='center', va='center',
                    fontsize=9, color='black')
    ax.set_title(title)

print("=" * 60)
print("  EXPERIMENT 3: SOC ALERT ANALYSIS")
print("=" * 60)

# ─────────────────────────────────────────────
# 1. LOAD & EXPLORE
# ─────────────────────────────────────────────
df = pd.read_csv("datasets/alerts.csv")
print(f"\n📊 Dataset shape : {df.shape}")
print(f"   Normal  (0)   : {(df['label'] == 0).sum()}")
print(f"   Attack  (1)   : {(df['label'] == 1).sum()}")
print("\n🔍 Sample rows:")
print(df.head(8).to_string(index=False))
print("\n📈 Statistics:")
print(df.describe().round(2).to_string())

# ─────────────────────────────────────────────
# 2. PREPARE FEATURES
# ─────────────────────────────────────────────
features = ['duration', 'protocol', 'flag']
X = df[features].values
y = df['label'].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.25, random_state=42, stratify=y)

# ─────────────────────────────────────────────
# 3. TRAIN MODELS
# ─────────────────────────────────────────────
models = {
    "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    "SVM (RBF)"    : SVC(kernel='rbf', probability=True, random_state=42)
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    acc    = accuracy_score(y_test, y_pred)
    results[name] = {"model": model, "y_pred": y_pred,
                     "y_prob": y_prob, "acc": acc}
    print(f"\n🤖 {name}  –  Accuracy: {acc*100:.2f}%")
    print(classification_report(y_test, y_pred, target_names=["Normal", "Attack"]))

# ─────────────────────────────────────────────
# 4. VISUALISATIONS
# ─────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle("Experiment 3 – SOC Alert Analysis", fontsize=14, fontweight='bold')

# Panel A – Duration distribution
axes[0, 0].hist(df[df['label'] == 0]['duration'], bins=15, alpha=0.7,
                color='#2ecc71', label='Normal')
axes[0, 0].hist(df[df['label'] == 1]['duration'], bins=15, alpha=0.7,
                color='#e74c3c', label='Attack')
axes[0, 0].set_title("Duration Distribution by Class")
axes[0, 0].set_xlabel("Duration"); axes[0, 0].set_ylabel("Count")
axes[0, 0].legend()

# Panel B – Correlation heatmap (pure matplotlib)
corr = df.corr(numeric_only=True)
plot_corr(axes[0, 1], corr, "Feature Correlation Matrix")

# Panels C & D – Confusion matrices
for idx, (name, res) in enumerate(results.items()):
    cm = confusion_matrix(y_test, res['y_pred'])
    plot_cm(axes[1, idx], cm, ['Normal', 'Attack'],
            f"Confusion Matrix – {name}", cmap='Blues')

plt.tight_layout()
plt.savefig("exp3_results.png", dpi=150, bbox_inches='tight')
plt.close('all')

# ROC + PR curves (separate figure)
fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5))
fig2.suptitle("Experiment 3 – ROC & Precision-Recall", fontsize=13, fontweight='bold')
colors = ['#3498db', '#e67e22']
for (name, res), color in zip(results.items(), colors):
    fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
    roc_auc     = auc(fpr, tpr)
    axes2[0].plot(fpr, tpr, color=color, lw=2,
                  label=f"{name} (AUC={roc_auc:.3f})")
    precision, recall, _ = precision_recall_curve(y_test, res['y_prob'])
    ap = average_precision_score(y_test, res['y_prob'])
    axes2[1].plot(recall, precision, color=color, lw=2,
                  label=f"{name} (AP={ap:.3f})")

for ax, title, xl, yl in zip(axes2,
    ["ROC Curve", "Precision-Recall Curve"],
    ["FPR", "Recall"], ["TPR", "Precision"]):
    ax.plot([0, 1], [0, 1], 'k--')
    ax.set_title(title); ax.set_xlabel(xl); ax.set_ylabel(yl)
    ax.legend()

plt.tight_layout()
plt.savefig("exp3_roc.png", dpi=150, bbox_inches='tight')
plt.close('all')
print("\n✅ Plots saved → exp3_results.png | exp3_roc.png")

# ─────────────────────────────────────────────
# 5. ALERT TRIAGE SIMULATION
# ─────────────────────────────────────────────
best_name  = max(results, key=lambda n: results[n]['acc'])
best_model = results[best_name]['model']

print(f"\n🚨 SOC Live Alert Triage  (using {best_name})")
print("-" * 55)
alerts = [
    [12, 1, 0],
    [280, 3, 2],
    [8, 1, 0],
    [350, 2, 1],
]
for al in alerts:
    vec  = scaler.transform([al])
    pred = best_model.predict(vec)[0]
    prob = best_model.predict_proba(vec)[0][1]
    tag  = "🔴 ATTACK" if pred == 1 else "🟢 NORMAL"
    print(f"  dur={al[0]:4d} proto={al[1]} flag={al[2]}  →  "
          f"{tag}  ({prob*100:.1f}% attack probability)")

print("\n✅ Experiment 3 complete!\n")
