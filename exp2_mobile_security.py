# ============================================================
# EXPERIMENT 2: Mobile Endpoint Security
# Technique: Random Forest Classification
# Dataset: datasets/mobile_data.csv
# ============================================================

import os, sys, warnings
warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from sklearn.exceptions import ConvergenceWarning, UndefinedMetricWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_curve, auc)

# ── Utility: pure-matplotlib confusion-matrix heatmap ───────
def plot_cm(ax, cm, labels, title, cmap='Greens'):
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

print("=" * 60)
print("  EXPERIMENT 2: MOBILE ENDPOINT SECURITY")
print("=" * 60)

# ─────────────────────────────────────────────
# 1. LOAD & EXPLORE
# ─────────────────────────────────────────────
df = pd.read_csv("datasets/mobile_data.csv")
print(f"\n📊 Dataset shape : {df.shape}")
print(f"   Normal  (0)   : {(df['label'] == 0).sum()}")
print(f"   Threat  (1)   : {(df['label'] == 1).sum()}")
print("\n🔍 First 5 rows:")
print(df.head().to_string(index=False))
print("\n📈 Statistics:")
print(df.describe().round(2).to_string())

# ─────────────────────────────────────────────
# 2. PREPARE FEATURES
# ─────────────────────────────────────────────
features = ['cpu', 'memory', 'network']
X = df[features].values
y = df['label'].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.25, random_state=42, stratify=y)

# ─────────────────────────────────────────────
# 3. TRAIN RANDOM FOREST
# ─────────────────────────────────────────────
rf = RandomForestClassifier(n_estimators=100, random_state=42,
                             max_depth=5, min_samples_split=2)
rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)
y_prob = rf.predict_proba(X_test)[:, 1]
acc    = accuracy_score(y_test, y_pred)

print(f"\n🤖 Random Forest Classifier")
print(f"   Accuracy       : {acc * 100:.2f}%")

cv_scores = cross_val_score(rf, X_scaled, y, cv=5, scoring='accuracy')
print(f"   Cross-val (5x) : {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")

print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred, target_names=["Normal", "Threat"]))

# ─────────────────────────────────────────────
# 4. FEATURE IMPORTANCES
# ─────────────────────────────────────────────
importances = rf.feature_importances_
feat_df = pd.DataFrame({'Feature': features, 'Importance': importances})\
            .sort_values('Importance', ascending=False)
print("🏆 Feature Importances:")
print(feat_df.to_string(index=False))

# ─────────────────────────────────────────────
# 5. VISUALISATIONS (4-panel)
# ─────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Experiment 2 – Mobile Endpoint Security", fontsize=14, fontweight='bold')

# Panel A – CPU vs Memory scatter
colors = ['#2ecc71' if l == 0 else '#e74c3c' for l in df['label']]
axes[0, 0].scatter(df['cpu'], df['memory'], c=colors, alpha=0.7, edgecolors='white')
axes[0, 0].set_title("CPU vs Memory")
axes[0, 0].set_xlabel("CPU Usage (%)"); axes[0, 0].set_ylabel("Memory Usage (%)")
axes[0, 0].legend(handles=[Patch(color='#2ecc71', label='Normal'),
                             Patch(color='#e74c3c', label='Threat')])

# Panel B – Feature importances
axes[0, 1].barh(feat_df['Feature'], feat_df['Importance'],
                color=['#3498db', '#9b59b6', '#e67e22'])
axes[0, 1].set_title("Feature Importances"); axes[0, 1].set_xlabel("Importance")

# Panel C – Confusion matrix
cm = confusion_matrix(y_test, y_pred)
plot_cm(axes[1, 0], cm, ['Normal', 'Threat'], "Confusion Matrix", cmap='Greens')

# Panel D – ROC curve
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)
axes[1, 1].plot(fpr, tpr, color='#2980b9', lw=2, label=f'AUC = {roc_auc:.3f}')
axes[1, 1].plot([0, 1], [0, 1], 'k--')
axes[1, 1].set_title("ROC Curve"); axes[1, 1].set_xlabel("FPR")
axes[1, 1].set_ylabel("TPR"); axes[1, 1].legend()

plt.tight_layout()
plt.savefig("exp2_results.png", dpi=150, bbox_inches='tight')
plt.close('all')
print("\n✅ Plot saved → exp2_results.png")

# ─────────────────────────────────────────────
# 6. LIVE SIMULATION
# ─────────────────────────────────────────────
print("\n🔮 Live Endpoint Threat Check:")
print("-" * 45)
samples = [
    [25, 35, 120],
    [92, 97, 940],
    [60, 65, 450],
    [88, 91, 890],
]
labels_map = {0: "🟢 NORMAL", 1: "🔴 THREAT"}
for s in samples:
    vec  = scaler.transform([s])
    pred = rf.predict(vec)[0]
    prob = rf.predict_proba(vec)[0][1]
    print(f"  CPU={s[0]:3d}% MEM={s[1]:3d}% NET={s[2]:4d}  →  "
          f"{labels_map[pred]}  ({prob*100:.1f}% threat probability)")

print("\n✅ Experiment 2 complete!\n")
