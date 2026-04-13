# ============================================================
# EXPERIMENT 6: Bot Detection
# Technique: Isolation Forest (Anomaly) + KNN + Random Forest
# Dataset: datasets/bot_data.csv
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

from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_curve, auc, f1_score)

# ── Utility: pure-matplotlib confusion-matrix heatmap ───────
def plot_cm(ax, cm, labels, title, cmap='Oranges'):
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
print("  EXPERIMENT 6: BOT DETECTION")
print("=" * 60)

# ─────────────────────────────────────────────
# 1. LOAD & EXPLORE
# ─────────────────────────────────────────────
df = pd.read_csv("datasets/bot_data.csv")
print(f"\n📊 Dataset shape : {df.shape}")
print(f"   Human (0)     : {(df['label'] == 0).sum()}")
print(f"   Bot   (1)     : {(df['label'] == 1).sum()}")
print("\n🔍 Sample rows:")
print(df.head(8).to_string(index=False))
print("\n📈 Statistics:")
print(df.describe().round(2).to_string())

# ─────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────
df['req_session_ratio'] = df['requests_per_sec'] / (df['session_time'] + 1)
df['click_req_ratio']   = df['clicks'] / (df['requests_per_sec'] + 1)

features = ['requests_per_sec', 'session_time', 'clicks',
            'req_session_ratio', 'click_req_ratio']
X = df[features].values
y = df['label'].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.25, random_state=42, stratify=y)

# ─────────────────────────────────────────────
# 3A. ISOLATION FOREST (Unsupervised)
# ─────────────────────────────────────────────
iso = IsolationForest(contamination=0.5, random_state=42, n_estimators=200)
iso.fit(X_scaled)
iso_pred_raw = iso.predict(X_test)
iso_pred     = np.where(iso_pred_raw == -1, 1, 0)
iso_scores   = -iso.score_samples(X_test)

iso_acc = accuracy_score(y_test, iso_pred)
iso_f1  = f1_score(y_test, iso_pred)
print(f"\n🔍 Isolation Forest (Anomaly Detection)")
print(f"   Accuracy : {iso_acc*100:.2f}%  |  F1: {iso_f1:.3f}")
print(classification_report(y_test, iso_pred, target_names=["Human", "Bot"]))

# ─────────────────────────────────────────────
# 3B. KNN CLASSIFIER (Supervised)
# ─────────────────────────────────────────────
knn = KNeighborsClassifier(n_neighbors=5, metric='euclidean')
knn.fit(X_train, y_train)
knn_pred = knn.predict(X_test)
knn_prob = knn.predict_proba(X_test)[:, 1]
knn_acc  = accuracy_score(y_test, knn_pred)
print(f"\n🤖 KNN Classifier (k=5)")
print(f"   Accuracy : {knn_acc*100:.2f}%")
print(classification_report(y_test, knn_pred, target_names=["Human", "Bot"]))

# ─────────────────────────────────────────────
# 3C. RANDOM FOREST (Supervised)
# ─────────────────────────────────────────────
rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_prob = rf.predict_proba(X_test)[:, 1]
rf_acc  = accuracy_score(y_test, rf_pred)
print(f"\n🌲 Random Forest Classifier")
print(f"   Accuracy : {rf_acc*100:.2f}%")
print(classification_report(y_test, rf_pred, target_names=["Human", "Bot"]))

# ─────────────────────────────────────────────
# 4. VISUALISATIONS
# ─────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle("Experiment 6 – Bot Detection", fontsize=14, fontweight='bold')

# Panel A – Requests/sec vs Session Time scatter
colors_map = ['#2ecc71' if l == 0 else '#e74c3c' for l in df['label']]
axes[0, 0].scatter(df['requests_per_sec'], df['session_time'],
                   c=colors_map, alpha=0.75, edgecolors='white', s=80)
axes[0, 0].set_title("Requests/sec vs Session Time")
axes[0, 0].set_xlabel("Requests per Second")
axes[0, 0].set_ylabel("Session Time (s)")
axes[0, 0].legend(handles=[Patch(color='#2ecc71', label='Human'),
                             Patch(color='#e74c3c', label='Bot')])

# Panel B – Feature importances (RF)
fi_df = pd.DataFrame({'Feature': features,
                       'Importance': rf.feature_importances_})\
          .sort_values('Importance', ascending=True)
axes[0, 1].barh(fi_df['Feature'], fi_df['Importance'],
                color='#3498db', edgecolor='white')
axes[0, 1].set_title("Feature Importances (Random Forest)")
axes[0, 1].set_xlabel("Importance")

# Panel C – Confusion matrix (RF)
cm_rf = confusion_matrix(y_test, rf_pred)
plot_cm(axes[1, 0], cm_rf, ['Human', 'Bot'], "Confusion Matrix – Random Forest", cmap='Oranges')

# Panel D – ROC curves
for label, prob, color in [
    ("KNN", knn_prob, '#3498db'),
    ("Random Forest", rf_prob, '#e67e22'),
    ("Isolation Forest", iso_scores, '#9b59b6')]:
    fpr, tpr, _ = roc_curve(y_test, prob)
    roc_auc     = auc(fpr, tpr)
    axes[1, 1].plot(fpr, tpr, color=color, lw=2,
                    label=f"{label} (AUC={roc_auc:.3f})")
axes[1, 1].plot([0, 1], [0, 1], 'k--')
axes[1, 1].set_title("ROC Curves")
axes[1, 1].set_xlabel("FPR"); axes[1, 1].set_ylabel("TPR")
axes[1, 1].legend()

plt.tight_layout()
plt.savefig("exp6_results.png", dpi=150, bbox_inches='tight')
plt.close('all')
print("\n✅ Plot saved → exp6_results.png")

# ─────────────────────────────────────────────
# 5. LIVE BOT DETECTION
# ─────────────────────────────────────────────
print("\n🤖 Live Bot Detector  (Random Forest)")
print("-" * 60)
sessions = [
    {"req": 2,  "time": 300, "clicks": 20},
    {"req": 55, "time": 8,   "clicks": 2},
    {"req": 5,  "time": 200, "clicks": 30},
    {"req": 80, "time": 3,   "clicks": 1},
    {"req": 4,  "time": 260, "clicks": 25},
]
for s in sessions:
    rsr  = s['req'] / (s['time'] + 1)
    crr  = s['clicks'] / (s['req'] + 1)
    vec  = scaler.transform([[s['req'], s['time'], s['clicks'], rsr, crr]])
    pred = rf.predict(vec)[0]
    prob = rf.predict_proba(vec)[0][1]
    tag  = "🔴 BOT  " if pred == 1 else "🟢 HUMAN"
    print(f"  {tag}  ({prob*100:5.1f}%)  "
          f"req/s={s['req']:3d}  session={s['time']:4d}s  clicks={s['clicks']:3d}")

print("\n✅ Experiment 6 complete!\n")
