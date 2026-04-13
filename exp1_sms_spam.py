# ============================================================
# EXPERIMENT 1: SMS Spam Detection
# Technique: TF-IDF + Naive Bayes / Logistic Regression
# Dataset: datasets/spam.csv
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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_curve, auc)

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

# ─────────────────────────────────────────────
# 1. LOAD & EXPLORE DATA
# ─────────────────────────────────────────────
print("=" * 60)
print("  EXPERIMENT 1: SMS SPAM DETECTION")
print("=" * 60)

df = pd.read_csv("datasets/spam.csv")

if 'v1' in df.columns:
    df = df[['v1', 'v2']].rename(columns={'v1': 'label', 'v2': 'message'})

df = df[['label', 'message']].dropna()
df['label_enc'] = (df['label'].str.lower() == 'spam').astype(int)

print(f"\n📊 Dataset shape : {df.shape}")
print(f"   Ham  messages : {(df['label_enc'] == 0).sum()}")
print(f"   Spam messages : {(df['label_enc'] == 1).sum()}")
print("\n🔍 Sample rows:")
print(df.head(5).to_string(index=False))

# ─────────────────────────────────────────────
# 2. FEATURE EXTRACTION (TF-IDF)
# ─────────────────────────────────────────────
tfidf = TfidfVectorizer(stop_words='english', max_features=3000)
X = tfidf.fit_transform(df['message'])
y = df['label_enc']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)

print(f"\n✂  Train size : {X_train.shape[0]}  |  Test size : {X_test.shape[0]}")

# ─────────────────────────────────────────────
# 3. TRAIN MODELS
# ─────────────────────────────────────────────
models = {
    "Naive Bayes"        : MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42)
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred  = model.predict(X_test)
    y_prob  = model.predict_proba(X_test)[:, 1]
    acc     = accuracy_score(y_test, y_pred)
    results[name] = {"model": model, "y_pred": y_pred,
                     "y_prob": y_prob, "acc": acc}
    print(f"\n🤖 {name}")
    print(f"   Accuracy : {acc * 100:.2f}%")
    print(classification_report(y_test, y_pred, target_names=["Ham", "Spam"]))

# ─────────────────────────────────────────────
# 4. VISUALISATIONS (3-panel)
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Experiment 1 – SMS Spam Detection", fontsize=14, fontweight='bold')

# Panel A – Class distribution
counts = df['label'].value_counts()
axes[0].bar(counts.index, counts.values,
            color=['#2ecc71', '#e74c3c'], edgecolor='white', linewidth=1.5)
axes[0].set_title("Class Distribution"); axes[0].set_ylabel("Count")
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 0.5, str(v), ha='center', fontweight='bold')

# Panel B – Confusion matrix (best model)
best_name = max(results, key=lambda n: results[n]['acc'])
cm = confusion_matrix(y_test, results[best_name]['y_pred'])
plot_cm(axes[1], cm, ['Ham', 'Spam'],
        f"Confusion Matrix ({best_name})", cmap='Blues')

# Panel C – ROC curves
for name, res in results.items():
    fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
    roc_auc     = auc(fpr, tpr)
    axes[2].plot(fpr, tpr, lw=2, label=f"{name} (AUC={roc_auc:.2f})")
axes[2].plot([0, 1], [0, 1], 'k--')
axes[2].set_title("ROC Curves")
axes[2].set_xlabel("FPR"); axes[2].set_ylabel("TPR")
axes[2].legend()

plt.tight_layout()
plt.savefig("exp1_results.png", dpi=150, bbox_inches='tight')
plt.close('all')
print("\n✅ Plot saved → exp1_results.png")

# ─────────────────────────────────────────────
# 5. LIVE PREDICTIONS
# ─────────────────────────────────────────────
test_msgs = [
    "Congratulations! You have won a free prize, claim now!",
    "Hey, are we still meeting at 6 pm today?",
    "URGENT: Your account will be suspended, verify immediately",
    "Can you send me the project report please?"
]
best_model = results[best_name]['model']
print(f"\n🔮 Live Predictions (using {best_name}):")
print("-" * 55)
for msg in test_msgs:
    vec  = tfidf.transform([msg])
    pred = best_model.predict(vec)[0]
    prob = best_model.predict_proba(vec)[0][1]
    tag  = "🔴 SPAM" if pred == 1 else "🟢 HAM "
    print(f"  {tag}  ({prob*100:5.1f}%)  »  {msg[:50]}")

print("\n✅ Experiment 1 complete!\n")
