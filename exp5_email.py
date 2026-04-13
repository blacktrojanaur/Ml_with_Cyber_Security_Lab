# ============================================================
# EXPERIMENT 5: Email Phishing / Monitoring
# Technique: TF-IDF + Multiple Classifiers + Ensemble Voting
# Dataset: datasets/email.csv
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
from sklearn.svm import LinearSVC
from sklearn.ensemble import VotingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_curve, auc)

# ── Utility: pure-matplotlib confusion-matrix heatmap ───────
def plot_cm(ax, cm, labels, title, cmap='Purples'):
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
print("  EXPERIMENT 5: EMAIL PHISHING DETECTION")
print("=" * 60)

# ─────────────────────────────────────────────
# 1. LOAD & EXPLORE
# ─────────────────────────────────────────────
df = pd.read_csv("datasets/email.csv")
print(f"\n📊 Dataset shape    : {df.shape}")
print(f"   Legitimate (0)    : {(df['label'] == 0).sum()}")
print(f"   Phishing   (1)    : {(df['label'] == 1).sum()}")
print("\n🔍 Sample emails:")
print(df.head(8).to_string(index=False))

# ─────────────────────────────────────────────
# 2. PREPARE FEATURES
# ─────────────────────────────────────────────
df['email_len']     = df['email'].apply(len)
df['word_count']    = df['email'].apply(lambda x: len(x.split()))
df['urgency_words'] = df['email'].str.lower().str.count(
    r'\b(urgent|now|immediately|click|win|free|verify|claim|reward)\b')

print("\n📐 Engineered features (sample):")
print(df[['email', 'email_len', 'word_count', 'urgency_words', 'label']].head(6).to_string(index=False))

X_text = df['email']
y = df['label'].values

tfidf = TfidfVectorizer(stop_words='english', max_features=2000, ngram_range=(1, 2))
X = tfidf.fit_transform(X_text)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)

# ─────────────────────────────────────────────
# 3. TRAIN INDIVIDUAL MODELS
# ─────────────────────────────────────────────
nb  = MultinomialNB(alpha=0.5)
lr  = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
svc = CalibratedClassifierCV(LinearSVC(max_iter=2000, random_state=42))

individual_models = {"Naive Bayes": nb, "Logistic Regression": lr, "Linear SVC": svc}
results = {}

for name, model in individual_models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    acc    = accuracy_score(y_test, y_pred)
    results[name] = {"model": model, "y_pred": y_pred,
                     "y_prob": y_prob, "acc": acc}
    print(f"\n🤖 {name}  –  Accuracy: {acc*100:.2f}%")
    print(classification_report(y_test, y_pred, target_names=["Legit", "Phish"]))

# ─────────────────────────────────────────────
# 4. ENSEMBLE VOTING
# ─────────────────────────────────────────────
ensemble = VotingClassifier(
    estimators=[('nb', nb), ('lr', lr), ('svc', svc)],
    voting='soft')
ensemble.fit(X_train, y_train)
ens_pred = ensemble.predict(X_test)
ens_prob = ensemble.predict_proba(X_test)[:, 1]
ens_acc  = accuracy_score(y_test, ens_pred)
results["Ensemble (Voting)"] = {"model": ensemble, "y_pred": ens_pred,
                                 "y_prob": ens_prob, "acc": ens_acc}
print(f"\n🗳  Ensemble (Soft Voting)  –  Accuracy: {ens_acc*100:.2f}%")
print(classification_report(y_test, ens_pred, target_names=["Legit", "Phish"]))

# ─────────────────────────────────────────────
# 5. VISUALISATIONS
# ─────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle("Experiment 5 – Email Phishing Detection", fontsize=14, fontweight='bold')

# Panel A – Model accuracy comparison
names = list(results.keys())
accs  = [results[n]['acc'] * 100 for n in names]
bar_colors = ['#3498db', '#2ecc71', '#e67e22', '#9b59b6']
axes[0, 0].bar(names, accs, color=bar_colors, edgecolor='white')
axes[0, 0].set_ylim(0, 110)
axes[0, 0].set_title("Model Accuracy Comparison")
axes[0, 0].set_ylabel("Accuracy (%)")
axes[0, 0].tick_params(axis='x', rotation=20)
for i, v in enumerate(accs):
    axes[0, 0].text(i, v + 1, f"{v:.1f}%", ha='center', fontsize=9, fontweight='bold')

# Panel B – Urgency words distribution
bins = range(0, int(df['urgency_words'].max()) + 2)
axes[0, 1].hist(df[df['label'] == 0]['urgency_words'], bins=bins, alpha=0.7,
                color='#2ecc71', label='Legitimate')
axes[0, 1].hist(df[df['label'] == 1]['urgency_words'], bins=bins, alpha=0.7,
                color='#e74c3c', label='Phishing')
axes[0, 1].set_title("Urgency Word Count Distribution")
axes[0, 1].set_xlabel("Urgency Words"); axes[0, 1].set_ylabel("Count")
axes[0, 1].legend()

# Panel C – Confusion matrix (ensemble)
cm = confusion_matrix(y_test, ens_pred)
plot_cm(axes[1, 0], cm, ['Legit', 'Phish'], "Confusion Matrix – Ensemble", cmap='Purples')

# Panel D – ROC curves (all models)
roc_colors = ['#3498db', '#2ecc71', '#e67e22', '#9b59b6']
for (name, res), color in zip(results.items(), roc_colors):
    fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
    roc_auc     = auc(fpr, tpr)
    axes[1, 1].plot(fpr, tpr, color=color, lw=2,
                    label=f"{name} (AUC={roc_auc:.2f})")
axes[1, 1].plot([0, 1], [0, 1], 'k--')
axes[1, 1].set_title("ROC Curves – All Models")
axes[1, 1].set_xlabel("FPR"); axes[1, 1].set_ylabel("TPR")
axes[1, 1].legend(fontsize=8)

plt.tight_layout()
plt.savefig("exp5_results.png", dpi=150, bbox_inches='tight')
plt.close('all')
print("\n✅ Plot saved → exp5_results.png")

# ─────────────────────────────────────────────
# 6. LIVE EMAIL SCANNING
# ─────────────────────────────────────────────
print("\n📧 Live Email Scanner  (Ensemble Model)")
print("-" * 60)
test_emails = [
    "Verify your account now or it will be suspended",
    "Meeting at 5 pm in the conference room",
    "Click here to claim your FREE prize immediately",
    "Please find attached the quarterly financial report",
    "URGENT: Your password will expire — reset it NOW",
    "Thanks for joining our team outing last Friday"
]
for em in test_emails:
    vec  = tfidf.transform([em])
    pred = ensemble.predict(vec)[0]
    prob = ensemble.predict_proba(vec)[0][1]
    tag  = "🔴 PHISHING" if pred == 1 else "🟢 LEGIT   "
    print(f"  {tag}  ({prob*100:5.1f}%)  »  {em[:55]}")

print("\n✅ Experiment 5 complete!\n")
