# ============================================================
# EXPERIMENT 7: Model Stealing Attack Detection
# Technique: Statistical Analysis + Decision Boundary Probing
# Dataset: AUTO-GENERATED (no file required)
# ============================================================

import os, sys, warnings
warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"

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

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_curve, auc)

# ── Utility: pure-matplotlib confusion-matrix heatmap ───────
def plot_cm(ax, cm, labels, title, cmap='Reds'):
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
print("  EXPERIMENT 7: MODEL STEALING ATTACK DETECTION")
print("=" * 60)

print("""
📖 Scenario:
   A Victim Model (VM) is deployed as a black-box API.
   An Attacker queries the VM with crafted/random inputs,
   collects the soft-label responses, and trains a
   Surrogate/Stolen Model (SM) to mimic the VM.

   We measure:
     • Fidelity  : how closely SM replicates VM predictions
     • Agreement : prediction agreement rate on held-out data
     • Detection : can we detect the stealing by query pattern analysis?
""")

np.random.seed(42)

# ─────────────────────────────────────────────
# 2. BUILD VICTIM MODEL
# ─────────────────────────────────────────────
X_real, y_real = make_classification(
    n_samples=1000, n_features=10, n_informative=6,
    n_redundant=2, random_state=42)

scaler = StandardScaler()
X_real_s = scaler.fit_transform(X_real)

X_train_v, X_test, y_train_v, y_test = train_test_split(
    X_real_s, y_real, test_size=0.2, random_state=42)

victim_model = GradientBoostingClassifier(n_estimators=150, max_depth=4,
                                           learning_rate=0.1, random_state=42)
victim_model.fit(X_train_v, y_train_v)

vm_acc = accuracy_score(y_test, victim_model.predict(X_test))
print(f"✅ Victim Model trained — Accuracy: {vm_acc*100:.2f}%")

# ─────────────────────────────────────────────
# 3. SIMULATE STEALING ATTACK
# ─────────────────────────────────────────────
def simulate_attack(victim, scaler, n_queries=500):
    np.random.seed(99)
    random_queries   = np.random.randn(n_queries // 2, 10)
    boundary_queries = np.random.randn(n_queries // 2, 10) * 0.3
    all_queries      = np.vstack([random_queries, boundary_queries])
    all_queries_s    = scaler.transform(all_queries)
    soft_labels      = victim.predict_proba(all_queries_s)[:, 1]
    hard_labels      = (soft_labels >= 0.5).astype(int)
    return all_queries_s, soft_labels, hard_labels

print("\n🎯 Attacker begins model stealing…")
steal_budgets = [100, 200, 300, 500]
fidelities    = []
sm_accs       = []

for budget in steal_budgets:
    X_steal, _, y_steal = simulate_attack(victim_model, scaler, n_queries=budget)
    surrogate = LogisticRegression(max_iter=1000, random_state=42)
    surrogate.fit(X_steal, y_steal)
    vm_test_pred = victim_model.predict(X_test)
    sm_test_pred = surrogate.predict(X_test)
    fidelity = accuracy_score(vm_test_pred, sm_test_pred)
    sm_acc   = accuracy_score(y_test, sm_test_pred)
    fidelities.append(fidelity)
    sm_accs.append(sm_acc)
    print(f"   Budget={budget:4d} queries  →  "
          f"Fidelity: {fidelity*100:.2f}%  |  Surrogate Acc: {sm_acc*100:.2f}%")

X_steal_best, _, y_steal_best = simulate_attack(victim_model, scaler, n_queries=500)
surrogate_best = LogisticRegression(max_iter=1000, random_state=42)
surrogate_best.fit(X_steal_best, y_steal_best)

# ─────────────────────────────────────────────
# 4. DETECTION MECHANISM
# ─────────────────────────────────────────────
print("\n🛡  Detection System: Anomaly-Based Query Monitor")

def generate_legit_queries(n=500):
    np.random.seed(10)
    return np.random.randn(n, 10) * 1.5 + 0.5

legit_queries  = generate_legit_queries(500)
attack_queries = X_steal_best

# Detection meta-classifier
np.random.seed(42)
def gen_batch_features(n_batches=200, is_attack=False):
    rows = []
    for _ in range(n_batches):
        q = (np.random.randn(50, 10) * 0.3 if is_attack
             else np.random.randn(50, 10) * 1.5 + 0.5)
        rows.append([np.mean(np.linalg.norm(q, axis=1)),
                     np.std(np.linalg.norm(q, axis=1)),
                     np.std(q)])
    return np.array(rows)

X_det = np.vstack([gen_batch_features(200, False), gen_batch_features(200, True)])
y_det = np.array([0] * 200 + [1] * 200)

Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(X_det, y_det,
                                                test_size=0.25, random_state=42)
detector = RandomForestClassifier(n_estimators=100, random_state=42)
detector.fit(Xd_tr, yd_tr)
det_acc = accuracy_score(yd_te, detector.predict(Xd_te))
print(f"\n🔍 Stealing Detector Accuracy : {det_acc*100:.2f}%")
print(classification_report(yd_te, detector.predict(Xd_te),
                            target_names=["Legit", "Stealing"]))

# ─────────────────────────────────────────────
# 5. VISUALISATIONS
# ─────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle("Experiment 7 – Model Stealing Attack Detection", fontsize=14, fontweight='bold')

# Panel A – Fidelity vs Query Budget
axes[0, 0].plot(steal_budgets, [f * 100 for f in fidelities],
                'o-', color='#e74c3c', lw=2, markersize=8, label='Fidelity')
axes[0, 0].plot(steal_budgets, [a * 100 for a in sm_accs],
                's--', color='#3498db', lw=2, markersize=8, label='Surrogate Acc')
axes[0, 0].axhline(y=vm_acc * 100, color='#2ecc71', linestyle=':', lw=2,
                   label=f'Victim Acc ({vm_acc*100:.1f}%)')
axes[0, 0].set_title("Model Stealing: Fidelity vs Query Budget")
axes[0, 0].set_xlabel("Number of Queries"); axes[0, 0].set_ylabel("Accuracy / Fidelity (%)")
axes[0, 0].legend(); axes[0, 0].grid(True, alpha=0.3)

# Panel B – Query norm distributions
legit_norms  = np.linalg.norm(legit_queries, axis=1)
attack_norms = np.linalg.norm(attack_queries, axis=1)
axes[0, 1].hist(legit_norms,  bins=20, alpha=0.7,
                color='#2ecc71', label='Legitimate', density=True)
axes[0, 1].hist(attack_norms, bins=20, alpha=0.7,
                color='#e74c3c', label='Stealing Attack', density=True)
axes[0, 1].set_title("Query L2-Norm Distribution")
axes[0, 1].set_xlabel("L2 Norm"); axes[0, 1].set_ylabel("Density")
axes[0, 1].legend()

# Panel C – Victim vs Surrogate probability agreement
vm_probs = victim_model.predict_proba(X_test)[:, 1]
sm_probs = surrogate_best.predict_proba(X_test)[:, 1]
axes[1, 0].scatter(vm_probs, sm_probs, alpha=0.5,
                   color='#9b59b6', edgecolors='white', s=40)
axes[1, 0].plot([0, 1], [0, 1], 'k--', lw=1.5, label='Perfect Agreement')
corr = np.corrcoef(vm_probs, sm_probs)[0, 1]
axes[1, 0].set_title(f"Victim vs Surrogate Predictions (r={corr:.3f})")
axes[1, 0].set_xlabel("Victim Model Probability")
axes[1, 0].set_ylabel("Surrogate Probability")
axes[1, 0].legend()

# Panel D – Detector confusion matrix (pure matplotlib)
cm_det = confusion_matrix(yd_te, detector.predict(Xd_te))
plot_cm(axes[1, 1], cm_det, ['Legit', 'Stealing'],
        "Stealing Detector Confusion Matrix", cmap='Reds')

plt.tight_layout()
plt.savefig("exp7_results.png", dpi=150, bbox_inches='tight')
plt.close('all')
print("\n✅ Plot saved → exp7_results.png")

# ─────────────────────────────────────────────
# 6. DEFENCE SUMMARY
# ─────────────────────────────────────────────
print("""
╔══════════════════════════════════════════════════════════╗
║           MODEL STEALING DEFENCE STRATEGIES             ║
╠══════════════════════════════════════════════════════════╣
║  1. Rate Limiting       — cap queries per user/IP       ║
║  2. Output Perturbation — add noise to soft labels      ║
║  3. Watermarking        — embed traceable patterns      ║
║  4. Query Monitoring    — anomaly-detect query batches  ║
║  5. Confidence Rounding — return only top-1 class       ║
║  6. PATE Framework      — privacy-preserving ensembles  ║
╚══════════════════════════════════════════════════════════╝
""")

print("✅ Experiment 7 complete!\n")
