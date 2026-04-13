# ============================================================
# ML_Cyber_Lab — Runner Script
# Run all experiments sequentially from this single script
# ============================================================

import subprocess
import sys
import os

experiments = [
    ("Experiment 1", "SMS Spam Detection",            "exp1_sms_spam.py"),
    ("Experiment 2", "Mobile Endpoint Security",      "exp2_mobile_security.py"),
    ("Experiment 3", "SOC Alert Analysis",            "exp3_soc_alerts.py"),
    ("Experiment 4", "Malware Detection",             "exp4_malware.py"),
    ("Experiment 5", "Email Phishing Detection",      "exp5_email.py"),
    ("Experiment 6", "Bot Detection",                 "exp6_bot.py"),
    ("Experiment 7", "Model Stealing Detection",      "exp7_model_stealing.py"),
]

def print_banner(exp_id, title):
    line = "═" * 62
    print(f"\n╔{line}╗")
    print(f"║  🔬 {exp_id}: {title:<52}║")
    print(f"╚{line}╝")

print("╔══════════════════════════════════════════════════════════════╗")
print("║         ML Cybersecurity Lab — Full Suite Runner            ║")
print("╚══════════════════════════════════════════════════════════════╝")

if "--list" in sys.argv:
    print("\nAvailable experiments:")
    for i, (eid, title, _) in enumerate(experiments, 1):
        print(f"  [{i}] {eid}: {title}")
    sys.exit(0)

# Run selected or all
selected = []
for arg in sys.argv[1:]:
    if arg.isdigit() and 1 <= int(arg) <= len(experiments):
        selected.append(int(arg) - 1)

targets = [experiments[i] for i in selected] if selected else experiments

for exp_id, title, script in targets:
    print_banner(exp_id, title)
    if not os.path.exists(script):
        print(f"  ❌ Script not found: {script}")
        continue
    result = subprocess.run(
        [sys.executable, script],
        capture_output=False)
    if result.returncode != 0:
        print(f"\n  ⚠️  {exp_id} finished with errors (code {result.returncode})")
    else:
        print(f"\n  ✅ {exp_id} completed successfully.")

print("\n╔══════════════════════════════════════════════════════════════╗")
print("║  🎉  All selected experiments completed!                    ║")
print("╚══════════════════════════════════════════════════════════════╝\n")
