
ML CYBERSECURITY LAB — README
==============================

FOLDER STRUCTURE
----------------
ML_Cyber_Lab/
│
├── run_all.py                ← Run ALL experiments at once
│
├── exp1_sms_spam.py          ← Exp 1: SMS Spam Detection
├── exp2_mobile_security.py   ← Exp 2: Mobile Endpoint Security
├── exp3_soc_alerts.py        ← Exp 3: SOC Alert Analysis
├── exp4_malware.py           ← Exp 4: Malware Detection
├── exp5_email.py             ← Exp 5: Email Phishing Detection
├── exp6_bot.py               ← Exp 6: Bot Detection
├── exp7_model_stealing.py    ← Exp 7: Model Stealing Detection
│
└── datasets/
    ├── spam.csv
    ├── mobile_data.csv
    ├── alerts.csv
    ├── malware.csv
    ├── email.csv
    └── bot_data.csv


INSTALLATION (run once)
-----------------------
pip install pandas numpy scikit-learn matplotlib seaborn nltk


HOW TO RUN
----------
# Run a single experiment:
python exp1_sms_spam.py

# Run all experiments:
python run_all.py

# Run specific experiments (e.g., 1 and 4 only):
python run_all.py 1 4

# List all experiments:
python run_all.py --list


EXPERIMENT SUMMARY
------------------
Exp 1 — SMS Spam Detection
  Algorithm : TF-IDF + Naive Bayes + Logistic Regression
  Dataset   : datasets/spam.csv
  Output    : Accuracy, ROC curves, live predictions

Exp 2 — Mobile Endpoint Security
  Algorithm : Random Forest Classifier
  Dataset   : datasets/mobile_data.csv
  Features  : CPU, Memory, Network usage
  Output    : Feature importance, confusion matrix, live check

Exp 3 — SOC Alert Analysis (Intrusion Detection)
  Algorithm : Decision Tree + SVM (RBF)
  Dataset   : datasets/alerts.csv
  Output    : ROC, Precision-Recall curves, live alert triage

Exp 4 — Malware Detection
  Algorithm : Gradient Boosting + Random Forest
  Dataset   : datasets/malware.csv
  Features  : File size, entropy, imports (+ derived features)
  Output    : Scanner simulation, feature importance

Exp 5 — Email Phishing Detection
  Algorithm : TF-IDF + NB + LR + LinearSVC + Ensemble Voting
  Dataset   : datasets/email.csv
  Output    : Ensemble accuracy, ROC curves, live scanner

Exp 6 — Bot Detection
  Algorithm : Isolation Forest + KNN + Random Forest
  Dataset   : datasets/bot_data.csv
  Output    : Anomaly scores, comparison plot, live detector

Exp 7 — Model Stealing Attack Detection  [NO DATASET NEEDED]
  Algorithm : GBM victim + LR surrogate + RF detector
  Dataset   : Auto-generated
  Output    : Fidelity curves, query analysis, defence guide


OUTPUT FILES GENERATED
----------------------
Each experiment saves a .png chart in the project root:
  exp1_results.png
  exp2_results.png
  exp3_results.png  +  exp3_roc.png
  exp4_results.png
  exp5_results.png
  exp6_results.png
  exp7_results.png


UPGRADING WITH REAL DATASETS
-----------------------------
Exp 1 : Download "SMS Spam Collection" from Kaggle
        → Replace datasets/spam.csv (keep columns: label, message)

Exp 3 : Use NSL-KDD or CICIDS2017 dataset
        → Map columns: duration, protocol, flag, label

Exp 4 : Use EMBER or VirusTotal dataset
        → Map columns: file_size, entropy, imports, label
