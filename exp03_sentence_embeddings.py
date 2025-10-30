#!/usr/bin/env python3
"""
Experiment 03: Sentence-Transformers embeddings + Logistic Regression
Test if semantic embeddings capture author style better than TF-IDF
"""
import pandas as pd
import numpy as np
import pickle
import time
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss
from sentence_transformers import SentenceTransformer
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("EXPERIMENT 03: Sentence-Transformers + Logistic Regression")
print("=" * 80)

# Load data
print("\nLoading data...")
train_df = pd.read_csv('data/train.csv')
test_df = pd.read_csv('data/test.csv')

# Encode labels
le = LabelEncoder()
y = le.fit_transform(train_df['author'])
print(f"Train: {len(train_df)} samples, {len(le.classes_)} classes")
print(f"Test: {len(test_df)} samples")

# Load sentence-transformer model (small, fast, CPU-friendly)
print("\nLoading sentence-transformer model (all-MiniLM-L6-v2)...")
start_time = time.time()
model_st = SentenceTransformer('all-MiniLM-L6-v2')
print(f"Model loaded in {time.time() - start_time:.1f}s")

# Extract embeddings
print("\nExtracting train embeddings...")
start_time = time.time()
X_train_emb = model_st.encode(train_df['text'].tolist(),
                               show_progress_bar=True,
                               batch_size=256,
                               normalize_embeddings=True)
print(f"Train embeddings: {X_train_emb.shape}, extracted in {time.time() - start_time:.1f}s")

print("\nExtracting test embeddings...")
start_time = time.time()
X_test_emb = model_st.encode(test_df['text'].tolist(),
                              show_progress_bar=True,
                              batch_size=256,
                              normalize_embeddings=True)
print(f"Test embeddings: {X_test_emb.shape}, extracted in {time.time() - start_time:.1f}s")

# Cross-validation
print("\n" + "=" * 80)
print("CROSS-VALIDATION (5-fold StratifiedKFold)")
print("=" * 80)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = []
cv_fit_times = []
oof_preds = np.zeros((len(train_df), len(le.classes_)))

for fold, (train_idx, val_idx) in enumerate(cv.split(X_train_emb, y)):
    print(f"\nFold {fold + 1}/5")
    X_tr, X_val = X_train_emb[train_idx], X_train_emb[val_idx]
    y_tr, y_val = y[train_idx], y[val_idx]

    # Train model
    start_time = time.time()
    clf = LogisticRegression(
        C=1.0,
        class_weight='balanced',
        solver='lbfgs',
        max_iter=1000,
        random_state=42
    )
    clf.fit(X_tr, y_tr)
    fit_time = time.time() - start_time

    # Predict
    y_pred_proba = clf.predict_proba(X_val)
    oof_preds[val_idx] = y_pred_proba

    # Evaluate
    fold_score = log_loss(y_val, y_pred_proba)
    cv_scores.append(fold_score)
    cv_fit_times.append(fit_time)

    print(f"  Log loss: {fold_score:.6f}")
    print(f"  Fit time: {fit_time:.2f}s")

# Overall CV performance
mean_score = np.mean(cv_scores)
std_score = np.std(cv_scores, ddof=1)
ci_low = mean_score - 1.96 * std_score / np.sqrt(len(cv_scores))
ci_high = mean_score + 1.96 * std_score / np.sqrt(len(cv_scores))
total_fit_time = np.sum(cv_fit_times)

print("\n" + "=" * 80)
print("CROSS-VALIDATION RESULTS")
print("=" * 80)
print(f"Log loss: {mean_score:.6f} ± {std_score:.6f}")
print(f"95% CI: [{ci_low:.6f}, {ci_high:.6f}]")
print(f"Total fit time: {total_fit_time:.2f}s")

# Compare with exp01 baseline
baseline_score = 0.4299
baseline_ci = [0.4213, 0.4385]
print("\n" + "=" * 80)
print("COMPARISON WITH BASELINE (exp01)")
print("=" * 80)
print(f"exp01 (TF-IDF + LogReg): {baseline_score:.6f}, CI {baseline_ci}")
print(f"exp03 (Embeddings + LogReg): {mean_score:.6f}, CI [{ci_low:.6f}, {ci_high:.6f}]")

if mean_score < baseline_score and ci_high < baseline_ci[0]:
    print("\n✓ SIGNIFICANT IMPROVEMENT - CIs don't overlap")
    print(f"  Improvement: {(baseline_score - mean_score) / baseline_score * 100:.1f}%")
elif mean_score < baseline_score:
    print("\n⚠ MODEST IMPROVEMENT - CIs overlap")
    print(f"  Improvement: {(baseline_score - mean_score) / baseline_score * 100:.1f}%")
else:
    print("\n✗ NO IMPROVEMENT - exp01 is better")
    print(f"  Degradation: {(mean_score - baseline_score) / baseline_score * 100:.1f}%")

# Train final model on all data (only if beating baseline)
if mean_score < baseline_score:
    print("\n" + "=" * 80)
    print("TRAINING FINAL MODEL ON ALL DATA")
    print("=" * 80)

    clf_final = LogisticRegression(
        C=1.0,
        class_weight='balanced',
        solver='lbfgs',
        max_iter=1000,
        random_state=42
    )
    clf_final.fit(X_train_emb, y)

    # Generate test predictions
    test_proba = clf_final.predict_proba(X_test_emb)

    # Create submission
    submission = pd.DataFrame({
        'id': test_df['id'],
        'EAP': test_proba[:, 0],
        'HPL': test_proba[:, 1],
        'MWS': test_proba[:, 2]
    })

    # Save artifacts
    print("\nSaving artifacts...")
    with open('exp03_embeddings_train.pkl', 'wb') as f:
        pickle.dump(X_train_emb, f)
    with open('exp03_model.pkl', 'wb') as f:
        pickle.dump(clf_final, f)
    with open('exp03_test_proba.pkl', 'wb') as f:
        pickle.dump(test_proba, f)
    with open('exp03_label_encoder.pkl', 'wb') as f:
        pickle.dump(le, f)

    print(f"Artifacts saved: exp03_*.pkl")

    # Validate submission
    print("\n" + "=" * 80)
    print("SUBMISSION VALIDATION")
    print("=" * 80)
    print(f"Shape: {submission.shape}")
    print(f"Columns: {list(submission.columns)}")
    print(f"Any NaNs: {submission.isna().any().any()}")
    print(f"Any Infs: {np.isinf(submission.iloc[:, 1:].values).any()}")
    print(f"ID order matches test: {(submission['id'] == test_df['id']).all()}")
    print(f"Probabilities sum to 1 (first 5): {submission.iloc[:5, 1:].sum(axis=1).values}")

    print("\nFirst 5 rows:")
    print(submission.head())

print("\n" + "=" * 80)
print("EXPERIMENT 03 COMPLETE")
print("=" * 80)

# Log to experiments.csv
exp_data = {
    'id': 'exp03',
    'description': 'Sentence-Transformers (all-MiniLM-L6-v2) + LogisticRegression',
    'task_type': 'classification',
    'model_family': 'LogisticRegression',
    'params': 'C=1.0, class_weight=balanced, solver=lbfgs',
    'features': 'SentenceTransformer embeddings (384-dim, L2-normalized)',
    'metric_name': 'log_loss',
    'higher_is_better': False,
    'fold_scheme': '5-fold StratifiedKFold',
    'cv_mean': mean_score,
    'cv_std': std_score,
    'ci_low': ci_low,
    'ci_high': ci_high,
    'fit_time_s': total_fit_time,
    'seeds': '[42]'
}

exp_df = pd.DataFrame([exp_data])
exp_df.to_csv('experiments.csv', mode='a', header=False, index=False)
print("\nLogged to experiments.csv")
