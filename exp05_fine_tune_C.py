#!/usr/bin/env python3
"""
Experiment 05: Fine-grained regularization tuning
Goal: Find optimal C value in [3, 4, 6, 8, 10] to beat exp04 (0.3940)
Strategy: Same features as exp04 (C=5.0), only varying C
"""
import pandas as pd
import numpy as np
import pickle
import time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss
from scipy.sparse import hstack
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("EXPERIMENT 05: Fine-Grained Regularization Tuning (C parameter)")
print("=" * 80)
print("Baseline: exp04 (C=5.0): 0.3940 ± 0.0073, CI [0.3876, 0.4004]")

# Load data
print("\nLoading data...")
train_df = pd.read_csv('data/train.csv')
test_df = pd.read_csv('data/test.csv')

# Encode labels
le = LabelEncoder()
y = le.fit_transform(train_df['author'])

# Test C values around the current best (C=5.0)
C_values = [3.0, 4.0, 5.0, 6.0, 8.0, 10.0]  # Including 5.0 for reference

results = []
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Build TF-IDF features once (same config as exp04 weaker_reg)
print("\nBuilding TF-IDF features (same as exp04)...")
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=80000,
    min_df=2,
    sublinear_tf=True
)

vectorizer_char = TfidfVectorizer(
    analyzer='char',
    ngram_range=(3, 5),
    max_features=40000,
    min_df=2,
    sublinear_tf=True
)

start_time = time.time()
X_word = vectorizer.fit_transform(train_df['text'])
X_char = vectorizer_char.fit_transform(train_df['text'])
X = hstack([X_word, X_char])
print(f"Feature matrix: {X.shape}, built in {time.time() - start_time:.1f}s")

# Test each C value
for C in C_values:
    print("\n" + "=" * 80)
    print(f"Testing C = {C}")
    print("=" * 80)

    # Cross-validation
    cv_scores = []
    cv_fit_times = []
    fold_scores = []

    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y), 1):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # Train model
        start_time = time.time()
        clf = LogisticRegression(
            C=C,
            class_weight='balanced',
            solver='saga',
            max_iter=1000,
            random_state=42
        )
        clf.fit(X_train, y_train)
        fit_time = time.time() - start_time

        # Predict
        y_pred_proba = clf.predict_proba(X_val)

        # Evaluate
        fold_score = log_loss(y_val, y_pred_proba)
        cv_scores.append(fold_score)
        cv_fit_times.append(fit_time)
        fold_scores.append(fold_score)

        print(f"  Fold {fold}: {fold_score:.6f} ({fit_time:.1f}s)")

    # Overall CV performance
    mean_score = np.mean(cv_scores)
    std_score = np.std(cv_scores, ddof=1)
    ci_low = mean_score - 1.96 * std_score / np.sqrt(len(cv_scores))
    ci_high = mean_score + 1.96 * std_score / np.sqrt(len(cv_scores))
    total_fit_time = np.sum(cv_fit_times)

    print(f"  Mean: {mean_score:.6f} ± {std_score:.6f}")
    print(f"  95% CI: [{ci_low:.6f}, {ci_high:.6f}]")
    print(f"  Total fit time: {total_fit_time:.2f}s")

    results.append({
        'C': C,
        'cv_mean': mean_score,
        'cv_std': std_score,
        'ci_low': ci_low,
        'ci_high': ci_high,
        'fit_time_s': total_fit_time,
        'fold_scores': fold_scores
    })

# Results summary
print("\n" + "=" * 80)
print("RESULTS SUMMARY")
print("=" * 80)

results_df = pd.DataFrame(results)
results_df = results_df.sort_values('cv_mean')

print("\nRanked by log loss (lower is better):")
for idx, row in results_df.iterrows():
    marker = "  ← CURRENT" if row['C'] == 5.0 else ""
    print(f"C={row['C']:5.1f}: {row['cv_mean']:.6f} ± {row['cv_std']:.6f}  "
          f"CI=[{row['ci_low']:.6f}, {row['ci_high']:.6f}]  "
          f"time={row['fit_time_s']:.1f}s{marker}")

# Best config
best_result = results_df.iloc[0]
baseline_score = 0.3940
baseline_ci = [0.3876, 0.4004]

print("\n" + "=" * 80)
print("BEST CONFIGURATION")
print("=" * 80)
print(f"C = {best_result['C']}")
print(f"Log loss: {best_result['cv_mean']:.6f} ± {best_result['cv_std']:.6f}")
print(f"95% CI: [{best_result['ci_low']:.6f}, {best_result['ci_high']:.6f}]")
print(f"Fit time: {best_result['fit_time_s']:.2f}s")

print("\n" + "=" * 80)
print("COMPARISON WITH BASELINE (exp04, C=5.0)")
print("=" * 80)
print(f"exp04: {baseline_score:.6f}, CI {baseline_ci}")
print(f"Best (C={best_result['C']}): {best_result['cv_mean']:.6f}, CI [{best_result['ci_low']:.6f}, {best_result['ci_high']:.6f}]")

# Check for improvement
if best_result['cv_mean'] < baseline_score and best_result['ci_high'] < baseline_ci[0]:
    improvement = (baseline_score - best_result['cv_mean']) / baseline_score * 100
    print(f"\n✓ SIGNIFICANT IMPROVEMENT: {improvement:.1f}% (non-overlapping CIs)")
    ship_submission = True
elif best_result['cv_mean'] < baseline_score:
    improvement = (baseline_score - best_result['cv_mean']) / baseline_score * 100
    print(f"\n⚠ MODEST IMPROVEMENT: {improvement:.1f}% (overlapping CIs, likely noise)")
    ship_submission = False
else:
    print("\n✗ NO IMPROVEMENT - exp04 (C=5.0) remains best")
    ship_submission = False

# If best config significantly beats baseline, train final model and generate submission
if ship_submission:
    print("\n" + "=" * 80)
    print(f"TRAINING FINAL MODEL (C={best_result['C']})")
    print("=" * 80)

    # Train final model on all data
    clf_final = LogisticRegression(
        C=best_result['C'],
        class_weight='balanced',
        solver='saga',
        max_iter=1000,
        random_state=42
    )

    start_time = time.time()
    clf_final.fit(X, y)
    print(f"Training time: {time.time() - start_time:.2f}s")

    # Transform test data
    X_test_word = vectorizer.transform(test_df['text'])
    X_test_char = vectorizer_char.transform(test_df['text'])
    X_test_final = hstack([X_test_word, X_test_char])

    # Generate test predictions
    test_proba = clf_final.predict_proba(X_test_final)

    # Create submission
    submission = pd.DataFrame({
        'id': test_df['id'],
        'EAP': test_proba[:, 0],
        'HPL': test_proba[:, 1],
        'MWS': test_proba[:, 2]
    })

    # Save artifacts
    print("\nSaving artifacts...")
    with open('exp05_vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)
    with open('exp05_vectorizer_char.pkl', 'wb') as f:
        pickle.dump(vectorizer_char, f)
    with open('exp05_model.pkl', 'wb') as f:
        pickle.dump(clf_final, f)
    with open('exp05_test_proba.pkl', 'wb') as f:
        pickle.dump(test_proba, f)
    with open('exp05_label_encoder.pkl', 'wb') as f:
        pickle.dump(le, f)

    print(f"Artifacts saved: exp05_*.pkl")

    # Validate submission
    print("\n" + "=" * 80)
    print("SUBMISSION VALIDATION")
    print("=" * 80)
    print(f"Shape: {submission.shape}")
    print(f"Columns: {list(submission.columns)}")
    print(f"Any NaNs: {submission.isna().any().any()}")
    print(f"Any Infs: {np.isinf(submission.iloc[:, 1:].values).any()}")
    print(f"ID order matches test: {(submission['id'] == test_df['id']).all()}")
    print(f"Probabilities sum to 1.0: {np.allclose(submission.iloc[:, 1:].sum(axis=1), 1.0)}")

    print("\nFirst 5 rows:")
    print(submission.head())

    # Save submission for potential shipping
    submission.to_csv('exp05_submission_candidate.csv', index=False)
    print("\nSubmission saved to: exp05_submission_candidate.csv")

print("\n" + "=" * 80)
print("EXPERIMENT 05 COMPLETE")
print("=" * 80)

# Log best result to experiments.csv
exp_data = {
    'id': 'exp05',
    'description': f'TF-IDF + LogReg (C={best_result["C"]})',
    'task_type': 'classification',
    'model_family': 'LogisticRegression',
    'params': f"C={best_result['C']}, class_weight=balanced, solver=saga",
    'features': f"TF-IDF: word(1, 2) + char(3, 5), {X.shape[1]} features",
    'metric_name': 'log_loss',
    'higher_is_better': False,
    'fold_scheme': '5-fold StratifiedKFold',
    'cv_mean': best_result['cv_mean'],
    'cv_std': best_result['cv_std'],
    'ci_low': best_result['ci_low'],
    'ci_high': best_result['ci_high'],
    'fit_time_s': best_result['fit_time_s'],
    'seeds': '[42]'
}

exp_df = pd.DataFrame([exp_data])
exp_df.to_csv('experiments.csv', mode='a', header=False, index=False)
print("\nLogged to experiments.csv")

# Output recommendation
print("\n" + "=" * 80)
print("RECOMMENDATION")
print("=" * 80)
if ship_submission:
    print("✓ Ship exp05_submission_candidate.csv - significant improvement found")
else:
    print("✗ Do not ship - no significant improvement over exp04")
    print(f"   Best observed: C={best_result['C']}, score={best_result['cv_mean']:.6f}")
    print(f"   Current best: C=5.0, score={baseline_score:.6f}")
