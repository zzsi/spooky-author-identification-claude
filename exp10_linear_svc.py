#!/usr/bin/env python3
"""
Experiment 10: LinearSVC alternative to LogisticRegression
Test whether SVM with hinge loss produces complementary predictions
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss
from scipy import stats
import time
import warnings
warnings.filterwarnings('ignore')

def main():
    print("=" * 70)
    print("Experiment 10: LinearSVC (hinge loss) with probability calibration")
    print("=" * 70)

    # Load data
    train = pd.read_csv('data/train.csv')
    test = pd.read_csv('data/test.csv')

    X = train['text']
    y = train['author']
    X_test = test['text']

    print(f"\nDataset: {len(train)} train, {len(test)} test")
    print(f"Classes: {y.value_counts().to_dict()}")

    # TF-IDF features (same as exp05)
    print("\nExtracting TF-IDF features (word 1-2 + char 3-5)...")
    tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        analyzer='word',
        max_features=50000,
        min_df=2
    )
    tfidf_char = TfidfVectorizer(
        ngram_range=(3, 5),
        analyzer='char',
        max_features=30000,
        min_df=2
    )

    X_word = tfidf.fit_transform(X)
    X_char = tfidf_char.fit_transform(X)

    from scipy.sparse import hstack
    X_combined = hstack([X_word, X_char])

    print(f"Feature shape: {X_combined.shape}")

    # 5-fold CV
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    fold_scores = []
    fold_times = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        fold_start = time.time()

        X_train = X_combined[train_idx]
        X_val = X_combined[val_idx]
        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        # LinearSVC (C=10.0, equivalent to exp05's regularization)
        base_svc = LinearSVC(
            C=10.0,
            class_weight='balanced',
            max_iter=1000,
            random_state=42
        )

        # Calibrate to get probability estimates
        # Using sigmoid calibration (faster than isotonic)
        model = CalibratedClassifierCV(base_svc, method='sigmoid', cv=3)
        model.fit(X_train, y_train)

        # Predict probabilities
        y_pred = model.predict_proba(X_val)

        # Compute log loss
        score = log_loss(y_val, y_pred)
        fold_time = time.time() - fold_start

        fold_scores.append(score)
        fold_times.append(fold_time)

        print(f"Fold {fold}: log_loss={score:.4f} ({fold_time:.1f}s)")

    # Summary statistics
    mean_score = np.mean(fold_scores)
    std_score = np.std(fold_scores, ddof=1)
    ci_low, ci_high = stats.t.interval(
        0.95, len(fold_scores)-1,
        loc=mean_score,
        scale=stats.sem(fold_scores)
    )
    total_time = np.sum(fold_times)

    print("\n" + "=" * 70)
    print(f"Mean log loss: {mean_score:.4f} ± {std_score:.4f}")
    print(f"95% CI: [{ci_low:.4f}, {ci_high:.4f}]")
    print(f"Total fit time: {total_time:.1f}s")
    print("=" * 70)

    # Compare with exp05 baseline
    exp05_mean = 0.3814
    exp05_ci = [0.3745, 0.3883]

    improvement = (exp05_mean - mean_score) / exp05_mean * 100
    ci_overlap = not (ci_high < exp05_ci[0] or ci_low > exp05_ci[1])

    print(f"\nComparison with exp05 (0.3814 ± 0.0079):")
    print(f"  Improvement: {improvement:+.2f}%")
    print(f"  CI overlap: {ci_overlap}")
    print(f"  Significant: {not ci_overlap and mean_score < exp05_mean}")

    # Train on full data and generate test predictions
    if mean_score < exp05_mean:
        print("\n" + "=" * 70)
        print("Generating test predictions (LinearSVC beats exp05)...")
        print("=" * 70)

        X_test_word = tfidf.transform(X_test)
        X_test_char = tfidf_char.transform(X_test)
        X_test_combined = hstack([X_test_word, X_test_char])

        base_svc = LinearSVC(
            C=10.0,
            class_weight='balanced',
            max_iter=1000,
            random_state=42
        )
        model = CalibratedClassifierCV(base_svc, method='sigmoid', cv=3)
        model.fit(X_combined, y)

        y_test_pred = model.predict_proba(X_test_combined)

        # Create submission
        submission = pd.DataFrame({
            'id': test['id'],
            'EAP': y_test_pred[:, 0],
            'HPL': y_test_pred[:, 1],
            'MWS': y_test_pred[:, 2]
        })

        submission.to_csv('exp10_submission.csv', index=False)
        print(f"Saved submission: exp10_submission.csv")
        print(f"Shape: {submission.shape}")
        print(f"Sample:\n{submission.head()}")

    # Save results
    results = {
        'id': 'exp10',
        'description': 'LinearSVC + sigmoid calibration',
        'task_type': 'classification',
        'model_family': 'LinearSVC',
        'params': 'C=10.0, class_weight=balanced, calibration=sigmoid',
        'features': f'TF-IDF: word(1, 2) + char(3, 5), {X_combined.shape[1]} features',
        'metric_name': 'log_loss',
        'higher_is_better': False,
        'fold_scheme': '5-fold StratifiedKFold',
        'cv_mean': mean_score,
        'cv_std': std_score,
        'ci_low': ci_low,
        'ci_high': ci_high,
        'fit_time_s': total_time,
        'seeds': '[42]'
    }

    results_df = pd.DataFrame([results])
    results_df.to_csv('exp10_results.csv', index=False)
    print(f"\nSaved results: exp10_results.csv")

if __name__ == '__main__':
    main()
