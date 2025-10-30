#!/usr/bin/env python3
"""
Experiment 04: Hyperparameter tuning for TF-IDF + Logistic Regression
Goal: Beat exp01 (0.4299) by optimizing C, n-gram ranges, and max_features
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
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("EXPERIMENT 04: Hyperparameter Tuning - TF-IDF + Logistic Regression")
print("=" * 80)

# Load data
print("\nLoading data...")
train_df = pd.read_csv('data/train.csv')
test_df = pd.read_csv('data/test.csv')

# Encode labels
le = LabelEncoder()
y = le.fit_transform(train_df['author'])

# Hyperparameter search space (lightweight, targeted)
# Focus on: C (regularization), char n-gram ranges, max_features
configs = [
    # Baseline (exp01 params for reference)
    {'name': 'baseline', 'C': 2.0, 'word_ngram': (1, 2), 'char_ngram': (3, 5), 'max_features': 80000},
    # Stronger regularization
    {'name': 'stronger_reg', 'C': 1.0, 'word_ngram': (1, 2), 'char_ngram': (3, 5), 'max_features': 80000},
    # Weaker regularization
    {'name': 'weaker_reg', 'C': 5.0, 'word_ngram': (1, 2), 'char_ngram': (3, 5), 'max_features': 80000},
    # Longer char n-grams (capture more style)
    {'name': 'longer_char', 'C': 2.0, 'word_ngram': (1, 2), 'char_ngram': (3, 6), 'max_features': 80000},
    # Trigrams in word n-grams
    {'name': 'word_trigrams', 'C': 2.0, 'word_ngram': (1, 3), 'char_ngram': (3, 5), 'max_features': 100000},
    # Larger vocabulary
    {'name': 'larger_vocab', 'C': 2.0, 'word_ngram': (1, 2), 'char_ngram': (3, 5), 'max_features': 120000},
    # Best combination based on intuition
    {'name': 'combined', 'C': 2.5, 'word_ngram': (1, 3), 'char_ngram': (3, 6), 'max_features': 120000},
]

results = []
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for config in configs:
    print("\n" + "=" * 80)
    print(f"Config: {config['name']}")
    print("=" * 80)
    print(f"  C={config['C']}, word_ngram={config['word_ngram']}, "
          f"char_ngram={config['char_ngram']}, max_features={config['max_features']}")

    # Create TF-IDF vectorizer
    vectorizer = TfidfVectorizer(
        ngram_range=config['word_ngram'],
        max_features=config['max_features'],
        min_df=2,
        sublinear_tf=True
    )

    # Also add char n-grams
    vectorizer_char = TfidfVectorizer(
        analyzer='char',
        ngram_range=config['char_ngram'],
        max_features=config['max_features'] // 2,
        min_df=2,
        sublinear_tf=True
    )

    # Fit vectorizers
    print("  Fitting vectorizers...")
    start_time = time.time()
    X_word = vectorizer.fit_transform(train_df['text'])
    X_char = vectorizer_char.fit_transform(train_df['text'])

    # Combine features
    from scipy.sparse import hstack
    X = hstack([X_word, X_char])
    print(f"  Feature matrix: {X.shape}, built in {time.time() - start_time:.1f}s")

    # Cross-validation
    cv_scores = []
    cv_fit_times = []

    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # Train model
        start_time = time.time()
        clf = LogisticRegression(
            C=config['C'],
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

    # Overall CV performance
    mean_score = np.mean(cv_scores)
    std_score = np.std(cv_scores, ddof=1)
    ci_low = mean_score - 1.96 * std_score / np.sqrt(len(cv_scores))
    ci_high = mean_score + 1.96 * std_score / np.sqrt(len(cv_scores))
    total_fit_time = np.sum(cv_fit_times)

    print(f"  Log loss: {mean_score:.6f} ± {std_score:.6f}")
    print(f"  95% CI: [{ci_low:.6f}, {ci_high:.6f}]")
    print(f"  Total fit time: {total_fit_time:.2f}s")

    results.append({
        'config': config['name'],
        'C': config['C'],
        'word_ngram': str(config['word_ngram']),
        'char_ngram': str(config['char_ngram']),
        'max_features': config['max_features'],
        'cv_mean': mean_score,
        'cv_std': std_score,
        'ci_low': ci_low,
        'ci_high': ci_high,
        'fit_time_s': total_fit_time,
        'n_features': X.shape[1]
    })

# Results summary
print("\n" + "=" * 80)
print("HYPERPARAMETER TUNING RESULTS")
print("=" * 80)

results_df = pd.DataFrame(results)
results_df = results_df.sort_values('cv_mean')

print("\nRanked by log loss (lower is better):")
print(results_df[['config', 'cv_mean', 'ci_low', 'ci_high', 'n_features', 'fit_time_s']].to_string(index=False))

# Best config
best_result = results_df.iloc[0]
baseline_score = 0.4299
baseline_ci = [0.4213, 0.4385]

print("\n" + "=" * 80)
print("BEST CONFIGURATION")
print("=" * 80)
print(f"Config: {best_result['config']}")
print(f"Log loss: {best_result['cv_mean']:.6f} ± {best_result['cv_std']:.6f}")
print(f"95% CI: [{best_result['ci_low']:.6f}, {best_result['ci_high']:.6f}]")
print(f"Features: {best_result['n_features']}")
print(f"Fit time: {best_result['fit_time_s']:.2f}s")

print("\n" + "=" * 80)
print("COMPARISON WITH BASELINE (exp01)")
print("=" * 80)
print(f"exp01: {baseline_score:.6f}, CI {baseline_ci}")
print(f"Best: {best_result['cv_mean']:.6f}, CI [{best_result['ci_low']:.6f}, {best_result['ci_high']:.6f}]")

if best_result['cv_mean'] < baseline_score and best_result['ci_high'] < baseline_ci[0]:
    improvement = (baseline_score - best_result['cv_mean']) / baseline_score * 100
    print(f"\n✓ SIGNIFICANT IMPROVEMENT: {improvement:.1f}% (non-overlapping CIs)")
elif best_result['cv_mean'] < baseline_score:
    improvement = (baseline_score - best_result['cv_mean']) / baseline_score * 100
    print(f"\n⚠ MODEST IMPROVEMENT: {improvement:.1f}% (overlapping CIs, may be noise)")
else:
    print("\n✗ NO IMPROVEMENT - baseline is best")

# If best config beats baseline, train final model and generate submission
if best_result['cv_mean'] < baseline_score:
    print("\n" + "=" * 80)
    print(f"TRAINING FINAL MODEL WITH BEST CONFIG ({best_result['config']})")
    print("=" * 80)

    # Find the config
    best_config = [c for c in configs if c['name'] == best_result['config']][0]

    # Recreate vectorizers with best params
    vectorizer = TfidfVectorizer(
        ngram_range=best_config['word_ngram'],
        max_features=best_config['max_features'],
        min_df=2,
        sublinear_tf=True
    )
    vectorizer_char = TfidfVectorizer(
        analyzer='char',
        ngram_range=best_config['char_ngram'],
        max_features=best_config['max_features'] // 2,
        min_df=2,
        sublinear_tf=True
    )

    # Fit on all training data
    X_train_word = vectorizer.fit_transform(train_df['text'])
    X_train_char = vectorizer_char.fit_transform(train_df['text'])
    X_train_final = hstack([X_train_word, X_train_char])

    # Transform test data
    X_test_word = vectorizer.transform(test_df['text'])
    X_test_char = vectorizer_char.transform(test_df['text'])
    X_test_final = hstack([X_test_word, X_test_char])

    # Train final model
    clf_final = LogisticRegression(
        C=best_config['C'],
        class_weight='balanced',
        solver='saga',
        max_iter=1000,
        random_state=42
    )
    clf_final.fit(X_train_final, y)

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
    with open('exp04_vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)
    with open('exp04_vectorizer_char.pkl', 'wb') as f:
        pickle.dump(vectorizer_char, f)
    with open('exp04_model.pkl', 'wb') as f:
        pickle.dump(clf_final, f)
    with open('exp04_test_proba.pkl', 'wb') as f:
        pickle.dump(test_proba, f)
    with open('exp04_label_encoder.pkl', 'wb') as f:
        pickle.dump(le, f)

    print(f"Artifacts saved: exp04_*.pkl")

    # Validate submission
    print("\n" + "=" * 80)
    print("SUBMISSION VALIDATION")
    print("=" * 80)
    print(f"Shape: {submission.shape}")
    print(f"Columns: {list(submission.columns)}")
    print(f"Any NaNs: {submission.isna().any().any()}")
    print(f"Any Infs: {np.isinf(submission.iloc[:, 1:].values).any()}")
    print(f"ID order matches test: {(submission['id'] == test_df['id']).all()}")

    print("\nFirst 5 rows:")
    print(submission.head())

print("\n" + "=" * 80)
print("EXPERIMENT 04 COMPLETE")
print("=" * 80)

# Log best result to experiments.csv
best_config = [c for c in configs if c['name'] == best_result['config']][0]
exp_data = {
    'id': 'exp04',
    'description': f'TF-IDF tuned ({best_result["config"]}) + LogisticRegression',
    'task_type': 'classification',
    'model_family': 'LogisticRegression',
    'params': f"C={best_config['C']}, class_weight=balanced, solver=saga",
    'features': f"TF-IDF: word{best_config['word_ngram']} + char{best_config['char_ngram']}, {best_result['n_features']} features",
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
