#!/usr/bin/env python3
"""
Experiment 06: Continue C tuning - test C ∈ {12, 15, 20, 25}
Previous best: exp05 with C=10.0 achieved 0.3814 ± 0.0079

Goal: Test if the monotonic trend continues with weaker regularization
"""

import numpy as np
import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_score
from scipy.stats import sem
import time

# Load data
print("Loading data...")
train_df = pd.read_csv('data/train.csv')
test_df = pd.read_csv('data/test.csv')

print(f"Train shape: {train_df.shape}")
print(f"Test shape: {test_df.shape}")

# Encode labels
le = LabelEncoder()
y = le.fit_transform(train_df['author'])
print(f"Classes: {le.classes_}")

# Create TF-IDF features (same as exp05)
print("\nCreating TF-IDF features...")

# Word n-grams (1-2)
vectorizer_word = TfidfVectorizer(
    analyzer='word',
    ngram_range=(1, 2),
    max_features=50000,
    min_df=2,
    sublinear_tf=True
)

# Character n-grams (3-5)
vectorizer_char = TfidfVectorizer(
    analyzer='char',
    ngram_range=(3, 5),
    max_features=30000,
    min_df=2,
    sublinear_tf=True
)

X_word = vectorizer_word.fit_transform(train_df['text'])
X_char = vectorizer_char.fit_transform(train_df['text'])

# Combine features
from scipy.sparse import hstack
X = hstack([X_word, X_char])

print(f"Combined feature matrix shape: {X.shape}")

# Test C values
C_values = [12.0, 15.0, 20.0, 25.0]

print("\n" + "="*60)
print("Testing C values to find optimal regularization")
print("="*60)

results = []

for C in C_values:
    print(f"\n--- Testing C={C} ---")

    model = LogisticRegression(
        C=C,
        class_weight='balanced',
        solver='saga',
        max_iter=1000,
        random_state=42,
        n_jobs=-1
    )

    # 5-fold stratified CV
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    start_time = time.time()

    # Cross-validation with log_loss scoring
    scores = cross_val_score(
        model, X, y,
        cv=cv,
        scoring='neg_log_loss',
        n_jobs=-1
    )

    fit_time = time.time() - start_time

    # Convert to positive log loss
    scores = -scores

    mean_score = np.mean(scores)
    std_score = np.std(scores)

    # Calculate 95% CI
    ci_95 = 1.96 * sem(scores)
    ci_low = mean_score - ci_95
    ci_high = mean_score + ci_95

    print(f"Log Loss: {mean_score:.4f} ± {std_score:.4f}")
    print(f"95% CI: [{ci_low:.4f}, {ci_high:.4f}]")
    print(f"Per-fold scores: {scores}")
    print(f"Fit time: {fit_time:.1f}s")

    results.append({
        'C': C,
        'cv_mean': mean_score,
        'cv_std': std_score,
        'ci_low': ci_low,
        'ci_high': ci_high,
        'fit_time': fit_time,
        'per_fold': scores
    })

# Print summary
print("\n" + "="*60)
print("SUMMARY OF RESULTS")
print("="*60)

results_df = pd.DataFrame([{
    'C': r['C'],
    'Log Loss': f"{r['cv_mean']:.4f} ± {r['cv_std']:.4f}",
    '95% CI': f"[{r['ci_low']:.4f}, {r['ci_high']:.4f}]",
    'Fit Time (s)': f"{r['fit_time']:.1f}"
} for r in results])

print(results_df.to_string(index=False))

# Find best C
best_result = min(results, key=lambda x: x['cv_mean'])
print(f"\n✓ Best: C={best_result['C']}, Log Loss={best_result['cv_mean']:.4f} ± {best_result['cv_std']:.4f}")

# Compare with exp05
exp05_best = 0.3814
exp05_ci = (0.3745, 0.3883)

print(f"\nComparison with exp05 (C=10.0):")
print(f"  exp05: {exp05_best:.4f}, CI [{exp05_ci[0]:.4f}, {exp05_ci[1]:.4f}]")
print(f"  exp06: {best_result['cv_mean']:.4f}, CI [{best_result['ci_low']:.4f}, {best_result['ci_high']:.4f}]")

if best_result['cv_mean'] < exp05_best:
    improvement = ((exp05_best - best_result['cv_mean']) / exp05_best) * 100

    # Check if CIs overlap
    overlap = not (best_result['ci_high'] < exp05_ci[0] or best_result['ci_low'] > exp05_ci[1])

    print(f"  Improvement: {improvement:.1f}%")
    print(f"  CIs overlap: {overlap}")

    if not overlap:
        print("  ✓ Statistically significant improvement!")

        # Train final model on all data and save
        print("\nTraining final model with best C value...")
        final_model = LogisticRegression(
            C=best_result['C'],
            class_weight='balanced',
            solver='saga',
            max_iter=1000,
            random_state=42,
            n_jobs=-1
        )
        final_model.fit(X, y)

        # Generate predictions on test set
        X_test_word = vectorizer_word.transform(test_df['text'])
        X_test_char = vectorizer_char.transform(test_df['text'])
        X_test = hstack([X_test_word, X_test_char])

        test_proba = final_model.predict_proba(X_test)

        # Save model artifacts
        print("Saving model artifacts...")
        with open('exp06_model.pkl', 'wb') as f:
            pickle.dump(final_model, f)
        with open('exp06_vectorizer.pkl', 'wb') as f:
            pickle.dump(vectorizer_word, f)
        with open('exp06_vectorizer_char.pkl', 'wb') as f:
            pickle.dump(vectorizer_char, f)
        with open('exp06_label_encoder.pkl', 'wb') as f:
            pickle.dump(le, f)
        with open('exp06_test_proba.pkl', 'wb') as f:
            pickle.dump(test_proba, f)

        print("✓ Model artifacts saved with exp06_* prefix")
    else:
        print("  ⚠ Improvement not statistically significant (CIs overlap)")
else:
    print("  ⚠ No improvement over exp05")

print("\nNext steps:")
if best_result['cv_mean'] >= exp05_best:
    print("  • C=10.0 appears to be near optimal")
    print("  • Focus on feature engineering (stylometric features, n-gram ranges)")
else:
    if not overlap:
        print("  • Ship exp06 with C={:.1f}".format(best_result['C']))
    else:
        print("  • Consider testing even higher C values")
        print("  • Or pivot to feature engineering approaches")
