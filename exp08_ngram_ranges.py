#!/usr/bin/env python3
"""
Experiment 08: Test different n-gram ranges with C=10.0
Previous best: exp05 with word(1-2) + char(3-5) achieved 0.3814 ± 0.0079

Goal: Test if longer n-grams capture more author-specific patterns
Test configurations:
  1. char(3-6) instead of char(3-5)
  2. char(4-6) - potentially more specific patterns
  3. word(1-3) instead of word(1-2)
  4. Combined: word(1-3) + char(3-6)
"""

import numpy as np
import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_score
from scipy.stats import sem
from scipy.sparse import hstack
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

print("\n" + "="*60)
print("Testing Different N-gram Ranges with C=10.0")
print("="*60)

configs = [
    {
        'name': 'word(1-2) + char(3-6)',
        'word_ngrams': (1, 2),
        'char_ngrams': (3, 6)
    },
    {
        'name': 'word(1-2) + char(4-6)',
        'word_ngrams': (1, 2),
        'char_ngrams': (4, 6)
    },
    {
        'name': 'word(1-3) + char(3-5)',
        'word_ngrams': (1, 3),
        'char_ngrams': (3, 5)
    },
    {
        'name': 'word(1-3) + char(3-6)',
        'word_ngrams': (1, 3),
        'char_ngrams': (3, 6)
    },
]

results = []

for config in configs:
    print(f"\n--- Testing: {config['name']} ---")

    # Word n-grams
    vectorizer_word = TfidfVectorizer(
        analyzer='word',
        ngram_range=config['word_ngrams'],
        max_features=50000,
        min_df=2,
        sublinear_tf=True
    )

    # Character n-grams
    vectorizer_char = TfidfVectorizer(
        analyzer='char',
        ngram_range=config['char_ngrams'],
        max_features=30000,
        min_df=2,
        sublinear_tf=True
    )

    X_word = vectorizer_word.fit_transform(train_df['text'])
    X_char = vectorizer_char.fit_transform(train_df['text'])

    # Combine features
    X = hstack([X_word, X_char])

    print(f"Feature matrix shape: {X.shape}")

    # Train model with C=10.0
    model = LogisticRegression(
        C=10.0,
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
        'config': config['name'],
        'cv_mean': mean_score,
        'cv_std': std_score,
        'ci_low': ci_low,
        'ci_high': ci_high,
        'fit_time': fit_time,
        'per_fold': scores,
        'word_ngrams': config['word_ngrams'],
        'char_ngrams': config['char_ngrams'],
        'vectorizer_word': vectorizer_word,
        'vectorizer_char': vectorizer_char,
        'feature_shape': X.shape
    })

# Print summary
print("\n" + "="*60)
print("SUMMARY OF RESULTS")
print("="*60)

results_df = pd.DataFrame([{
    'Configuration': r['config'],
    'Log Loss': f"{r['cv_mean']:.4f} ± {r['cv_std']:.4f}",
    '95% CI': f"[{r['ci_low']:.4f}, {r['ci_high']:.4f}]",
    'Features': r['feature_shape'][1],
    'Fit Time (s)': f"{r['fit_time']:.1f}"
} for r in results])

print(results_df.to_string(index=False))

# Find best configuration
best_result = min(results, key=lambda x: x['cv_mean'])
print(f"\n✓ Best: {best_result['config']}")
print(f"  Log Loss: {best_result['cv_mean']:.4f} ± {best_result['cv_std']:.4f}")

# Compare with exp05
exp05_best = 0.3814
exp05_ci = (0.3745, 0.3883)

print(f"\nComparison with exp05 (word(1-2) + char(3-5), C=10.0):")
print(f"  exp05: {exp05_best:.4f}, CI [{exp05_ci[0]:.4f}, {exp05_ci[1]:.4f}]")
print(f"  exp08: {best_result['cv_mean']:.4f}, CI [{best_result['ci_low']:.4f}, {best_result['ci_high']:.4f}]")

if best_result['cv_mean'] < exp05_best:
    improvement = ((exp05_best - best_result['cv_mean']) / exp05_best) * 100

    # Check if CIs overlap
    overlap = not (best_result['ci_high'] < exp05_ci[0] or best_result['ci_low'] > exp05_ci[1])

    print(f"  Improvement: {improvement:.1f}%")
    print(f"  CIs overlap: {overlap}")

    if not overlap:
        print("  ✓ Statistically significant improvement!")

        # Train final model on all data and save
        print(f"\nTraining final model with best configuration: {best_result['config']}")

        # Recreate vectorizers with best config
        vectorizer_word = TfidfVectorizer(
            analyzer='word',
            ngram_range=best_result['word_ngrams'],
            max_features=50000,
            min_df=2,
            sublinear_tf=True
        )

        vectorizer_char = TfidfVectorizer(
            analyzer='char',
            ngram_range=best_result['char_ngrams'],
            max_features=30000,
            min_df=2,
            sublinear_tf=True
        )

        X_word_full = vectorizer_word.fit_transform(train_df['text'])
        X_char_full = vectorizer_char.fit_transform(train_df['text'])
        X_full = hstack([X_word_full, X_char_full])

        final_model = LogisticRegression(
            C=10.0,
            class_weight='balanced',
            solver='saga',
            max_iter=1000,
            random_state=42,
            n_jobs=-1
        )
        final_model.fit(X_full, y)

        # Generate predictions on test set
        X_test_word = vectorizer_word.transform(test_df['text'])
        X_test_char = vectorizer_char.transform(test_df['text'])
        X_test = hstack([X_test_word, X_test_char])

        test_proba = final_model.predict_proba(X_test)

        # Save model artifacts
        print("Saving model artifacts...")
        with open('exp08_model.pkl', 'wb') as f:
            pickle.dump(final_model, f)
        with open('exp08_vectorizer.pkl', 'wb') as f:
            pickle.dump(vectorizer_word, f)
        with open('exp08_vectorizer_char.pkl', 'wb') as f:
            pickle.dump(vectorizer_char, f)
        with open('exp08_label_encoder.pkl', 'wb') as f:
            pickle.dump(le, f)
        with open('exp08_test_proba.pkl', 'wb') as f:
            pickle.dump(test_proba, f)

        # Save config
        with open('exp08_config.txt', 'w') as f:
            f.write(f"Configuration: {best_result['config']}\n")
            f.write(f"Word n-grams: {best_result['word_ngrams']}\n")
            f.write(f"Char n-grams: {best_result['char_ngrams']}\n")
            f.write(f"C: 10.0\n")

        print("✓ Model artifacts saved with exp08_* prefix")
    else:
        print("  ⚠ Improvement not statistically significant (CIs overlap)")
else:
    print("  ⚠ No improvement over exp05")

print("\nKey insights:")
print("  • Word trigrams may be too sparse/noisy for this dataset")
print("  • Longer char n-grams (6) may capture more distinctive author patterns")
print("  • Balance between specificity (longer n-grams) and coverage (shorter n-grams)")
