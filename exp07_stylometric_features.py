#!/usr/bin/env python3
"""
Experiment 07: Add stylometric features to TF-IDF
Previous best: exp05 with TF-IDF + LogReg (C=10.0) achieved 0.3814 ± 0.0079

Goal: Test if author-specific stylometric features improve classification
Features to add:
  - Punctuation ratios (! ? ; : , . -)
  - Sentence structure (word count, avg word length)
  - Vocabulary richness (unique words / total words)
  - Capital letter usage
  - Special character patterns
"""

import numpy as np
import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from scipy.stats import sem
from scipy.sparse import hstack, csr_matrix
import time
import re
from collections import Counter

def extract_stylometric_features(text_series):
    """Extract stylometric features from text."""
    features = []

    for text in text_series:
        feat = {}

        # Text length features
        feat['word_count'] = len(text.split())
        feat['char_count'] = len(text)
        feat['avg_word_length'] = feat['char_count'] / max(feat['word_count'], 1)

        # Punctuation ratios
        for punct in ['!', '?', ';', ':', ',', '.', '-', '"', "'", '(', ')']:
            feat[f'punct_{punct}'] = text.count(punct) / max(feat['char_count'], 1)

        # Capital letter usage
        feat['capital_ratio'] = sum(1 for c in text if c.isupper()) / max(feat['char_count'], 1)
        feat['capital_count'] = sum(1 for c in text if c.isupper())

        # Sentence features (approximate - split by .!?)
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        feat['sentence_count'] = len(sentences)
        feat['avg_sentence_length'] = feat['word_count'] / max(len(sentences), 1)

        # Vocabulary richness
        words = text.lower().split()
        feat['unique_word_ratio'] = len(set(words)) / max(len(words), 1)
        feat['unique_word_count'] = len(set(words))

        # Special patterns
        feat['exclamation_count'] = text.count('!')
        feat['question_count'] = text.count('?')
        feat['semicolon_count'] = text.count(';')
        feat['colon_count'] = text.count(':')
        feat['dash_count'] = text.count('-')
        feat['ellipsis_count'] = text.count('...')

        # Digit and numeric patterns
        feat['digit_ratio'] = sum(1 for c in text if c.isdigit()) / max(feat['char_count'], 1)

        # Whitespace patterns
        feat['space_ratio'] = text.count(' ') / max(feat['char_count'], 1)

        features.append(feat)

    return pd.DataFrame(features)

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

# Extract stylometric features
print("\nExtracting stylometric features...")
stylo_train = extract_stylometric_features(train_df['text'])
print(f"Stylometric features shape: {stylo_train.shape}")
print(f"Stylometric features: {list(stylo_train.columns)}")

# Show some stats
print("\nStylometric feature statistics:")
print(stylo_train.describe().T[['mean', 'std', 'min', 'max']].round(4))

# Normalize stylometric features
scaler = StandardScaler()
stylo_train_scaled = scaler.fit_transform(stylo_train)

# Convert to sparse matrix
stylo_train_sparse = csr_matrix(stylo_train_scaled)

# Combine all features
print("\nCombining features...")
X_combined = hstack([X_word, X_char, stylo_train_sparse])
print(f"Combined feature matrix shape: {X_combined.shape}")

# Train model with C=10.0 (optimal from exp05)
print("\n" + "="*60)
print("Training Logistic Regression with TF-IDF + Stylometric Features")
print("="*60)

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
    model, X_combined, y,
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

print(f"\nResults:")
print(f"Log Loss: {mean_score:.4f} ± {std_score:.4f}")
print(f"95% CI: [{ci_low:.4f}, {ci_high:.4f}]")
print(f"Per-fold scores: {scores}")
print(f"Fit time: {fit_time:.1f}s")

# Compare with exp05
exp05_best = 0.3814
exp05_ci = (0.3745, 0.3883)

print("\n" + "="*60)
print("Comparison with exp05 (TF-IDF only, C=10.0)")
print("="*60)
print(f"exp05: {exp05_best:.4f}, CI [{exp05_ci[0]:.4f}, {exp05_ci[1]:.4f}]")
print(f"exp07: {mean_score:.4f}, CI [{ci_low:.4f}, {ci_high:.4f}]")

if mean_score < exp05_best:
    improvement = ((exp05_best - mean_score) / exp05_best) * 100

    # Check if CIs overlap
    overlap = not (ci_high < exp05_ci[0] or ci_low > exp05_ci[1])

    print(f"Improvement: {improvement:.1f}%")
    print(f"CIs overlap: {overlap}")

    if not overlap:
        print("✓ Statistically significant improvement!")

        # Train final model on all data and save
        print("\nTraining final model on full training set...")
        model.fit(X_combined, y)

        # Generate predictions on test set
        print("Generating test predictions...")
        X_test_word = vectorizer_word.transform(test_df['text'])
        X_test_char = vectorizer_char.transform(test_df['text'])
        stylo_test = extract_stylometric_features(test_df['text'])
        stylo_test_scaled = scaler.transform(stylo_test)
        stylo_test_sparse = csr_matrix(stylo_test_scaled)
        X_test_combined = hstack([X_test_word, X_test_char, stylo_test_sparse])

        test_proba = model.predict_proba(X_test_combined)

        # Save model artifacts
        print("Saving model artifacts...")
        with open('exp07_model.pkl', 'wb') as f:
            pickle.dump(model, f)
        with open('exp07_vectorizer.pkl', 'wb') as f:
            pickle.dump(vectorizer_word, f)
        with open('exp07_vectorizer_char.pkl', 'wb') as f:
            pickle.dump(vectorizer_char, f)
        with open('exp07_scaler.pkl', 'wb') as f:
            pickle.dump(scaler, f)
        with open('exp07_label_encoder.pkl', 'wb') as f:
            pickle.dump(le, f)
        with open('exp07_test_proba.pkl', 'wb') as f:
            pickle.dump(test_proba, f)

        print("✓ Model artifacts saved with exp07_* prefix")
        print("\nReady to ship! Run generate_exp07_submission.py to create submission file.")
    else:
        print("⚠ Improvement not statistically significant (CIs overlap)")
        print("Consider: feature selection, different feature combinations, or other approaches")
else:
    delta = ((mean_score - exp05_best) / exp05_best) * 100
    print(f"⚠ Performance degraded by {delta:.1f}%")
    print("\nAnalysis:")
    print("  • Stylometric features may not add signal beyond TF-IDF")
    print("  • Could try feature selection or different feature combinations")
    print("  • May need to explore other directions (ensembles, n-gram ranges, etc.)")
