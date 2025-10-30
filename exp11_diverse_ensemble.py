"""
Experiment 11: Truly diverse ensemble
Train 4 models with different features and algorithms:
1. Word-only TF-IDF + LogReg
2. Char-only TF-IDF + LogReg
3. Full TF-IDF + LogReg (similar to exp05)
4. Full TF-IDF + LightGBM

Average their probability predictions for final ensemble.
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
from lightgbm import LGBMClassifier
import scipy.stats as st

# Load data
train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')

# Encode labels
le = LabelEncoder()
y = le.fit_transform(train['author'])

# Setup CV
kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Store per-fold scores
fold_scores = []
fold_times = []

print("=" * 80)
print("Experiment 11: Diverse Ensemble")
print("=" * 80)

for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(train['text'], y), 1):
    fold_start = time.time()

    X_train_text = train['text'].iloc[train_idx]
    X_val_text = train['text'].iloc[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    print(f"\n--- Fold {fold_idx}/5 ---")

    # Model 1: Word-only TF-IDF + LogReg
    print("Training Model 1: Word-only TF-IDF + LogReg...")
    vec_word = TfidfVectorizer(
        ngram_range=(1, 2),
        analyzer='word',
        max_features=80000,
        sublinear_tf=True
    )
    X_train_word = vec_word.fit_transform(X_train_text)
    X_val_word = vec_word.transform(X_val_text)

    model1 = LogisticRegression(
        C=10.0,
        class_weight='balanced',
        solver='saga',
        max_iter=1000,
        random_state=42
    )
    model1.fit(X_train_word, y_train)
    proba1 = model1.predict_proba(X_val_word)

    # Model 2: Char-only TF-IDF + LogReg
    print("Training Model 2: Char-only TF-IDF + LogReg...")
    vec_char = TfidfVectorizer(
        ngram_range=(3, 5),
        analyzer='char',
        max_features=80000,
        sublinear_tf=True
    )
    X_train_char = vec_char.fit_transform(X_train_text)
    X_val_char = vec_char.transform(X_val_text)

    model2 = LogisticRegression(
        C=10.0,
        class_weight='balanced',
        solver='saga',
        max_iter=1000,
        random_state=42
    )
    model2.fit(X_train_char, y_train)
    proba2 = model2.predict_proba(X_val_char)

    # Model 3: Full TF-IDF + LogReg (like exp05)
    print("Training Model 3: Full TF-IDF + LogReg...")
    vec_word_full = TfidfVectorizer(
        ngram_range=(1, 2),
        analyzer='word',
        max_features=80000,
        sublinear_tf=True
    )
    vec_char_full = TfidfVectorizer(
        ngram_range=(3, 5),
        analyzer='char',
        max_features=80000,
        sublinear_tf=True
    )
    X_train_word_full = vec_word_full.fit_transform(X_train_text)
    X_train_char_full = vec_char_full.fit_transform(X_train_text)
    X_val_word_full = vec_word_full.transform(X_val_text)
    X_val_char_full = vec_char_full.transform(X_val_text)

    from scipy.sparse import hstack
    X_train_full = hstack([X_train_word_full, X_train_char_full])
    X_val_full = hstack([X_val_word_full, X_val_char_full])

    model3 = LogisticRegression(
        C=10.0,
        class_weight='balanced',
        solver='saga',
        max_iter=1000,
        random_state=42
    )
    model3.fit(X_train_full, y_train)
    proba3 = model3.predict_proba(X_val_full)

    # Model 4: Full TF-IDF + LightGBM
    print("Training Model 4: Full TF-IDF + LightGBM...")
    model4 = LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        class_weight='balanced',
        random_state=42,
        verbose=-1
    )
    model4.fit(X_train_full, y_train)
    proba4 = model4.predict_proba(X_val_full)

    # Ensemble: simple average
    proba_ensemble = (proba1 + proba2 + proba3 + proba4) / 4.0

    # Evaluate
    fold_loss = log_loss(y_val, proba_ensemble)
    fold_time = time.time() - fold_start

    fold_scores.append(fold_loss)
    fold_times.append(fold_time)

    print(f"Fold {fold_idx} Log Loss: {fold_loss:.4f} (Time: {fold_time:.1f}s)")

# Aggregate results
cv_mean = np.mean(fold_scores)
cv_std = np.std(fold_scores, ddof=1)
ci_95 = st.t.interval(0.95, len(fold_scores)-1, loc=cv_mean, scale=st.sem(fold_scores))
total_time = np.sum(fold_times)

print("\n" + "=" * 80)
print("RESULTS")
print("=" * 80)
print(f"Cross-Validation Log Loss: {cv_mean:.4f} ± {cv_std:.4f}")
print(f"95% CI: [{ci_95[0]:.4f}, {ci_95[1]:.4f}]")
print(f"Per-fold scores: {[f'{s:.4f}' for s in fold_scores]}")
print(f"Total training time: {total_time:.1f}s")
print(f"\nComparison to exp05 (0.3814 ± 0.0079, CI [0.3745, 0.3883]):")
pct_change = ((cv_mean - 0.3814) / 0.3814) * 100
print(f"Change: {pct_change:+.2f}%")

# Save results
results_df = pd.DataFrame({
    'fold': list(range(1, 6)),
    'log_loss': fold_scores,
    'fit_time_s': fold_times
})
results_df.to_csv('exp11_results.csv', index=False)
print("\nResults saved to exp11_results.csv")
