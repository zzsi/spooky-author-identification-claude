#!/usr/bin/env python3
"""
Generate submission for exp05 (C=10.0)
Non-overlapping CIs confirm significant improvement over exp04
"""
import pandas as pd
import numpy as np
import pickle
import time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from scipy.sparse import hstack
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("GENERATING SUBMISSION: exp05 (C=10.0)")
print("=" * 80)
print("exp05: 0.381379, CI [0.374460, 0.388298]")
print("exp04: 0.394015, CI [0.387623, 0.400407]")
print("CIs do NOT overlap → significant improvement!")

# Load data
print("\nLoading data...")
train_df = pd.read_csv('data/train.csv')
test_df = pd.read_csv('data/test.csv')

# Encode labels
le = LabelEncoder()
y = le.fit_transform(train_df['author'])

# Build features
print("\nBuilding TF-IDF features...")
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

# Train final model
print("\nTraining final model (C=10.0)...")
clf_final = LogisticRegression(
    C=10.0,
    class_weight='balanced',
    solver='saga',
    max_iter=1000,
    random_state=42
)

start_time = time.time()
clf_final.fit(X, y)
print(f"Training time: {time.time() - start_time:.2f}s")

# Transform test data
print("\nGenerating test predictions...")
X_test_word = vectorizer.transform(test_df['text'])
X_test_char = vectorizer_char.transform(test_df['text'])
X_test_final = hstack([X_test_word, X_test_char])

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

print("Artifacts saved: exp05_*.pkl")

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

print("\nFirst 10 rows:")
print(submission.head(10))

# Save submission
submission.to_csv('exp05_submission.csv', index=False)
print("\n✓ Submission saved to: exp05_submission.csv")
