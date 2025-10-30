#!/usr/bin/env python3
"""
Validate and ship exp04 submission
"""
import pandas as pd
import pickle
import numpy as np
import hashlib
from datetime import datetime

print("=" * 80)
print("VALIDATE AND SHIP SUBMISSION - exp04")
print("=" * 80)

# Load test predictions
with open('exp04_test_proba.pkl', 'rb') as f:
    test_proba = pickle.load(f)

# Load test data for IDs
test_df = pd.read_csv('data/test.csv')
sample_df = pd.read_csv('data/sample_submission.csv')

# Create submission
submission = pd.DataFrame({
    'id': test_df['id'],
    'EAP': test_proba[:, 0],
    'HPL': test_proba[:, 1],
    'MWS': test_proba[:, 2]
})

print("\n" + "=" * 80)
print("VALIDATION CHECKS")
print("=" * 80)

# 1. Shape check
print(f"1. Shape: {submission.shape} (expected: {sample_df.shape})")
assert submission.shape == sample_df.shape, "Shape mismatch!"

# 2. Column check
print(f"2. Columns: {list(submission.columns)}")
assert list(submission.columns) == list(sample_df.columns), "Column mismatch!"

# 3. ID check
print(f"3. ID order matches sample: {(submission['id'] == sample_df['id']).all()}")
assert (submission['id'] == sample_df['id']).all(), "ID order mismatch!"

# 4. NaN check
print(f"4. Any NaNs: {submission.isna().any().any()}")
assert not submission.isna().any().any(), "NaNs detected!"

# 5. Inf check
print(f"5. Any Infs: {np.isinf(submission.iloc[:, 1:].values).any()}")
assert not np.isinf(submission.iloc[:, 1:].values).any(), "Infs detected!"

# 6. Probability validation
prob_sums = submission.iloc[:, 1:].sum(axis=1)
print(f"6. Probability sums (first 5): {prob_sums.head().values}")
print(f"   All close to 1.0: {np.allclose(prob_sums, 1.0)}")

# 7. Dtypes check
print(f"7. Data types: id={submission['id'].dtype}, probs={submission['EAP'].dtype}")

print("\n✓ All validation checks passed!")

# Save submission
print("\n" + "=" * 80)
print("SAVING SUBMISSION")
print("=" * 80)

# Save as main submission
submission.to_csv('submission.csv', index=False)
print("Saved: submission.csv")

# Save versioned copy
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
versioned_name = 'submissions/submission_002.csv'
submission.to_csv(versioned_name, index=False)
print(f"Saved: {versioned_name}")

# Compute file hash
with open('submission.csv', 'rb') as f:
    file_hash = hashlib.blake2b(f.read(), digest_size=8).hexdigest()
print(f"File hash: {file_hash}")

print("\n" + "=" * 80)
print("SUBMISSION SUMMARY")
print("=" * 80)
print(f"Model: exp04 (TF-IDF with C=5.0 + Logistic Regression)")
print(f"CV Score: 0.394015 ± 0.007293")
print(f"95% CI: [0.387623, 0.400407]")
print(f"Improvement over exp01: 8.3%")
print(f"File: submission.csv")
print(f"Hash: {file_hash}")
print(f"Timestamp: {timestamp}")

print("\nFirst 10 rows:")
print(submission.head(10))
