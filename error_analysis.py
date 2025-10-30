#!/usr/bin/env python3
"""
Error analysis for exp01 - identify patterns in misclassifications
"""
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')

# Load data
train_df = pd.read_csv('data/train.csv')

# Load exp01 artifacts
with open('exp01_vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)
with open('exp01_model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('exp01_label_encoder.pkl', 'rb') as f:
    le = pickle.load(f)

# Transform data
X = vectorizer.transform(train_df['text'])
y = le.transform(train_df['author'])

# Generate out-of-fold predictions for error analysis
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros((len(train_df), 3))
oof_hard_preds = np.zeros(len(train_df), dtype=int)

for fold, (train_idx, val_idx) in enumerate(cv.split(X, y)):
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    # Train fold model
    fold_model = type(model)(**model.get_params())
    fold_model.fit(X_train, y_train)

    # Store predictions
    oof_preds[val_idx] = fold_model.predict_proba(X_val)
    oof_hard_preds[val_idx] = fold_model.predict(X_val)

# Add predictions to dataframe
train_df['pred_class'] = le.inverse_transform(oof_hard_preds)
train_df['correct'] = train_df['author'] == train_df['pred_class']
train_df['max_prob'] = oof_preds.max(axis=1)
train_df['true_prob'] = oof_preds[np.arange(len(train_df)), y]

# Compute confusion matrix
cm = confusion_matrix(y, oof_hard_preds)
authors = le.classes_

print("=" * 80)
print("ERROR ANALYSIS - exp01 (TF-IDF + Logistic Regression)")
print("=" * 80)

# Overall accuracy
acc = (train_df['correct']).mean()
print(f"\nOverall Accuracy: {acc:.4f} ({train_df['correct'].sum()}/{len(train_df)})")
print(f"Error Rate: {1-acc:.4f} ({(~train_df['correct']).sum()}/{len(train_df)})")

# Confusion matrix
print("\n" + "=" * 80)
print("CONFUSION MATRIX")
print("=" * 80)
print(f"\n{'':>10} {'Predicted →':>40}")
print(f"{'True ↓':>10}", end='')
for author in authors:
    print(f"{author:>10}", end='')
print(f"{'Total':>10}{'Precision':>10}")

for i, true_author in enumerate(authors):
    print(f"{true_author:>10}", end='')
    row_total = cm[i].sum()
    for j in range(len(authors)):
        print(f"{cm[i,j]:>10}", end='')
    correct = cm[i,i]
    precision = cm[:,i].sum()
    prec_rate = cm[i,i] / precision if precision > 0 else 0
    print(f"{row_total:>10}{prec_rate:>9.3f}")

print(f"{'Total':>10}", end='')
for j in range(len(authors)):
    print(f"{cm[:,j].sum():>10}", end='')
print()

print(f"{'Recall':>10}", end='')
for i in range(len(authors)):
    recall = cm[i,i] / cm[i].sum() if cm[i].sum() > 0 else 0
    print(f"{recall:>9.3f}", end='')
print()

# Per-author error rates
print("\n" + "=" * 80)
print("PER-AUTHOR ERROR ANALYSIS")
print("=" * 80)
for author in authors:
    author_df = train_df[train_df['author'] == author]
    errors = author_df[~author_df['correct']]
    error_rate = len(errors) / len(author_df)
    print(f"\n{author} ({len(author_df)} samples)")
    print(f"  Error rate: {error_rate:.4f} ({len(errors)}/{len(author_df)})")

    if len(errors) > 0:
        # Most common misclassifications
        confusion_counts = errors['pred_class'].value_counts()
        print(f"  Most confused with:")
        for confused_author, count in confusion_counts.items():
            pct = count / len(errors) * 100
            print(f"    {confused_author}: {count} ({pct:.1f}% of errors)")

# Hardest examples (lowest true class probability)
print("\n" + "=" * 80)
print("HARDEST EXAMPLES (Top 10 lowest true class probability)")
print("=" * 80)
hardest = train_df.nsmallest(10, 'true_prob')[['author', 'pred_class', 'true_prob', 'max_prob', 'text']]
for idx, row in hardest.iterrows():
    print(f"\nTrue: {row['author']}, Predicted: {row['pred_class']}, P(true)={row['true_prob']:.4f}")
    text_preview = row['text'][:120] + '...' if len(row['text']) > 120 else row['text']
    print(f"  {text_preview}")

# Text length analysis
print("\n" + "=" * 80)
print("TEXT LENGTH ANALYSIS")
print("=" * 80)
train_df['text_len'] = train_df['text'].str.split().str.len()
correct_df = train_df[train_df['correct']]
incorrect_df = train_df[~train_df['correct']]

print(f"Correct predictions - Mean length: {correct_df['text_len'].mean():.1f} words")
print(f"Incorrect predictions - Mean length: {incorrect_df['text_len'].mean():.1f} words")
print(f"Difference: {incorrect_df['text_len'].mean() - correct_df['text_len'].mean():.1f} words")

# Confidence analysis
print("\n" + "=" * 80)
print("CONFIDENCE ANALYSIS")
print("=" * 80)
print(f"Correct predictions - Mean confidence: {correct_df['max_prob'].mean():.4f}")
print(f"Incorrect predictions - Mean confidence: {incorrect_df['max_prob'].mean():.4f}")

# Classification report
print("\n" + "=" * 80)
print("CLASSIFICATION REPORT")
print("=" * 80)
print(classification_report(train_df['author'], train_df['pred_class'],
                          target_names=authors, digits=4))

print("\n" + "=" * 80)
print("KEY INSIGHTS")
print("=" * 80)
print("1. Which author pairs are most confused?")
for i, true_author in enumerate(authors):
    for j, pred_author in enumerate(authors):
        if i != j and cm[i,j] > 100:  # Significant confusion
            pct = cm[i,j] / cm[i].sum() * 100
            print(f"   {true_author} → {pred_author}: {cm[i,j]} ({pct:.1f}%)")

print("\n2. Are shorter/longer texts harder to classify?")
print(f"   {'Correct' if correct_df['text_len'].mean() > incorrect_df['text_len'].mean() else 'Incorrect'} "
      f"predictions tend to be longer")

print("\n3. Model calibration:")
avg_conf_correct = correct_df['max_prob'].mean()
avg_conf_incorrect = incorrect_df['max_prob'].mean()
print(f"   Average confidence on correct: {avg_conf_correct:.4f}")
print(f"   Average confidence on incorrect: {avg_conf_incorrect:.4f}")
print(f"   {'Well-calibrated' if avg_conf_correct > avg_conf_incorrect + 0.1 else 'May be overconfident'}")

print("\n" + "=" * 80)
