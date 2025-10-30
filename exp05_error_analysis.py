#!/usr/bin/env python3
"""
Error Analysis for exp05 (C=10.0)
Understand which predictions fail and why
"""
import pandas as pd
import numpy as np
import pickle
import time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, confusion_matrix
from scipy.sparse import hstack
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("ERROR ANALYSIS: exp05 (C=10.0)")
print("=" * 80)

# Load data
print("\nLoading data...")
train_df = pd.read_csv('data/train.csv')

# Encode labels
le = LabelEncoder()
y = le.fit_transform(train_df['author'])

# Build features (same as exp05)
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

X_word = vectorizer.fit_transform(train_df['text'])
X_char = vectorizer_char.fit_transform(train_df['text'])
X = hstack([X_word, X_char])

# Generate out-of-fold predictions with C=10.0
print("\nGenerating OOF predictions (5-fold CV, C=10.0)...")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros((len(train_df), 3))

for fold, (train_idx, val_idx) in enumerate(cv.split(X, y), 1):
    print(f"  Fold {fold}...")
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    clf = LogisticRegression(
        C=10.0,
        class_weight='balanced',
        solver='saga',
        max_iter=1000,
        random_state=42
    )
    clf.fit(X_train, y_train)
    oof_preds[val_idx] = clf.predict_proba(X_val)

# Create analysis dataframe
print("\nBuilding analysis dataframe...")
train_df['text_length'] = train_df['text'].apply(lambda x: len(x.split()))
train_df['true_label'] = train_df['author']
train_df['true_label_idx'] = y
train_df['pred_label_idx'] = oof_preds.argmax(axis=1)
train_df['pred_label'] = le.inverse_transform(train_df['pred_label_idx'])
train_df['correct'] = (train_df['true_label_idx'] == train_df['pred_label_idx'])
train_df['confidence'] = oof_preds.max(axis=1)
train_df['prob_EAP'] = oof_preds[:, 0]
train_df['prob_HPL'] = oof_preds[:, 1]
train_df['prob_MWS'] = oof_preds[:, 2]

# Overall accuracy
accuracy = train_df['correct'].mean()
print(f"\nOverall accuracy: {accuracy:.4f} ({accuracy*100:.1f}%)")

# Analyze errors
errors = train_df[~train_df['correct']]
corrects = train_df[train_df['correct']]

print("\n" + "=" * 80)
print("ERROR PATTERNS")
print("=" * 80)

# Text length analysis
print("\n1. Text Length:")
print(f"   Errors: mean={errors['text_length'].mean():.1f} words, median={errors['text_length'].median():.1f}")
print(f"   Correct: mean={corrects['text_length'].mean():.1f} words, median={corrects['text_length'].median():.1f}")
print(f"   Difference: {errors['text_length'].mean() - corrects['text_length'].mean():.1f} words")

# Confidence analysis
print("\n2. Model Confidence:")
print(f"   Errors: mean={errors['confidence'].mean():.3f}, median={errors['confidence'].median():.3f}")
print(f"   Correct: mean={corrects['confidence'].mean():.3f}, median={corrects['confidence'].median():.3f}")

# Confusion matrix
print("\n3. Confusion Matrix:")
cm = confusion_matrix(train_df['true_label'], train_df['pred_label'], labels=['EAP', 'HPL', 'MWS'])
cm_df = pd.DataFrame(cm, index=['EAP', 'HPL', 'MWS'], columns=['EAP', 'HPL', 'MWS'])
print(cm_df)

# Confusion rates
print("\n4. Per-Class Performance:")
for author in ['EAP', 'HPL', 'MWS']:
    author_df = train_df[train_df['true_label'] == author]
    acc = author_df['correct'].mean()
    print(f"   {author}: {acc:.4f} accuracy ({acc*100:.1f}%), n={len(author_df)}")

# Top confusions
print("\n5. Top Confusion Pairs:")
conf_pairs = errors.groupby(['true_label', 'pred_label']).size().sort_values(ascending=False)
total_by_author = train_df.groupby('true_label').size()
for (true_lbl, pred_lbl), count in conf_pairs.head(6).items():
    rate = count / total_by_author[true_lbl] * 100
    print(f"   {true_lbl} → {pred_lbl}: {count} errors ({rate:.1f}%)")

# Hardest examples
print("\n6. Hardest Examples (lowest confidence on true class):")
train_df['true_class_prob'] = train_df.apply(
    lambda row: oof_preds[row.name, row['true_label_idx']], axis=1
)
hardest = train_df[~train_df['correct']].nsmallest(5, 'true_class_prob')

for idx, row in hardest.iterrows():
    print(f"\n   Text: {row['text'][:100]}...")
    print(f"   True: {row['true_label']}, Pred: {row['pred_label']}")
    print(f"   Probs: EAP={row['prob_EAP']:.3f}, HPL={row['prob_HPL']:.3f}, MWS={row['prob_MWS']:.3f}")
    print(f"   P(true class): {row['true_class_prob']:.3f}")

# Error distribution by length bins
print("\n7. Error Rate by Text Length:")
train_df['length_bin'] = pd.cut(train_df['text_length'], bins=[0, 10, 20, 30, 50, 100, 1000],
                                  labels=['0-10', '11-20', '21-30', '31-50', '51-100', '100+'])
error_by_length = train_df.groupby('length_bin').agg({
    'correct': ['count', 'mean']
}).round(4)
error_by_length.columns = ['count', 'accuracy']
error_by_length['error_rate'] = 1 - error_by_length['accuracy']
print(error_by_length)

print("\n" + "=" * 80)
print("ERROR ANALYSIS COMPLETE")
print("=" * 80)

# Save analysis for reference
train_df.to_csv('exp05_predictions_with_errors.csv', index=False)
print("\nSaved predictions with error flags to: exp05_predictions_with_errors.csv")
