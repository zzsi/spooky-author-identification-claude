"""
Experiment 1: TF-IDF + Logistic Regression (Baseline)

Features:
- Word n-grams (1-2)
- Character n-grams (3-5)
- Large vocabulary to capture rare author-specific words
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline, FeatureUnion
from experiment_runner import (
    load_data, run_cv_experiment, append_to_experiments_csv, create_submission
)
import pickle

print("Loading data...")
train, test = load_data()

# Encode labels
label_encoder = LabelEncoder()
y_train = label_encoder.fit_transform(train['author'])

print(f"Classes: {label_encoder.classes_}")
print(f"Train shape: {train.shape}, Test shape: {test.shape}")

# Create feature extractor
print("\nBuilding TF-IDF features...")
vectorizer = FeatureUnion([
    ('word_tfidf', TfidfVectorizer(
        analyzer='word',
        ngram_range=(1, 2),
        max_features=50000,
        min_df=2,
        sublinear_tf=True
    )),
    ('char_tfidf', TfidfVectorizer(
        analyzer='char',
        ngram_range=(3, 5),
        max_features=30000,
        min_df=2,
        sublinear_tf=True
    ))
])

X_train = vectorizer.fit_transform(train['text'])
print(f"Feature matrix shape: {X_train.shape}")

# Create model
model = LogisticRegression(
    C=2.0,
    class_weight='balanced',
    solver='saga',
    max_iter=1000,
    random_state=42,
    n_jobs=-1
)

# Run cross-validation
results = run_cv_experiment(
    X_train=X_train,
    y_train=y_train,
    model=model,
    experiment_id='exp01',
    description='TF-IDF (word 1-2 + char 3-5) + LogisticRegression',
    model_family='LogisticRegression',
    params='C=2.0, class_weight=balanced, solver=saga',
    features='TF-IDF: word(1-2) 50k + char(3-5) 30k',
    n_splits=5,
    random_state=42
)

# Append results to experiments.csv
append_to_experiments_csv(results)

# Train on full training set and generate predictions
print("\nTraining on full dataset for submission...")
model.fit(X_train, y_train)

# Transform test data
X_test = vectorizer.transform(test['text'])

# Predict
test_proba = model.predict_proba(X_test)

# Create submission
create_submission(
    test_ids=test['id'],
    predictions=test_proba,
    label_encoder=label_encoder,
    filepath='submission.csv'
)

# Save model artifacts for potential reuse
print("\nSaving model artifacts...")
with open('exp01_vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)
with open('exp01_model.pkl', 'wb') as f:
    pickle.dump(model, f)
with open('exp01_label_encoder.pkl', 'wb') as f:
    pickle.dump(label_encoder, f)

print("\nExperiment 1 complete!")
