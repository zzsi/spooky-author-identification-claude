"""
Experiment 2: TF-IDF + LightGBM

Test whether gradient boosting can outperform linear model.
Same features as exp01 but with LightGBM classifier.
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import FeatureUnion
from lightgbm import LGBMClassifier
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

# Create feature extractor (reuse same as exp01)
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

# Create LightGBM model
model = LGBMClassifier(
    objective='multiclass',
    num_class=3,
    metric='multi_logloss',
    n_estimators=500,
    learning_rate=0.05,
    max_depth=5,
    num_leaves=31,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=0.1,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1,
    verbose=-1
)

# Run cross-validation
results = run_cv_experiment(
    X_train=X_train,
    y_train=y_train,
    model=model,
    experiment_id='exp02',
    description='TF-IDF (word 1-2 + char 3-5) + LightGBM',
    model_family='LightGBM',
    params='n_est=500, lr=0.05, depth=5, subsample=0.8',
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

# Only save submission if this beats exp01
# exp01 baseline: 0.4299 ± 0.0062, CI: [0.4213, 0.4385]
exp01_ci_high = 0.4385

if results['ci_high'] < exp01_ci_high:
    print(f"\nExp02 BEATS exp01! (CI {results['ci_low']:.4f}-{results['ci_high']:.4f} vs exp01 {0.4213:.4f}-{exp01_ci_high:.4f})")
    create_submission(
        test_ids=test['id'],
        predictions=test_proba,
        label_encoder=label_encoder,
        filepath='submission.csv'
    )

    # Save model artifacts
    print("\nSaving model artifacts...")
    with open('exp02_vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)
    with open('exp02_model.pkl', 'wb') as f:
        pickle.dump(model, f)
else:
    print(f"\nExp02 does NOT clearly beat exp01. CIs overlap.")
    print(f"  exp01: {0.4213:.4f}-{exp01_ci_high:.4f}")
    print(f"  exp02: {results['ci_low']:.4f}-{results['ci_high']:.4f}")
    print("Keeping exp01 submission.")

    # Save predictions for potential ensembling
    with open('exp02_test_proba.pkl', 'wb') as f:
        pickle.dump(test_proba, f)

print("\nExperiment 2 complete!")
