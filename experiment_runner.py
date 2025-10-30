"""
Reusable experiment runner for Spooky Author Identification
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss
import time
from typing import Dict, List, Tuple, Any
import csv
import os
from datetime import datetime

def compute_ci_95(scores: List[float]) -> Tuple[float, float]:
    """Compute 95% confidence interval using t-distribution"""
    from scipy import stats
    mean = np.mean(scores)
    sem = stats.sem(scores)
    ci = stats.t.interval(0.95, len(scores)-1, loc=mean, scale=sem)
    return ci[0], ci[1]

def run_cv_experiment(
    X_train: Any,
    y_train: np.ndarray,
    model,
    experiment_id: str,
    description: str,
    model_family: str,
    params: str,
    features: str,
    n_splits: int = 5,
    random_state: int = 42
) -> Dict:
    """
    Run cross-validation experiment and return results.

    Args:
        X_train: Training features (can be dense or sparse matrix)
        y_train: Training labels
        model: Sklearn-compatible model with fit/predict_proba
        experiment_id: Unique identifier for experiment
        description: Human-readable description
        model_family: Model type (e.g., 'LogisticRegression', 'LightGBM')
        params: String representation of key hyperparameters
        features: Feature description
        n_splits: Number of CV folds
        random_state: Random seed

    Returns:
        Dictionary with experiment results
    """
    print(f"\n{'='*80}")
    print(f"Running Experiment: {experiment_id}")
    print(f"Description: {description}")
    print(f"{'='*80}\n")

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    fold_scores = []
    fold_times = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train), 1):
        print(f"Fold {fold_idx}/{n_splits}...", end=' ', flush=True)

        # Split data
        X_tr, X_val = X_train[train_idx], X_train[val_idx]
        y_tr, y_val = y_train[train_idx], y_train[val_idx]

        # Train
        start_time = time.time()
        model.fit(X_tr, y_tr)
        fit_time = time.time() - start_time

        # Predict
        y_pred_proba = model.predict_proba(X_val)

        # Compute log loss
        score = log_loss(y_val, y_pred_proba)

        fold_scores.append(score)
        fold_times.append(fit_time)

        print(f"log_loss={score:.4f}, time={fit_time:.1f}s")

    # Aggregate results
    cv_mean = np.mean(fold_scores)
    cv_std = np.std(fold_scores)
    ci_low, ci_high = compute_ci_95(fold_scores)
    total_fit_time = np.sum(fold_times)

    print(f"\n{'-'*80}")
    print(f"Results: {cv_mean:.4f} ± {cv_std:.4f}")
    print(f"95% CI: [{ci_low:.4f}, {ci_high:.4f}]")
    print(f"Total fit time: {total_fit_time:.1f}s")
    print(f"{'-'*80}\n")

    results = {
        'id': experiment_id,
        'description': description,
        'task_type': 'classification',
        'model_family': model_family,
        'params': params,
        'features': features,
        'metric_name': 'log_loss',
        'higher_is_better': False,
        'fold_scheme': f'{n_splits}-fold StratifiedKFold',
        'cv_mean': cv_mean,
        'cv_std': cv_std,
        'ci_low': ci_low,
        'ci_high': ci_high,
        'fit_time_s': total_fit_time,
        'seeds': str([random_state]),
        'fold_scores': fold_scores
    }

    return results

def append_to_experiments_csv(results: Dict, filepath: str = 'experiments.csv'):
    """Append experiment results to CSV file"""
    # Remove fold_scores for CSV storage
    results_for_csv = {k: v for k, v in results.items() if k != 'fold_scores'}

    # Create file with header if it doesn't exist
    file_exists = os.path.exists(filepath)

    with open(filepath, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=results_for_csv.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(results_for_csv)

    print(f"Results appended to {filepath}")

def load_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load train and test data"""
    train = pd.read_csv('data/train.csv')
    test = pd.read_csv('data/test.csv')
    return train, test

def create_submission(test_ids: pd.Series, predictions: np.ndarray,
                     label_encoder, filepath: str = 'submission.csv'):
    """
    Create submission file from predictions.

    Args:
        test_ids: Test IDs
        predictions: Predicted probabilities (n_samples, n_classes)
        label_encoder: Sklearn LabelEncoder to get class names
        filepath: Output filepath
    """
    # Get class names in order
    classes = label_encoder.classes_

    # Create submission dataframe
    submission = pd.DataFrame({
        'id': test_ids,
        classes[0]: predictions[:, 0],
        classes[1]: predictions[:, 1],
        classes[2]: predictions[:, 2]
    })

    # Ensure columns are in correct order: id, EAP, HPL, MWS
    submission = submission[['id', 'EAP', 'HPL', 'MWS']]

    # Validate
    assert submission.shape[0] == len(test_ids), "Row count mismatch"
    assert list(submission.columns) == ['id', 'EAP', 'HPL', 'MWS'], "Column mismatch"
    assert not submission.isnull().any().any(), "Contains NaN values"
    assert not np.isinf(submission[['EAP', 'HPL', 'MWS']].values).any(), "Contains inf values"

    # Save
    submission.to_csv(filepath, index=False)
    print(f"Submission saved to {filepath}")
    print(f"Shape: {submission.shape}")
    print(f"First few rows:\n{submission.head()}")

    return submission
