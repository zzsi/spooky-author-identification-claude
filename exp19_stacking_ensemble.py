#!/usr/bin/env python3
"""
Experiment 19: Stacking Ensemble with Meta-Learner

Strategy:
1. Generate out-of-fold predictions from base models (LogReg + MLP) with 3 seeds
2. Train LogReg meta-learner on concatenated OOF predictions
3. Compare to exp15's fixed 0.3/0.7 weights

Expected: 0.5-1.5% improvement if meta-learner finds better combination
"""

import time
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

SEEDS = [42, 123, 456]
N_FOLDS = 5
TIMEOUT_PER_FOLD = 30 * 60  # 30 minutes per fold


class SimpleMLP(nn.Module):
    """2-layer MLP: 256 -> 128 -> 3"""
    def __init__(self, input_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 256)
        self.dropout1 = nn.Dropout(0.3)
        self.fc2 = nn.Linear(256, 128)
        self.dropout2 = nn.Dropout(0.3)
        self.fc3 = nn.Linear(128, 3)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.dropout1(x)
        x = torch.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        return torch.softmax(x, dim=1)


def train_mlp(X_train, y_train, X_val, y_val, seed=42, lr=0.0005, max_epochs=50, patience=5):
    """Train MLP with early stopping"""
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Convert to PyTorch tensors
    X_train_t = torch.FloatTensor(X_train.toarray()).to(device)
    y_train_t = torch.LongTensor(y_train).to(device)
    X_val_t = torch.FloatTensor(X_val.toarray()).to(device)
    y_val_t = torch.LongTensor(y_val).to(device)

    # Create model
    model = SimpleMLP(X_train.shape[1]).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    # Training loop with early stopping
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None

    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

    for epoch in range(max_epochs):
        model.train()
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

        # Validation
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_t)
            val_loss = criterion(val_outputs, y_val_t).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = model.state_dict()
        else:
            patience_counter += 1

        if patience_counter >= patience:
            break

    # Restore best model
    model.load_state_dict(best_model_state)
    return model


def predict_mlp(model, X):
    """Get predictions from MLP"""
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        X_t = torch.FloatTensor(X.toarray()).to(device)
        outputs = model(X_t)
        return outputs.cpu().numpy()


def main():
    print("=" * 80)
    print("Experiment 19: Stacking Ensemble with Meta-Learner")
    print("=" * 80)

    start_time = time.time()

    # Load data
    print("\n1. Loading data...")
    train_df = pd.read_csv('data/train.csv')
    test_df = pd.read_csv('data/test.csv')

    X_text = train_df['text'].values
    y = train_df['author'].map({'EAP': 0, 'HPL': 1, 'MWS': 2}).values
    X_test_text = test_df['text'].values

    print(f"   Train shape: {train_df.shape}, Test shape: {test_df.shape}")

    # Create TF-IDF features
    print("\n2. Creating TF-IDF features...")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=80000,
        sublinear_tf=True,
        analyzer='word'
    )
    vectorizer_char = TfidfVectorizer(
        ngram_range=(3, 5),
        max_features=80000,
        sublinear_tf=True,
        analyzer='char'
    )

    X_word = vectorizer.fit_transform(X_text)
    X_char = vectorizer_char.fit_transform(X_text)

    from scipy.sparse import hstack
    X = hstack([X_word, X_char])

    X_test_word = vectorizer.transform(X_test_text)
    X_test_char = vectorizer_char.transform(X_test_text)
    X_test = hstack([X_test_word, X_test_char])

    print(f"   Feature shape: {X.shape}")

    # Stage 1: Generate out-of-fold predictions from base models
    print("\n3. Stage 1: Generating OOF predictions from base models...")
    print(f"   Using {len(SEEDS)} seeds: {SEEDS}")

    oof_preds = np.zeros((len(X_text), 3 * 2 * len(SEEDS)))  # 3 classes * 2 models * 3 seeds
    test_preds = np.zeros((len(X_test_text), 3 * 2 * len(SEEDS)))

    cv_scores = []
    fold_times = []

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        fold_start = time.time()
        print(f"\n   Fold {fold_idx + 1}/{N_FOLDS}")

        X_train_fold = X[train_idx]
        y_train_fold = y[train_idx]
        X_val_fold = X[val_idx]
        y_val_fold = y[val_idx]

        # Train models with multiple seeds
        fold_oof_preds = []
        fold_test_preds = []

        for seed_idx, seed in enumerate(SEEDS):
            print(f"     Seed {seed}...")

            # LogReg
            lr = LogisticRegression(
                C=10.0,
                class_weight='balanced',
                solver='saga',
                max_iter=1000,
                random_state=seed,
                n_jobs=-1
            )
            lr.fit(X_train_fold, y_train_fold)
            lr_val_proba = lr.predict_proba(X_val_fold)
            lr_test_proba = lr.predict_proba(X_test)

            # MLP
            mlp = train_mlp(X_train_fold, y_train_fold, X_val_fold, y_val_fold, seed=seed)
            mlp_val_proba = predict_mlp(mlp, X_val_fold)
            mlp_test_proba = predict_mlp(mlp, X_test)

            fold_oof_preds.append(lr_val_proba)
            fold_oof_preds.append(mlp_val_proba)
            fold_test_preds.append(lr_test_proba)
            fold_test_preds.append(mlp_test_proba)

        # Store OOF predictions for this fold
        fold_oof_concat = np.hstack(fold_oof_preds)
        oof_preds[val_idx] = fold_oof_concat

        # Average test predictions across this fold
        fold_test_concat = np.hstack(fold_test_preds)
        test_preds += fold_test_concat / N_FOLDS

        fold_time = time.time() - fold_start
        fold_times.append(fold_time)

        print(f"     Fold time: {fold_time:.1f}s")

        # Check timeout
        if fold_time > TIMEOUT_PER_FOLD:
            print(f"     WARNING: Fold {fold_idx + 1} exceeded timeout ({TIMEOUT_PER_FOLD}s)")

    # Stage 2: Train meta-learner on OOF predictions
    print("\n4. Stage 2: Training meta-learner on OOF predictions...")

    meta_cv_scores = []
    meta_fold_times = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(oof_preds, y)):
        fold_start = time.time()
        print(f"   Fold {fold_idx + 1}/{N_FOLDS}")

        X_meta_train = oof_preds[train_idx]
        y_meta_train = y[train_idx]
        X_meta_val = oof_preds[val_idx]
        y_meta_val = y[val_idx]

        # Train meta-learner (LogReg)
        meta_lr = LogisticRegression(
            C=1.0,
            class_weight='balanced',
            solver='lbfgs',
            max_iter=1000,
            random_state=42
        )
        meta_lr.fit(X_meta_train, y_meta_train)

        # Predict on validation fold
        meta_val_proba = meta_lr.predict_proba(X_meta_val)
        fold_loss = log_loss(y_meta_val, meta_val_proba)
        meta_cv_scores.append(fold_loss)

        fold_time = time.time() - fold_start
        meta_fold_times.append(fold_time)

        print(f"     Log loss: {fold_loss:.4f}, Time: {fold_time:.1f}s")

    # Calculate CV statistics
    cv_mean = np.mean(meta_cv_scores)
    cv_std = np.std(meta_cv_scores)
    ci_95 = 1.96 * cv_std / np.sqrt(N_FOLDS)
    ci_low = cv_mean - ci_95
    ci_high = cv_mean + ci_95

    total_time = time.time() - start_time

    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)
    print(f"CV Log Loss: {cv_mean:.4f} ± {cv_std:.4f}")
    print(f"95% CI: [{ci_low:.4f}, {ci_high:.4f}]")
    print(f"Per-fold scores: {[f'{s:.4f}' for s in meta_cv_scores]}")
    print(f"Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"Avg time per fold (Stage 1): {np.mean(fold_times):.1f}s")
    print(f"Avg time per fold (Stage 2): {np.mean(meta_fold_times):.1f}s")
    print("=" * 80)

    # Compare to exp15
    exp15_mean = 0.3447
    improvement_pct = (exp15_mean - cv_mean) / exp15_mean * 100
    if cv_mean < exp15_mean:
        print(f"\n✓ IMPROVEMENT: {improvement_pct:.2f}% better than exp15 ({exp15_mean:.4f})")
    else:
        print(f"\n✗ NO IMPROVEMENT: {improvement_pct:.2f}% worse than exp15 ({exp15_mean:.4f})")

    # Save results
    results_df = pd.DataFrame({
        'fold': list(range(1, N_FOLDS + 1)),
        'log_loss': meta_cv_scores,
        'fit_time_s': [ft + mft for ft, mft in zip(fold_times, meta_fold_times)]
    })
    results_df.to_csv('exp19_results.csv', index=False)
    print(f"\nResults saved to exp19_results.csv")

    # Train final meta-learner on all OOF predictions for submission
    print("\n5. Training final meta-learner for submission...")
    final_meta_lr = LogisticRegression(
        C=1.0,
        class_weight='balanced',
        solver='lbfgs',
        max_iter=1000,
        random_state=42
    )
    final_meta_lr.fit(oof_preds, y)

    # Generate test predictions
    final_test_proba = final_meta_lr.predict_proba(test_preds)

    # Save submission
    submission = pd.DataFrame({
        'id': test_df['id'],
        'EAP': final_test_proba[:, 0],
        'HPL': final_test_proba[:, 1],
        'MWS': final_test_proba[:, 2]
    })
    submission.to_csv('exp19_submission.csv', index=False)
    print(f"Submission saved to exp19_submission.csv")

    # Append to experiments.csv
    exp_record = {
        'id': 'exp19',
        'description': 'Stacking ensemble: LogReg + MLP (3 seeds) → LogReg meta-learner',
        'task_type': 'classification',
        'model_family': 'Stacking Ensemble',
        'params': 'Base: LogReg(C=10) + MLP(256→128, lr=0.0005), Meta: LogReg(C=1.0), 3 seeds',
        'features': 'TF-IDF: word(1, 2) + char(3, 5), 160000 features',
        'metric_name': 'log_loss',
        'higher_is_better': False,
        'fold_scheme': '5-fold StratifiedKFold',
        'cv_mean': cv_mean,
        'cv_std': cv_std,
        'ci_low': ci_low,
        'ci_high': ci_high,
        'fit_time_s': total_time,
        'seeds': str(SEEDS)
    }

    exp_df = pd.DataFrame([exp_record])
    exp_df.to_csv('experiments.csv', mode='a', header=False, index=False)
    print("\nExperiment record appended to experiments.csv")


if __name__ == '__main__':
    main()
