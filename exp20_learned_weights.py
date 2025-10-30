#!/usr/bin/env python3
"""
Experiment 20: Learned Ensemble Weights (Per-Sample)

Strategy:
1. Train base models (LogReg + MLP) with 3 seeds as in exp15
2. Extract confidence features from base model predictions
3. Train small meta-MLP to predict optimal per-sample weights
4. Compare to exp15's fixed 0.3/0.7 weights

Expected: 0.3-1.0% improvement if per-sample weights help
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
from scipy.stats import entropy

SEEDS = [42, 123, 456]
N_FOLDS = 5
TIMEOUT_PER_FOLD = 25 * 60  # 25 minutes per fold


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


class WeightPredictorMLP(nn.Module):
    """Small MLP to predict per-sample weights: features -> weight for LogReg"""
    def __init__(self, n_features):
        super().__init__()
        self.fc1 = nn.Linear(n_features, 8)
        self.fc2 = nn.Linear(8, 4)
        self.fc3 = nn.Linear(4, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.sigmoid(self.fc3(x))  # Output in [0, 1]
        return x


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


def extract_confidence_features(lr_proba, mlp_proba):
    """Extract confidence and agreement features from base model predictions"""
    features = []

    # Entropy of predictions (uncertainty)
    lr_entropy = entropy(lr_proba.T)
    mlp_entropy = entropy(mlp_proba.T)
    features.append(lr_entropy.reshape(-1, 1))
    features.append(mlp_entropy.reshape(-1, 1))

    # Max probability (confidence)
    lr_max_proba = np.max(lr_proba, axis=1).reshape(-1, 1)
    mlp_max_proba = np.max(mlp_proba, axis=1).reshape(-1, 1)
    features.append(lr_max_proba)
    features.append(mlp_max_proba)

    # Prediction agreement (L1 distance)
    pred_agreement = np.abs(lr_proba - mlp_proba).sum(axis=1).reshape(-1, 1)
    features.append(pred_agreement)

    # Std across classes
    lr_std = np.std(lr_proba, axis=1).reshape(-1, 1)
    mlp_std = np.std(mlp_proba, axis=1).reshape(-1, 1)
    features.append(lr_std)
    features.append(mlp_std)

    return np.hstack(features)


def train_weight_predictor(conf_features, y_true, lr_proba, mlp_proba, lr=0.001, max_epochs=100, patience=10):
    """Train weight predictor to minimize log loss"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Convert to tensors
    X_t = torch.FloatTensor(conf_features).to(device)
    lr_proba_t = torch.FloatTensor(lr_proba).to(device)
    mlp_proba_t = torch.FloatTensor(mlp_proba).to(device)
    y_t = torch.LongTensor(y_true).to(device)

    # Create model
    model = WeightPredictorMLP(conf_features.shape[1]).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.NLLLoss()

    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None

    for epoch in range(max_epochs):
        model.train()
        optimizer.zero_grad()

        # Predict weights for LogReg
        weights_lr = model(X_t)
        weights_mlp = 1 - weights_lr

        # Combine predictions with learned weights
        combined_proba = weights_lr * lr_proba_t + weights_mlp * mlp_proba_t

        # Compute loss
        loss = criterion(torch.log(combined_proba + 1e-15), y_t)
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            val_loss = loss.item()
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_model_state = model.state_dict()
            else:
                patience_counter += 1

            if patience_counter >= patience:
                break

    # Restore best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    return model


def main():
    print("=" * 80)
    print("Experiment 20: Learned Ensemble Weights (Per-Sample)")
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

    # Cross-validation
    print(f"\n3. Cross-validation with learned per-sample weights...")
    print(f"   Using {len(SEEDS)} seeds: {SEEDS}")

    cv_scores = []
    fold_times = []

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

    test_preds = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        fold_start = time.time()
        print(f"\n   Fold {fold_idx + 1}/{N_FOLDS}")

        X_train_fold = X[train_idx]
        y_train_fold = y[train_idx]
        X_val_fold = X[val_idx]
        y_val_fold = y[val_idx]

        # Train base models with multiple seeds and average
        lr_train_proba_list = []
        lr_val_proba_list = []
        lr_test_proba_list = []

        mlp_train_proba_list = []
        mlp_val_proba_list = []
        mlp_test_proba_list = []

        for seed in SEEDS:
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
            lr_train_proba_list.append(lr.predict_proba(X_train_fold))
            lr_val_proba_list.append(lr.predict_proba(X_val_fold))
            lr_test_proba_list.append(lr.predict_proba(X_test))

            # MLP
            mlp = train_mlp(X_train_fold, y_train_fold, X_val_fold, y_val_fold, seed=seed)
            mlp_train_proba_list.append(predict_mlp(mlp, X_train_fold))
            mlp_val_proba_list.append(predict_mlp(mlp, X_val_fold))
            mlp_test_proba_list.append(predict_mlp(mlp, X_test))

        # Average predictions across seeds
        lr_train_proba = np.mean(lr_train_proba_list, axis=0)
        lr_val_proba = np.mean(lr_val_proba_list, axis=0)
        lr_test_proba = np.mean(lr_test_proba_list, axis=0)

        mlp_train_proba = np.mean(mlp_train_proba_list, axis=0)
        mlp_val_proba = np.mean(mlp_val_proba_list, axis=0)
        mlp_test_proba = np.mean(mlp_test_proba_list, axis=0)

        # Extract confidence features
        conf_features_train = extract_confidence_features(lr_train_proba, mlp_train_proba)
        conf_features_val = extract_confidence_features(lr_val_proba, mlp_val_proba)
        conf_features_test = extract_confidence_features(lr_test_proba, mlp_test_proba)

        # Train weight predictor
        print(f"     Training weight predictor...")
        weight_model = train_weight_predictor(
            conf_features_train, y_train_fold,
            lr_train_proba, mlp_train_proba
        )

        # Predict validation
        device = next(weight_model.parameters()).device
        weight_model.eval()
        with torch.no_grad():
            conf_val_t = torch.FloatTensor(conf_features_val).to(device)
            weights_lr_val = weight_model(conf_val_t).cpu().numpy()
            weights_mlp_val = 1 - weights_lr_val

        val_proba = weights_lr_val * lr_val_proba + weights_mlp_val * mlp_val_proba
        fold_loss = log_loss(y_val_fold, val_proba)
        cv_scores.append(fold_loss)

        # Predict test
        with torch.no_grad():
            conf_test_t = torch.FloatTensor(conf_features_test).to(device)
            weights_lr_test = weight_model(conf_test_t).cpu().numpy()
            weights_mlp_test = 1 - weights_lr_test

        test_proba = weights_lr_test * lr_test_proba + weights_mlp_test * mlp_test_proba
        test_preds.append(test_proba)

        fold_time = time.time() - fold_start
        fold_times.append(fold_time)

        avg_lr_weight = weights_lr_val.mean()
        print(f"     Log loss: {fold_loss:.4f}, Avg LR weight: {avg_lr_weight:.3f}, Time: {fold_time:.1f}s")

        # Check timeout
        if fold_time > TIMEOUT_PER_FOLD:
            print(f"     WARNING: Fold {fold_idx + 1} exceeded timeout ({TIMEOUT_PER_FOLD}s)")

    # Calculate CV statistics
    cv_mean = np.mean(cv_scores)
    cv_std = np.std(cv_scores)
    ci_95 = 1.96 * cv_std / np.sqrt(N_FOLDS)
    ci_low = cv_mean - ci_95
    ci_high = cv_mean + ci_95

    total_time = time.time() - start_time

    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)
    print(f"CV Log Loss: {cv_mean:.4f} ± {cv_std:.4f}")
    print(f"95% CI: [{ci_low:.4f}, {ci_high:.4f}]")
    print(f"Per-fold scores: {[f'{s:.4f}' for s in cv_scores]}")
    print(f"Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"Avg time per fold: {np.mean(fold_times):.1f}s")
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
        'log_loss': cv_scores,
        'fit_time_s': fold_times
    })
    results_df.to_csv('exp20_results.csv', index=False)
    print(f"\nResults saved to exp20_results.csv")

    # Average test predictions
    final_test_proba = np.mean(test_preds, axis=0)

    # Save submission
    submission = pd.DataFrame({
        'id': test_df['id'],
        'EAP': final_test_proba[:, 0],
        'HPL': final_test_proba[:, 1],
        'MWS': final_test_proba[:, 2]
    })
    submission.to_csv('exp20_submission.csv', index=False)
    print(f"Submission saved to exp20_submission.csv")

    # Append to experiments.csv
    exp_record = {
        'id': 'exp20',
        'description': 'Learned per-sample weights: confidence features → weight predictor MLP',
        'task_type': 'classification',
        'model_family': 'Meta-Learning Ensemble',
        'params': 'Base: LogReg(C=10) + MLP(256→128, lr=0.0005), Meta: MLP(8→4→1), 3 seeds',
        'features': 'TF-IDF: word(1, 2) + char(3, 5), 160000 features + 7 confidence features',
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
