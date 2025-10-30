#!/usr/bin/env python3
"""
Experiment 18: Batch Normalization MLP for training stability
Test whether BatchNorm layers improve convergence and generalization
"""
import time
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss
from scipy.stats import t
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# Config
SEED = 42
N_FOLDS = 5
RANDOM_STATE = 42

# MLP with Batch Normalization
class MLPWithBatchNorm(nn.Module):
    def __init__(self, input_dim, hidden_dim1=256, hidden_dim2=128, output_dim=3, dropout_rate=0.3):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim1)
        self.bn1 = nn.BatchNorm1d(hidden_dim1)
        self.dropout1 = nn.Dropout(dropout_rate)

        self.fc2 = nn.Linear(hidden_dim1, hidden_dim2)
        self.bn2 = nn.BatchNorm1d(hidden_dim2)
        self.dropout2 = nn.Dropout(dropout_rate)

        self.fc3 = nn.Linear(hidden_dim2, output_dim)

    def forward(self, x):
        x = self.fc1(x)
        x = self.bn1(x)
        x = torch.relu(x)
        x = self.dropout1(x)

        x = self.fc2(x)
        x = self.bn2(x)
        x = torch.relu(x)
        x = self.dropout2(x)

        x = self.fc3(x)
        return x

def train_mlp(X_train, y_train, X_val, y_val, lr=0.0005, batch_size=64, max_epochs=100, patience=5):
    """Train MLP with BatchNorm and early stopping"""
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = torch.device('cpu')
    input_dim = X_train.shape[1]
    model = MLPWithBatchNorm(input_dim).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Create data loaders
    train_dataset = TensorDataset(
        torch.FloatTensor(X_train.toarray()),
        torch.LongTensor(y_train)
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    X_val_tensor = torch.FloatTensor(X_val.toarray()).to(device)
    y_val_tensor = torch.LongTensor(y_val).to(device)

    best_val_loss = float('inf')
    patience_counter = 0
    epochs_trained = 0

    for epoch in range(max_epochs):
        # Training
        model.train()
        train_loss = 0
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # Validation
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_tensor)
            val_loss = criterion(val_outputs, y_val_tensor).item()

        epochs_trained = epoch + 1

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    return model, epochs_trained

def predict_mlp(model, X):
    """Get probability predictions from MLP"""
    device = torch.device('cpu')
    model.eval()
    with torch.no_grad():
        X_tensor = torch.FloatTensor(X.toarray()).to(device)
        outputs = model(X_tensor)
        proba = torch.softmax(outputs, dim=1).cpu().numpy()
    return proba

# Load data
train_df = pd.read_csv('data/train.csv')
X_text = train_df['text'].values
y = train_df['author'].values

# Encode labels
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Create TF-IDF features (same as previous experiments)
print("Creating TF-IDF features...")
vectorizer = TfidfVectorizer(
    max_features=80000,
    ngram_range=(1, 2),
    analyzer='word',
    sublinear_tf=True,
    min_df=2
)
vectorizer_char = TfidfVectorizer(
    max_features=80000,
    ngram_range=(3, 5),
    analyzer='char',
    sublinear_tf=True,
    min_df=2
)

from scipy.sparse import hstack

# Fit vectorizers on full training data
X_word = vectorizer.fit_transform(X_text)
X_char = vectorizer_char.fit_transform(X_text)
X_combined = hstack([X_word, X_char])

print(f"Combined feature shape: {X_combined.shape}")

# Cross-validation
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
fold_scores = []
epochs_per_fold = []
start_time = time.time()

for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_combined, y_encoded), 1):
    print(f"\n=== Fold {fold_idx}/{N_FOLDS} ===")

    X_train, X_val = X_combined[train_idx], X_combined[val_idx]
    y_train, y_val = y_encoded[train_idx], y_encoded[val_idx]

    # Train MLP with BatchNorm
    print(f"  Training MLP with BatchNorm (lr=0.0005)...")
    model, epochs = train_mlp(X_train, y_train, X_val, y_val)
    epochs_per_fold.append(epochs)

    # Predict
    y_pred = predict_mlp(model, X_val)

    # Compute log loss
    fold_loss = log_loss(y_val, y_pred)
    fold_scores.append(fold_loss)
    print(f"  Fold {fold_idx} log_loss: {fold_loss:.4f} (trained {epochs} epochs)")

elapsed_time = time.time() - start_time

# Compute statistics
mean_score = np.mean(fold_scores)
std_score = np.std(fold_scores, ddof=1)
n = len(fold_scores)
t_val = t.ppf(0.975, n-1)
margin = t_val * (std_score / np.sqrt(n))
ci_low = mean_score - margin
ci_high = mean_score + margin

print("\n" + "="*60)
print("EXPERIMENT 18: BATCH NORMALIZATION MLP")
print("="*60)
print(f"Architecture: Dense(256) → BN → ReLU → Dropout(0.3) → Dense(128) → BN → ReLU → Dropout(0.3) → Dense(3)")
print(f"Learning rate: 0.0005")
print(f"Seed: {SEED}")
print(f"Average epochs trained: {np.mean(epochs_per_fold):.1f}")
print(f"\nPer-fold scores: {[f'{s:.4f}' for s in fold_scores]}")
print(f"Mean log_loss: {mean_score:.4f} ± {std_score:.4f}")
print(f"95% CI: [{ci_low:.4f}, {ci_high:.4f}]")
print(f"Total time: {elapsed_time:.1f}s ({elapsed_time/60:.1f} min)")
print(f"Time per fold: {elapsed_time/N_FOLDS:.1f}s")

# Save results
results = pd.DataFrame([{
    'experiment': 'exp18',
    'description': 'MLP with Batch Normalization',
    'architecture': 'Dense(256)->BN->ReLU->Dropout->Dense(128)->BN->ReLU->Dropout->Dense(3)',
    'learning_rate': 0.0005,
    'seed': SEED,
    'avg_epochs': np.mean(epochs_per_fold),
    'cv_mean': mean_score,
    'cv_std': std_score,
    'ci_low': ci_low,
    'ci_high': ci_high,
    'fold_scores': str(fold_scores),
    'epochs_per_fold': str(epochs_per_fold),
    'fit_time_s': elapsed_time
}])
results.to_csv('exp18_results.csv', index=False)
print("\nResults saved to exp18_results.csv")

# Compare with exp13 (MLP without BatchNorm: 0.3519 ± 0.0127, CI [0.3362, 0.3676])
exp13_mean = 0.3519
exp13_ci = [0.3362, 0.3676]
improvement_pct = ((exp13_mean - mean_score) / exp13_mean) * 100

print("\n" + "="*60)
print("COMPARISON WITH EXP13 (MLP without BatchNorm)")
print("="*60)
print(f"exp13 (no BN): {exp13_mean:.4f}, CI {exp13_ci}")
print(f"exp18 (with BN): {mean_score:.4f}, CI [{ci_low:.4f}, {ci_high:.4f}]")
print(f"Change: {improvement_pct:+.2f}%")

if mean_score < exp13_mean:
    print("✓ BatchNorm improved performance")
else:
    print("✗ BatchNorm did not improve performance")

# Compare with exp15 (3-seed ensemble: 0.3447 ± 0.0070, CI [0.3360, 0.3534])
exp15_mean = 0.3447
exp15_ci = [0.3360, 0.3534]
improvement_vs_exp15_pct = ((exp15_mean - mean_score) / exp15_mean) * 100

print("\n" + "="*60)
print("COMPARISON WITH EXP15 (3-seed ensemble, current best)")
print("="*60)
print(f"exp15: {exp15_mean:.4f}, CI {exp15_ci}")
print(f"exp18: {mean_score:.4f}, CI [{ci_low:.4f}, {ci_high:.4f}]")
print(f"Change: {improvement_vs_exp15_pct:+.2f}%")

if ci_high < exp15_ci[0]:
    print("✓ Non-overlapping CIs - SIGNIFICANT IMPROVEMENT!")
elif mean_score < exp15_mean:
    print("✓ Lower mean but CIs overlap - marginal improvement")
else:
    print("✗ No improvement over exp15")
