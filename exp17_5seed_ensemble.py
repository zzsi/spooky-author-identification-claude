#!/usr/bin/env python3
"""
Experiment 17: 5-seed ensemble for further variance reduction
Building on exp15's success with 3 seeds, test 5 seeds {42, 123, 456, 789, 1011}
"""
import time
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss
from scipy.stats import t
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# Config
SEEDS = [42, 123, 456, 789, 1011]
LOGREG_WEIGHT = 0.3
MLP_WEIGHT = 0.7
N_FOLDS = 5
RANDOM_STATE = 42

# MLP architecture
class MLPClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim1=256, hidden_dim2=128, output_dim=3, dropout_rate=0.3):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim1)
        self.dropout1 = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(hidden_dim1, hidden_dim2)
        self.dropout2 = nn.Dropout(dropout_rate)
        self.fc3 = nn.Linear(hidden_dim2, output_dim)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.dropout1(x)
        x = torch.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        return x

def train_mlp(X_train, y_train, X_val, y_val, seed, lr=0.0005, batch_size=64, max_epochs=100, patience=5):
    """Train MLP with early stopping"""
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device('cpu')
    input_dim = X_train.shape[1]
    model = MLPClassifier(input_dim).to(device)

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

    for epoch in range(max_epochs):
        # Training
        model.train()
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

        # Validation
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_tensor)
            val_loss = criterion(val_outputs, y_val_tensor).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    return model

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

# Create TF-IDF features (same as exp15)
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

# Cross-validation with 5 seeds
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
fold_scores = []
start_time = time.time()

for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_combined, y_encoded), 1):
    print(f"\n=== Fold {fold_idx}/{N_FOLDS} ===")

    X_train, X_val = X_combined[train_idx], X_combined[val_idx]
    y_train, y_val = y_encoded[train_idx], y_encoded[val_idx]

    # Train 5 LogReg models (one per seed)
    logreg_preds = []
    for seed in SEEDS:
        lr = LogisticRegression(
            C=10.0,
            class_weight='balanced',
            solver='saga',
            max_iter=1000,
            random_state=seed,
            n_jobs=-1
        )
        lr.fit(X_train, y_train)
        logreg_preds.append(lr.predict_proba(X_val))

    # Average LogReg predictions
    logreg_avg = np.mean(logreg_preds, axis=0)

    # Train 5 MLP models (one per seed)
    mlp_preds = []
    for seed in SEEDS:
        print(f"  Training MLP with seed={seed}...")
        mlp = train_mlp(X_train, y_train, X_val, y_val, seed=seed)
        mlp_preds.append(predict_mlp(mlp, X_val))

    # Average MLP predictions
    mlp_avg = np.mean(mlp_preds, axis=0)

    # Weighted ensemble
    ensemble_pred = LOGREG_WEIGHT * logreg_avg + MLP_WEIGHT * mlp_avg

    # Compute log loss
    fold_loss = log_loss(y_val, ensemble_pred)
    fold_scores.append(fold_loss)
    print(f"  Fold {fold_idx} log_loss: {fold_loss:.4f}")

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
print("EXPERIMENT 17: 5-SEED ENSEMBLE")
print("="*60)
print(f"Seeds: {SEEDS}")
print(f"Models per fold: {len(SEEDS)} LogReg + {len(SEEDS)} MLP = {len(SEEDS)*2} total")
print(f"Ensemble weights: LogReg={LOGREG_WEIGHT}, MLP={MLP_WEIGHT}")
print(f"\nPer-fold scores: {[f'{s:.4f}' for s in fold_scores]}")
print(f"Mean log_loss: {mean_score:.4f} ± {std_score:.4f}")
print(f"95% CI: [{ci_low:.4f}, {ci_high:.4f}]")
print(f"Total time: {elapsed_time:.1f}s ({elapsed_time/60:.1f} min)")
print(f"Time per fold: {elapsed_time/N_FOLDS:.1f}s")

# Save results
results = pd.DataFrame([{
    'experiment': 'exp17',
    'description': '5-seed ensemble (seeds: 42, 123, 456, 789, 1011)',
    'seeds': str(SEEDS),
    'n_models_per_fold': len(SEEDS) * 2,
    'logreg_weight': LOGREG_WEIGHT,
    'mlp_weight': MLP_WEIGHT,
    'cv_mean': mean_score,
    'cv_std': std_score,
    'ci_low': ci_low,
    'ci_high': ci_high,
    'fold_scores': str(fold_scores),
    'fit_time_s': elapsed_time
}])
results.to_csv('exp17_results.csv', index=False)
print("\nResults saved to exp17_results.csv")

# Compare with exp15 (3-seed ensemble: 0.3447 ± 0.0070, CI [0.3360, 0.3534])
exp15_mean = 0.3447
exp15_ci = [0.3360, 0.3534]
improvement_pct = ((exp15_mean - mean_score) / exp15_mean) * 100

print("\n" + "="*60)
print("COMPARISON WITH EXP15 (3-seed ensemble)")
print("="*60)
print(f"exp15: {exp15_mean:.4f}, CI {exp15_ci}")
print(f"exp17: {mean_score:.4f}, CI [{ci_low:.4f}, {ci_high:.4f}]")
print(f"Improvement: {improvement_pct:+.2f}%")

if ci_high < exp15_ci[0]:
    print("✓ Non-overlapping CIs - SIGNIFICANT IMPROVEMENT!")
elif mean_score < exp15_mean:
    print("✓ Lower mean but CIs overlap - marginal improvement")
else:
    print("✗ No improvement over exp15")
