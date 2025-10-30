"""
Experiment 16: MLP with cosine annealing LR schedule
Test whether cosine annealing learning rate helps convergence.
"""

import pandas as pd
import numpy as np
import time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss
import scipy.stats as st
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from scipy.sparse import hstack

# Load data
train = pd.read_csv('data/train.csv')

# Encode labels
le = LabelEncoder()
y = le.fit_transform(train['author'])

# Setup CV
kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("=" * 80)
print("Experiment 16: MLP with cosine annealing LR schedule")
print("=" * 80)

# Define MLP model (same as exp13/exp14)
class SimpleMLP(nn.Module):
    def __init__(self, input_dim, dropout=0.3):
        super(SimpleMLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, 256)
        self.dropout1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(256, 128)
        self.dropout2 = nn.Dropout(dropout)
        self.fc3 = nn.Linear(128, 3)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.dropout1(x)
        x = torch.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        return x

fold_scores = []
fold_times = []

for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(train['text'], y), 1):
    fold_start = time.time()

    X_train_text = train['text'].iloc[train_idx]
    X_val_text = train['text'].iloc[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    print(f"\nFold {fold_idx}/5:")

    # Create TF-IDF features
    vec_word = TfidfVectorizer(
        ngram_range=(1, 2),
        analyzer='word',
        max_features=80000,
        sublinear_tf=True
    )
    vec_char = TfidfVectorizer(
        ngram_range=(3, 5),
        analyzer='char',
        max_features=80000,
        sublinear_tf=True
    )

    X_train_word = vec_word.fit_transform(X_train_text)
    X_train_char = vec_char.fit_transform(X_train_text)
    X_val_word = vec_word.transform(X_val_text)
    X_val_char = vec_char.transform(X_val_text)

    X_train_sparse = hstack([X_train_word, X_train_char])
    X_val_sparse = hstack([X_val_word, X_val_char])

    # Convert to dense for MLP
    X_train_dense = X_train_sparse.toarray()
    X_val_dense = X_val_sparse.toarray()

    X_train_tensor = torch.FloatTensor(X_train_dense)
    y_train_tensor = torch.LongTensor(y_train)
    X_val_tensor = torch.FloatTensor(X_val_dense)
    y_val_tensor = torch.LongTensor(y_val)

    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)

    # Train MLP with cosine annealing
    print(f"  Training MLP with cosine annealing...")
    model = SimpleMLP(X_train_dense.shape[1], dropout=0.3)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)  # Start with higher lr

    # Cosine annealing scheduler
    # T_max = number of epochs, eta_min = minimum learning rate
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20, eta_min=0.0001)

    model.train()
    n_epochs = 20
    best_val_loss = float('inf')
    patience = 5
    patience_counter = 0

    for epoch in range(n_epochs):
        epoch_loss = 0.0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * batch_X.size(0)

        epoch_loss /= len(train_dataset)

        # Validation check
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_tensor)
            val_loss = criterion(val_outputs, y_val_tensor).item()
        model.train()

        # Step the scheduler after each epoch
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # Save best probabilities
            model.eval()
            with torch.no_grad():
                val_logits = model(X_val_tensor)
                best_proba = torch.softmax(val_logits, dim=1).numpy()
            model.train()
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"    Early stopping at epoch {epoch+1}, lr={current_lr:.6f}")
            break

    # Evaluate
    fold_loss = log_loss(y_val, best_proba)
    fold_time = time.time() - fold_start

    fold_scores.append(fold_loss)
    fold_times.append(fold_time)

    print(f"  Fold {fold_idx}: {fold_loss:.4f} ({fold_time:.1f}s)")

# Aggregate results
cv_mean = np.mean(fold_scores)
cv_std = np.std(fold_scores, ddof=1)
ci_95 = st.t.interval(0.95, len(fold_scores)-1, loc=cv_mean, scale=st.sem(fold_scores))
total_time = np.sum(fold_times)

print("\n" + "=" * 80)
print("RESULTS")
print("=" * 80)
print(f"exp13 (MLP lr=0.0005 constant): 0.3519 ± 0.0127, CI [0.3362, 0.3676]")
print(f"exp16 (MLP cosine annealing): {cv_mean:.4f} ± {cv_std:.4f}, CI [{ci_95[0]:.4f}, {ci_95[1]:.4f}]")
print(f"Total time: {total_time:.1f}s")
print(f"Per-fold scores: {[f'{s:.4f}' for s in fold_scores]}")

pct_change = ((cv_mean - 0.3519) / 0.3519) * 100
print(f"\nChange vs exp13: {pct_change:+.2f}%")

if cv_mean < 0.3519:
    print("✓ IMPROVEMENT: Cosine annealing beats constant lr!")
else:
    print("✗ NO IMPROVEMENT: Constant lr performs better.")

# Save results
results = pd.DataFrame([{
    'experiment': 'exp16',
    'description': 'MLP with cosine annealing (lr: 0.001→0.0001)',
    'cv_mean': cv_mean,
    'cv_std': cv_std,
    'ci_low': ci_95[0],
    'ci_high': ci_95[1],
    'total_time_s': total_time,
    'fold_scores': fold_scores
}])
results.to_csv('exp16_results.csv', index=False)
print("\nResults saved to exp16_results.csv")
