"""
Experiment 13: MLP hyperparameter tuning
Test different architectures, dropout rates, and learning rates to improve exp12.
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
print("Experiment 13: MLP Hyperparameter Tuning")
print("=" * 80)

# Define MLP architectures to test
class MLP_3Layer(nn.Module):
    """3-layer: 256→256→128"""
    def __init__(self, input_dim, dropout=0.3):
        super(MLP_3Layer, self).__init__()
        self.fc1 = nn.Linear(input_dim, 256)
        self.dropout1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(256, 256)
        self.dropout2 = nn.Dropout(dropout)
        self.fc3 = nn.Linear(256, 128)
        self.dropout3 = nn.Dropout(dropout)
        self.fc4 = nn.Linear(128, 3)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.dropout1(x)
        x = torch.relu(self.fc2(x))
        x = self.dropout2(x)
        x = torch.relu(self.fc3(x))
        x = self.dropout3(x)
        x = self.fc4(x)
        return x

class MLP_Wide(nn.Module):
    """Wider 2-layer: 512→256"""
    def __init__(self, input_dim, dropout=0.3):
        super(MLP_Wide, self).__init__()
        self.fc1 = nn.Linear(input_dim, 512)
        self.dropout1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(512, 256)
        self.dropout2 = nn.Dropout(dropout)
        self.fc3 = nn.Linear(256, 3)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.dropout1(x)
        x = torch.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        return x

class MLP_Baseline(nn.Module):
    """Baseline from exp12: 256→128"""
    def __init__(self, input_dim, dropout=0.3):
        super(MLP_Baseline, self).__init__()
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

# Configurations to test
configs = [
    {'name': 'exp12_baseline', 'model_class': MLP_Baseline, 'dropout': 0.3, 'lr': 0.001},
    {'name': '3layer', 'model_class': MLP_3Layer, 'dropout': 0.3, 'lr': 0.001},
    {'name': 'wide_2layer', 'model_class': MLP_Wide, 'dropout': 0.3, 'lr': 0.001},
    {'name': 'dropout_0.4', 'model_class': MLP_Baseline, 'dropout': 0.4, 'lr': 0.001},
    {'name': 'lr_0.0005', 'model_class': MLP_Baseline, 'dropout': 0.3, 'lr': 0.0005},
]

all_results = []

for config in configs:
    print(f"\n{'='*80}")
    print(f"Testing: {config['name']}")
    print(f"{'='*80}")

    fold_scores = []
    fold_times = []

    for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(train['text'], y), 1):
        fold_start = time.time()

        X_train_text = train['text'].iloc[train_idx]
        X_val_text = train['text'].iloc[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # Create TF-IDF features (same as exp12)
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

        X_train = hstack([X_train_word, X_train_char]).toarray()
        X_val = hstack([X_val_word, X_val_char]).toarray()

        # Convert to PyTorch tensors
        X_train_tensor = torch.FloatTensor(X_train)
        y_train_tensor = torch.LongTensor(y_train)
        X_val_tensor = torch.FloatTensor(X_val)
        y_val_tensor = torch.LongTensor(y_val)

        # Create data loaders
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)

        # Initialize model with config
        model = config['model_class'](X_train.shape[1], dropout=config['dropout'])
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=config['lr'], weight_decay=1e-5)

        # Training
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

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best probabilities
                model.eval()
                with torch.no_grad():
                    val_logits = model(X_val_tensor)
                    val_proba = torch.softmax(val_logits, dim=1).numpy()
                model.train()
            else:
                patience_counter += 1

            if patience_counter >= patience:
                break

        # Evaluate with best probabilities
        fold_loss = log_loss(y_val, val_proba)
        fold_time = time.time() - fold_start

        fold_scores.append(fold_loss)
        fold_times.append(fold_time)

        print(f"Fold {fold_idx}: {fold_loss:.4f} ({fold_time:.1f}s)")

    # Aggregate results
    cv_mean = np.mean(fold_scores)
    cv_std = np.std(fold_scores, ddof=1)
    ci_95 = st.t.interval(0.95, len(fold_scores)-1, loc=cv_mean, scale=st.sem(fold_scores))
    total_time = np.sum(fold_times)

    print(f"\n{config['name']}: {cv_mean:.4f} ± {cv_std:.4f}, CI [{ci_95[0]:.4f}, {ci_95[1]:.4f}], Time: {total_time:.1f}s")

    all_results.append({
        'config': config['name'],
        'cv_mean': cv_mean,
        'cv_std': cv_std,
        'ci_low': ci_95[0],
        'ci_high': ci_95[1],
        'total_time_s': total_time,
        'fold_scores': fold_scores
    })

# Summary
print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)
print(f"exp12 baseline: 0.3656 ± 0.0078, CI [0.3559, 0.3754]\n")

for result in sorted(all_results, key=lambda x: x['cv_mean']):
    pct_change = ((result['cv_mean'] - 0.3656) / 0.3656) * 100
    print(f"{result['config']:20s}: {result['cv_mean']:.4f} ± {result['cv_std']:.4f}, "
          f"CI [{result['ci_low']:.4f}, {result['ci_high']:.4f}], "
          f"Change: {pct_change:+.2f}%")

# Save all results
results_df = pd.DataFrame(all_results)
results_df.to_csv('exp13_results.csv', index=False)
print("\nResults saved to exp13_results.csv")
