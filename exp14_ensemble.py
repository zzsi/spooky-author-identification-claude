"""
Experiment 14: Ensemble exp05 (LogReg) + best MLP (lr=0.0005)
Combine linear and neural models for complementary patterns.
"""

import pandas as pd
import numpy as np
import time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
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
print("Experiment 14: Ensemble exp05 (LogReg) + MLP (lr=0.0005)")
print("=" * 80)

# Define MLP model (same as exp12 baseline)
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

# Store results for different ensemble weights
ensemble_configs = [
    {'logreg_weight': 0.5, 'mlp_weight': 0.5},
    {'logreg_weight': 0.3, 'mlp_weight': 0.7},
    {'logreg_weight': 0.7, 'mlp_weight': 0.3},
]

all_results = []

for config in ensemble_configs:
    w_lr = config['logreg_weight']
    w_mlp = config['mlp_weight']
    print(f"\n{'='*80}")
    print(f"Testing ensemble weights: LogReg={w_lr:.1f}, MLP={w_mlp:.1f}")
    print(f"{'='*80}")

    fold_scores = []
    fold_times = []

    for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(train['text'], y), 1):
        fold_start = time.time()

        X_train_text = train['text'].iloc[train_idx]
        X_val_text = train['text'].iloc[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        print(f"\nFold {fold_idx}/5:")

        # Create TF-IDF features (same as exp05/exp12)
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

        # Train LogisticRegression (exp05 config)
        print("  Training LogReg...")
        logreg = LogisticRegression(C=10.0, class_weight='balanced', solver='saga', max_iter=500, random_state=42)
        logreg.fit(X_train_sparse, y_train)
        lr_proba = logreg.predict_proba(X_val_sparse)

        # Convert to dense for MLP
        X_train_dense = X_train_sparse.toarray()
        X_val_dense = X_val_sparse.toarray()

        # Train MLP (lr=0.0005)
        print("  Training MLP...")
        X_train_tensor = torch.FloatTensor(X_train_dense)
        y_train_tensor = torch.LongTensor(y_train)
        X_val_tensor = torch.FloatTensor(X_val_dense)
        y_val_tensor = torch.LongTensor(y_val)

        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)

        model = SimpleMLP(X_train_dense.shape[1], dropout=0.3)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-5)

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
                    mlp_proba = torch.softmax(val_logits, dim=1).numpy()
                model.train()
            else:
                patience_counter += 1

            if patience_counter >= patience:
                break

        # Ensemble predictions
        ensemble_proba = w_lr * lr_proba + w_mlp * mlp_proba

        # Evaluate ensemble
        fold_loss = log_loss(y_val, ensemble_proba)
        fold_time = time.time() - fold_start

        fold_scores.append(fold_loss)
        fold_times.append(fold_time)

        print(f"  Fold {fold_idx}: {fold_loss:.4f} ({fold_time:.1f}s)")

    # Aggregate results
    cv_mean = np.mean(fold_scores)
    cv_std = np.std(fold_scores, ddof=1)
    ci_95 = st.t.interval(0.95, len(fold_scores)-1, loc=cv_mean, scale=st.sem(fold_scores))
    total_time = np.sum(fold_times)

    print(f"\nLogReg={w_lr:.1f}, MLP={w_mlp:.1f}: {cv_mean:.4f} ± {cv_std:.4f}, CI [{ci_95[0]:.4f}, {ci_95[1]:.4f}]")

    all_results.append({
        'logreg_weight': w_lr,
        'mlp_weight': w_mlp,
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
print("exp05 (LogReg only): 0.3814 ± 0.0079, CI [0.3745, 0.3883]")
print("exp13_lr_0.0005 (MLP only): 0.3519 ± 0.0127, CI [0.3362, 0.3676]")
print()

for result in sorted(all_results, key=lambda x: x['cv_mean']):
    pct_vs_mlp = ((result['cv_mean'] - 0.3519) / 0.3519) * 100
    print(f"Ensemble LogReg={result['logreg_weight']:.1f}/MLP={result['mlp_weight']:.1f}: "
          f"{result['cv_mean']:.4f} ± {result['cv_std']:.4f}, "
          f"CI [{result['ci_low']:.4f}, {result['ci_high']:.4f}], "
          f"vs MLP: {pct_vs_mlp:+.2f}%")

# Save results
results_df = pd.DataFrame(all_results)
results_df.to_csv('exp14_results.csv', index=False)
print("\nResults saved to exp14_results.csv")
