"""
Generate submission for exp15: Multi-seed ensemble (seeds: 42, 123, 456)
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from scipy.sparse import hstack

print("=" * 80)
print("Generating submission for exp15: Multi-seed ensemble")
print("=" * 80)

# Load data
train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')

# Encode labels
le = LabelEncoder()
y_train = le.fit_transform(train['author'])

# Define MLP model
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

# Create TF-IDF features
print("\nExtracting TF-IDF features...")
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

X_train_word = vec_word.fit_transform(train['text'])
X_train_char = vec_char.fit_transform(train['text'])
X_test_word = vec_word.transform(test['text'])
X_test_char = vec_char.transform(test['text'])

X_train_sparse = hstack([X_train_word, X_train_char])
X_test_sparse = hstack([X_test_word, X_test_char])

# Convert to dense for MLP
X_train_dense = X_train_sparse.toarray()
X_test_dense = X_test_sparse.toarray()

seeds = [42, 123, 456]
all_lr_probas = []
all_mlp_probas = []

for seed in seeds:
    print(f"\nSeed {seed}:")

    # Train LogisticRegression
    print(f"  Training LogReg (seed={seed})...")
    logreg = LogisticRegression(
        C=10.0,
        class_weight='balanced',
        solver='saga',
        max_iter=500,
        random_state=seed
    )
    logreg.fit(X_train_sparse, y_train)
    lr_proba = logreg.predict_proba(X_test_sparse)
    all_lr_probas.append(lr_proba)

    # Train MLP
    print(f"  Training MLP (seed={seed})...")
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_train_tensor = torch.FloatTensor(X_train_dense)
    y_train_tensor = torch.LongTensor(y_train)
    X_test_tensor = torch.FloatTensor(X_test_dense)

    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)

    model = SimpleMLP(X_train_dense.shape[1], dropout=0.3)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-5)

    model.train()
    n_epochs = 20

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

    # Generate predictions
    model.eval()
    with torch.no_grad():
        test_logits = model(X_test_tensor)
        mlp_proba = torch.softmax(test_logits, dim=1).numpy()

    all_mlp_probas.append(mlp_proba)

# Average predictions across all seeds
print("\nAveraging predictions across seeds...")
avg_lr_proba = np.mean(all_lr_probas, axis=0)
avg_mlp_proba = np.mean(all_mlp_probas, axis=0)

# Combine with optimal weights (LogReg=0.3, MLP=0.7)
final_proba = 0.3 * avg_lr_proba + 0.7 * avg_mlp_proba

# Create submission
submission = pd.DataFrame({
    'id': test['id'],
    'EAP': final_proba[:, 0],
    'HPL': final_proba[:, 1],
    'MWS': final_proba[:, 2]
})

# Validate submission
print("\nValidating submission...")
sample = pd.read_csv('data/sample_submission.csv')

assert submission.shape == sample.shape, f"Shape mismatch: {submission.shape} vs {sample.shape}"
assert list(submission.columns) == list(sample.columns), "Column mismatch"
assert list(submission['id']) == list(sample['id']), "ID mismatch"
assert not submission.isnull().any().any(), "Contains NaNs"
assert not np.isinf(submission[['EAP', 'HPL', 'MWS']].values).any(), "Contains Infs"

# Check probability sums (should be ~1.0)
prob_sums = submission[['EAP', 'HPL', 'MWS']].sum(axis=1)
assert np.allclose(prob_sums, 1.0, atol=1e-5), f"Probabilities don't sum to 1.0: {prob_sums.describe()}"

print("✓ All validations passed!")

# Save submission
submission.to_csv('submission.csv', index=False)
print("\nSubmission saved to submission.csv")

# Save iteration-specific copy
submission.to_csv('submissions/submission_008.csv', index=False)
print("Submission saved to submissions/submission_008.csv")

# Calculate file hash
import hashlib
with open('submission.csv', 'rb') as f:
    file_hash = hashlib.sha256(f.read()).hexdigest()[:16]
print(f"File hash: {file_hash}")

print("\n" + "=" * 80)
print("DONE!")
print("=" * 80)
print(f"exp15 CV score: 0.3447 ± 0.0070, CI [0.3360, 0.3534]")
print(f"Improvement over exp14: -1.38% (0.3495 → 0.3447)")
print(f"Cumulative improvement: -19.8% from exp01 baseline (0.4299 → 0.3447)")
