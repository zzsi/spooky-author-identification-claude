"""
Generate submission file for exp14: Ensemble LogReg=0.3 + MLP=0.7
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

# Load data
train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')

# Encode labels
le = LabelEncoder()
y_train = le.fit_transform(train['author'])

print("=" * 80)
print("Generating submission for exp14: Ensemble (LogReg=0.3, MLP=0.7)")
print("=" * 80)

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

print(f"Feature dimension: {X_train_sparse.shape[1]}")

# Train LogisticRegression
print("\nTraining LogisticRegression...")
logreg = LogisticRegression(C=10.0, class_weight='balanced', solver='saga', max_iter=500, random_state=42)
logreg.fit(X_train_sparse, y_train)
lr_proba_test = logreg.predict_proba(X_test_sparse)

# Convert to dense for MLP
X_train_dense = X_train_sparse.toarray()
X_test_dense = X_test_sparse.toarray()

# Train MLP (lr=0.0005)
print("\nTraining MLP (lr=0.0005)...")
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
patience = 5
patience_counter = 0
best_train_loss = float('inf')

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

    if epoch_loss < best_train_loss:
        best_train_loss = epoch_loss
        patience_counter = 0
    else:
        patience_counter += 1

    if (epoch + 1) % 5 == 0:
        print(f"Epoch {epoch+1}/{n_epochs}: Train Loss={epoch_loss:.4f}")

    if patience_counter >= patience:
        print(f"Early stopping at epoch {epoch+1}")
        break

# Get MLP predictions on test set
model.eval()
with torch.no_grad():
    test_logits = model(X_test_tensor)
    mlp_proba_test = torch.softmax(test_logits, dim=1).numpy()

# Ensemble predictions (LogReg=0.3, MLP=0.7)
ensemble_proba = 0.3 * lr_proba_test + 0.7 * mlp_proba_test

# Create submission
submission = pd.DataFrame({
    'id': test['id'],
    'EAP': ensemble_proba[:, 0],
    'HPL': ensemble_proba[:, 1],
    'MWS': ensemble_proba[:, 2]
})

# Validate submission format
print("\n" + "=" * 80)
print("Validating submission...")
print("=" * 80)

sample = pd.read_csv('data/sample_submission.csv')

# Check shape
assert submission.shape == sample.shape, f"Shape mismatch: {submission.shape} vs {sample.shape}"
print(f"✓ Shape matches: {submission.shape}")

# Check columns
assert list(submission.columns) == list(sample.columns), "Column mismatch"
print(f"✓ Columns match: {list(submission.columns)}")

# Check IDs
assert submission['id'].equals(sample['id']), "ID ordering mismatch"
print("✓ IDs match sample submission order")

# Check for NaNs/Infs
assert not submission.isnull().any().any(), "Found NaNs in submission"
assert not np.isinf(submission[['EAP', 'HPL', 'MWS']]).any().any(), "Found Infs in submission"
print("✓ No NaNs or Infs")

# Check probability normalization
prob_sums = submission[['EAP', 'HPL', 'MWS']].sum(axis=1)
assert np.allclose(prob_sums, 1.0, atol=1e-6), f"Probabilities don't sum to 1.0: {prob_sums.describe()}"
print("✓ Probabilities sum to 1.0")

# Save submission
submission.to_csv('submission.csv', index=False)
print("\n✓ submission.csv saved")

# Save versioned copy
submission.to_csv('submissions/submission_007.csv', index=False)
print("✓ submissions/submission_007.csv saved")

# Compute file hash
import hashlib
with open('submission.csv', 'rb') as f:
    file_hash = hashlib.md5(f.read()).hexdigest()[:16]
print(f"✓ File hash: {file_hash}")

print("\n" + "=" * 80)
print("Submission generated successfully!")
print("=" * 80)
