"""
Generate submission for exp12 (Simple 2-layer MLP on TF-IDF)
Train on full training data and predict on test set.
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from scipy.sparse import hstack
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import hashlib

# Load data
train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')
sample = pd.read_csv('data/sample_submission.csv')

# Encode labels
le = LabelEncoder()
y_train = le.fit_transform(train['author'])

print("=" * 80)
print("Generating exp12 Submission")
print("=" * 80)

# Extract TF-IDF features
print("Extracting TF-IDF features...")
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

X_train = hstack([X_train_word, X_train_char]).toarray()
X_test = hstack([X_test_word, X_test_char]).toarray()

print(f"Feature dimension: {X_train.shape[1]}")

# Convert to PyTorch tensors
X_train_tensor = torch.FloatTensor(X_train)
y_train_tensor = torch.LongTensor(y_train)
X_test_tensor = torch.FloatTensor(X_test)

# Define MLP model
class SimpleMLP(nn.Module):
    def __init__(self, input_dim):
        super(SimpleMLP, self).__init__()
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
        return x

# Create data loader
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)

# Initialize and train model
print("Training MLP on full training set...")
model = SimpleMLP(X_train.shape[1])
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)

n_epochs = 10  # Use fewer epochs when training on full data without validation
model.train()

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
    if (epoch + 1) % 2 == 0:
        print(f"Epoch {epoch+1}/{n_epochs}: Train Loss={epoch_loss:.4f}")

# Generate predictions
print("Generating predictions...")
model.eval()
with torch.no_grad():
    test_logits = model(X_test_tensor)
    test_proba = torch.softmax(test_logits, dim=1).numpy()

# Create submission
submission = pd.DataFrame({
    'id': test['id'],
    'EAP': test_proba[:, le.transform(['EAP'])[0]],
    'HPL': test_proba[:, le.transform(['HPL'])[0]],
    'MWS': test_proba[:, le.transform(['MWS'])[0]]
})

# Validation
print("\n" + "=" * 80)
print("Validation")
print("=" * 80)
assert submission.shape == sample.shape, f"Shape mismatch: {submission.shape} vs {sample.shape}"
assert list(submission.columns) == list(sample.columns), "Column mismatch"
assert submission['id'].equals(sample['id']), "ID mismatch"
assert not submission.isnull().any().any(), "Contains NaNs"
assert not np.isinf(submission[['EAP', 'HPL', 'MWS']].values).any(), "Contains infs"
prob_sums = submission[['EAP', 'HPL', 'MWS']].sum(axis=1)
assert np.allclose(prob_sums, 1.0, atol=1e-5), "Probabilities don't sum to 1"
print("✓ Shape matches sample")
print("✓ Columns match sample")
print("✓ IDs match in correct order")
print("✓ No NaNs")
print("✓ No Infs")
print("✓ Probabilities sum to 1.0")

# Save submissions
submission.to_csv('submission.csv', index=False)
submission.to_csv('submissions/submission_006.csv', index=False)
print(f"\n✓ Saved to submission.csv and submissions/submission_006.csv")

# Compute file hash
with open('submission.csv', 'rb') as f:
    file_hash = hashlib.md5(f.read()).hexdigest()[:16]
print(f"✓ File hash: {file_hash}")
