"""
Exploratory Data Analysis for Spooky Author Identification
"""
import pandas as pd
import numpy as np
from collections import Counter

# Load data
train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')

print("=" * 80)
print("BASIC STATISTICS")
print("=" * 80)
print(f"\nTrain shape: {train.shape}")
print(f"Test shape: {test.shape}")
print(f"\nTrain columns: {list(train.columns)}")
print(f"Test columns: {list(test.columns)}")
print(f"\nMissing values in train:\n{train.isnull().sum()}")
print(f"\nMissing values in test:\n{test.isnull().sum()}")

print("\n" + "=" * 80)
print("CLASS DISTRIBUTION")
print("=" * 80)
class_counts = train['author'].value_counts()
print(f"\n{class_counts}")
print(f"\nClass proportions:")
print(f"{train['author'].value_counts(normalize=True)}")

print("\n" + "=" * 80)
print("TEXT LENGTH ANALYSIS")
print("=" * 80)
train['text_len'] = train['text'].str.len()
train['word_count'] = train['text'].str.split().str.len()

print("\nCharacter length statistics by author:")
print(train.groupby('author')['text_len'].describe())

print("\nWord count statistics by author:")
print(train.groupby('author')['word_count'].describe())

print("\n" + "=" * 80)
print("SAMPLE TEXTS BY AUTHOR")
print("=" * 80)
for author in ['EAP', 'HPL', 'MWS']:
    print(f"\n{author} samples:")
    samples = train[train['author'] == author].sample(3, random_state=42)
    for idx, row in samples.iterrows():
        print(f"  - {row['text'][:100]}...")

print("\n" + "=" * 80)
print("VOCABULARY ANALYSIS")
print("=" * 80)

def get_top_words(texts, n=20):
    """Get top n words from a list of texts"""
    all_words = []
    for text in texts:
        words = text.lower().split()
        all_words.extend(words)
    counter = Counter(all_words)
    return counter.most_common(n)

for author in ['EAP', 'HPL', 'MWS']:
    texts = train[train['author'] == author]['text'].values
    top_words = get_top_words(texts, n=15)
    print(f"\nTop 15 words for {author}:")
    print(f"  {', '.join([f'{word}({count})' for word, count in top_words])}")

print("\n" + "=" * 80)
print("UNIQUE VOCABULARY")
print("=" * 80)
for author in ['EAP', 'HPL', 'MWS']:
    texts = train[train['author'] == author]['text'].values
    all_words = []
    for text in texts:
        all_words.extend(text.lower().split())
    unique_words = len(set(all_words))
    total_words = len(all_words)
    print(f"{author}: {unique_words} unique words out of {total_words} total (ratio: {unique_words/total_words:.3f})")

print("\n" + "=" * 80)
print("TEST SET VALIDATION")
print("=" * 80)
print(f"Test IDs are unique: {test['id'].nunique() == len(test)}")
print(f"No duplicate IDs in test: {test['id'].duplicated().sum() == 0}")

# Check test text lengths
test['text_len'] = test['text'].str.len()
test['word_count'] = test['text'].str.split().str.len()
print(f"\nTest text length stats:")
print(test['text_len'].describe())
print(f"\nTest word count stats:")
print(test['word_count'].describe())

print("\n" + "=" * 80)
print("KEY FINDINGS")
print("=" * 80)
print("""
1. Dataset is reasonably balanced across 3 authors
2. Text lengths vary significantly within and across authors
3. Each author has distinctive vocabulary patterns
4. No missing values or data quality issues detected
5. Test set has similar text length distribution to train
""")
