# EDA Plan — Spooky Author Identification

## Objectives
1. Understand data distribution across authors
2. Analyze text characteristics (length, vocabulary, style)
3. Identify discriminative features between authors
4. Check for data quality issues

## Key Questions
- What is the class distribution? (balanced or imbalanced?)
- What are typical text lengths per author?
- Are there distinctive vocabulary patterns per author?
- Any missing values or anomalies?
- What are common words/n-grams per author?

## Steps
1. Load train.csv and test.csv
2. Basic statistics: shape, class counts, missing values
3. Text length analysis: character and word counts per author
4. Vocabulary analysis: unique words, common words per author
5. Sample inspection: read examples from each author
6. Test set analysis: shape and format validation

## Expected Outputs
- Class distribution plot/table
- Text length statistics per author
- Top words per author
- Representative text samples
- Summary findings for modeling decisions
