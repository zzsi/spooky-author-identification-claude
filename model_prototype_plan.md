# Model Prototype Plan — Spooky Author Identification

## Task Summary
- **Problem**: Multi-class text classification (3 authors: EAP, HPL, MWS)
- **Primary metric**: Multi-class log loss (lower is better)
- **Data**: 17,621 train samples, 1,958 test samples
- **Class balance**: Slightly imbalanced (EAP 40%, MWS 31%, HPL 29%)

## Initial Hypotheses (Prioritized)

### Hypothesis 1: TF-IDF + Logistic Regression (BASELINE)
**Rationale**: Simple, fast, interpretable baseline. Word n-grams capture distinctive vocabulary patterns observed in EDA. Character n-grams may capture author style (punctuation, word endings).

**Approach**:
- TF-IDF vectorizer with word unigrams + bigrams (1-2)
- Add character n-grams (3-5) to capture stylistic patterns
- Large max_features (50k-100k) to capture rare author-specific words
- Logistic Regression with class_weight='balanced'
- 5-fold StratifiedKFold CV

**Expected impact**: Should achieve ~0.4-0.5 log loss
**Time cost**: ~5-10 minutes

### Hypothesis 2: TF-IDF + LightGBM
**Rationale**: Gradient boosting often outperforms linear models on text. Can capture non-linear feature interactions. Fast to train.

**Approach**:
- Same TF-IDF features as H1
- LightGBM with modest depth (3-5)
- Early stopping to prevent overfitting
- 5-fold StratifiedKFold CV

**Expected impact**: 5-10% improvement over H1 (target: 0.35-0.45 log loss)
**Time cost**: ~10-15 minutes

### Hypothesis 3: Sentence-Transformers Embeddings + Logistic Regression
**Rationale**: Pre-trained language models capture semantic meaning and style. May capture subtle writing patterns beyond word frequencies. Package already available in requirements.txt.

**Approach**:
- Use 'all-MiniLM-L6-v2' (small, fast, CPU-friendly)
- Extract 384-dim embeddings per text
- Logistic Regression or simple MLP
- 5-fold StratifiedKFold CV

**Expected impact**: Potentially 10-15% improvement if semantic patterns are distinctive (target: 0.30-0.40 log loss)
**Time cost**: ~15-20 minutes (slower due to embedding extraction)

### Hypothesis 4 (Optional): Ensemble of Best Models
**Rationale**: Combining diverse models (TF-IDF + embeddings) often improves performance if base models are sufficiently different.

**Approach**:
- Simple averaging or weighted averaging of top 2 models
- Or stack with Logistic Regression

**Expected impact**: 2-5% improvement over best single model
**Time cost**: ~5 minutes (just inference + blending)

## Execution Plan (Iteration 3)
**Previous best:** exp04 (TF-IDF + LogReg, C=5.0): 0.3940 ± 0.0073, CI [0.3876, 0.4004]

**Key learnings from iterations 1-2:**
- TF-IDF + LogReg >> LightGBM (linear models excel on high-dim sparse features)
- Reducing regularization (C: 2.0 → 5.0) gave 8.3% improvement
- Sentence embeddings performed poorly (0.6785) - semantics don't help authorship attribution
- Shorter texts are harder to classify (7.2 word difference)
- Main confusions: EAP ↔ MWS (high overlap in formal style)

**Priority hypotheses (ranked by expected ROI):**

### H5: Fine-grained regularization tuning ⭐⭐⭐
**Rationale**: C=5.0 beat C=2.0 significantly. Optimal C likely in [3, 10] range.
**Approach**: Test C ∈ {3, 4, 6, 8, 10} with same features as exp04
**Expected impact**: 1-3% improvement (target: 0.380-0.390)
**Time cost**: ~15 minutes

### H6: Stylometric features ⭐⭐
**Rationale**: Authors have distinctive punctuation/structure patterns. May help with short texts and EAP/MWS confusion.
**Approach**: Add features like:
- Punctuation ratios (!?;:,.)
- Avg/std sentence length
- Vocabulary richness (unique words / total words)
- Capital letter usage
- Exclamation/question frequency
**Expected impact**: 2-5% improvement if orthogonal to TF-IDF
**Time cost**: ~20 minutes

### H7: Error-driven feature engineering ⭐
**Rationale**: exp04 errors concentrated on short texts. Length-aware features may help.
**Approach**: Add interaction terms: TF-IDF × text_length_bin
**Expected impact**: 1-2% improvement on hard cases
**Time cost**: ~15 minutes

**Decision criteria:** Ship only if cv_mean < 0.3940 AND CIs don't overlap (non-overlapping with [0.3876, 0.4004])

## CV Strategy
- 5-fold StratifiedKFold (shuffle=True, random_state=42)
- Report mean ± std and 95% CI for log loss
- Track per-fold scores and fit times

## Validation Criteria
- Submit only if: cv_mean < previous_best AND CIs don't overlap
- Validate submission format matches sample_submission.csv
- Check for NaNs, infs, proper probability normalization
