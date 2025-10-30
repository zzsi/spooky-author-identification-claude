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

## Execution Plan (Iteration 4)
**Previous best:** exp05 (TF-IDF + LogReg, C=10.0): 0.3814 ± 0.0079, CI [0.3745, 0.3883]

**Key learnings from iterations 1-3:**
- TF-IDF + LogReg >> LightGBM (linear models excel on high-dim sparse features)
- Sentence embeddings performed poorly (0.6785) - semantics don't help authorship attribution
- Monotonic improvement with weaker regularization: C=2.0 → 5.0 → 10.0
- Shorter texts are harder to classify (24.7% error rate for 0-10 words vs 1.3% for 100+ words)
- Main confusions: MWS→EAP (11%), HPL→EAP (10.2%)
- Current accuracy: 85.3% (14.7% error rate)

**Priority hypotheses (ranked by expected ROI):**

### H8: Continue regularization tuning ⭐⭐⭐
**Rationale**: C showed monotonic improvement (2.0→5.0→10.0). May not have reached optimal yet.
**Approach**: Test C ∈ {12, 15, 20, 25} with same features as exp05
**Expected impact**: 1-2% improvement if trend continues (target: 0.365-0.375)
**Time cost**: ~20 minutes

### H9: Stylometric features ⭐⭐⭐
**Rationale**: Authors have distinctive punctuation/structure patterns. May help with short texts and EAP confusions.
**Approach**: Add TF-IDF + stylometric features:
- Punctuation ratios (!?;:,.)
- Sentence length stats (mean, std, median)
- Vocabulary richness (unique words / total words)
- Capital letter usage
- Word length stats
- Exclamation/question frequency
**Expected impact**: 3-5% improvement if orthogonal to TF-IDF
**Time cost**: ~25 minutes

### H10: Better n-gram ranges ⭐⭐
**Rationale**: With optimal C, longer n-grams may capture more author-specific patterns.
**Approach**: Test char n-grams (3-6) or (4-6), word trigrams (1-3) with C=10
**Expected impact**: 1-3% improvement
**Time cost**: ~15 minutes

### H11: Feature engineering for short texts ⭐
**Rationale**: exp05 errors concentrated on short texts (24.7% error rate for 0-10 words).
**Approach**: Add text length bins as categorical features, interaction with author patterns
**Expected impact**: 1-2% improvement on hard cases
**Time cost**: ~15 minutes

**Decision criteria:** Ship only if cv_mean < 0.3814 AND CIs don't overlap (non-overlapping with [0.3745, 0.3883])

## CV Strategy
- 5-fold StratifiedKFold (shuffle=True, random_state=42)
- Report mean ± std and 95% CI for log loss
- Track per-fold scores and fit times

## Validation Criteria
- Submit only if: cv_mean < previous_best AND CIs don't overlap
- Validate submission format matches sample_submission.csv
- Check for NaNs, infs, proper probability normalization
