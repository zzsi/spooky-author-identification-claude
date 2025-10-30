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

## Execution Plan (Iteration 6)
**Previous best:** exp05 (TF-IDF + LogReg, C=10.0): 0.3814 ± 0.0079, CI [0.3745, 0.3883]

**Key learnings from iterations 1-5:**
- TF-IDF + LogReg >> LightGBM (linear models excel on high-dim sparse features)
- Sentence embeddings performed poorly (0.6785) - semantics don't help authorship attribution
- C=10.0 is optimal for single model (tested 2-25, peaked at 10)
- Stylometric features degraded by 42.7%, n-gram tuning failed, ensemble of similar models (C values) failed (exp09: +1.68%)
- LinearSVC+calibration failed (exp10: +8.7% worse)
- exp05 configuration appears near-optimal for single TF-IDF model
- **Performance ceiling:** 5 iterations failed to beat exp05
- Current accuracy: 85.3% (14.7% error rate)
- Shorter texts are harder (24.7% error rate for 0-10 words vs 1.3% for 100+ words)

**Priority hypotheses (high-risk, diminishing returns expected):**

### H16: Truly diverse ensemble (word/char/combined features + LogReg/LightGBM) ⭐⭐⭐
**Rationale**: Previous ensemble failed because models were too similar. Need diversity in features AND algorithms. Word-only captures vocabulary, char-only captures style, combined captures both. Mix linear+boosting for complementary patterns.
**Approach**:
- Train 4 models: (1) word-only TF-IDF + LogReg, (2) char-only TF-IDF + LogReg, (3) full TF-IDF + LogReg, (4) full TF-IDF + LightGBM
- Simple average of probability predictions
**Expected impact**: 2-5% improvement if models capture complementary patterns (target: 0.360-0.375)
**Time cost**: ~30 minutes

### H17: Simple MLP on TF-IDF features ⭐⭐
**Rationale**: Neural nets can capture non-linear interactions between n-grams. May help with short text errors. Simple architecture to avoid overfitting.
**Approach**:
- 2-layer MLP: TF-IDF (101k) → Dense(256, ReLU, dropout=0.3) → Dense(128, ReLU, dropout=0.3) → Dense(3, softmax)
- Early stopping on validation loss
- CPU-friendly with PyTorch (already in requirements.txt)
**Expected impact**: 3-8% improvement if non-linearities help (target: 0.350-0.370)
**Time cost**: ~25 minutes

### H18 (Optional): Length-stratified models ⭐
**Rationale**: Short texts have 24.7% error rate vs 1.3% for long texts. Separate models may capture length-specific patterns better.
**Approach**:
- Train 3 models: short (<20 words), medium (20-50), long (>50)
- Route test samples to appropriate model based on length
**Expected impact**: 2-4% improvement if length-specific patterns exist (target: 0.365-0.375)
**Time cost**: ~35 minutes

**Decision criteria:** Ship only if cv_mean < 0.3814 AND CIs don't overlap (non-overlapping with [0.3745, 0.3883])

## CV Strategy
- 5-fold StratifiedKFold (shuffle=True, random_state=42)
- Report mean ± std and 95% CI for log loss
- Track per-fold scores and fit times

## Validation Criteria
- Submit only if: cv_mean < previous_best AND CIs don't overlap
- Validate submission format matches sample_submission.csv
- Check for NaNs, infs, proper probability normalization
