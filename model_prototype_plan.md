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

## Execution Plan (Iteration 5)
**Previous best:** exp05 (TF-IDF + LogReg, C=10.0): 0.3814 ± 0.0079, CI [0.3745, 0.3883]

**Key learnings from iterations 1-4:**
- TF-IDF + LogReg >> LightGBM (linear models excel on high-dim sparse features)
- Sentence embeddings performed poorly (0.6785) - semantics don't help authorship attribution
- C=10.0 is optimal for single model (C=12/15/20/25 all worse)
- Stylometric features degraded performance by 42.7% (negative result)
- N-gram tuning (word trigrams, longer char n-grams) didn't improve
- exp05 configuration appears near-optimal for single TF-IDF model
- Current accuracy: 85.3% (14.7% error rate)
- Shorter texts are harder to classify (24.7% error rate for 0-10 words vs 1.3% for 100+ words)

**Priority hypotheses (ranked by expected ROI):**

### H12: Ensemble of multiple C values ⭐⭐⭐
**Rationale**: Models with different C values may have complementary prediction patterns. Ensemble can improve calibration.
**Approach**: Average predictions from C={8.0, 10.0, 12.0} models (all near-optimal range)
**Expected impact**: 1-3% improvement through better calibration (target: 0.370-0.378)
**Time cost**: ~20 minutes

### H13: LinearSVC alternative ⭐⭐
**Rationale**: LinearSVC uses different loss function (hinge loss vs log loss). May have different error patterns.
**Approach**: Test LinearSVC with probability=True, C=10.0, class_weight='balanced'
**Expected impact**: 2-5% improvement if complementary to LogReg (target: 0.360-0.375)
**Time cost**: ~15 minutes

### H14: SGDClassifier with log loss ⭐
**Rationale**: Online learning may handle high-dim features differently. Fast to train.
**Approach**: SGDClassifier with loss='log_loss', alpha=0.0001 (≈C=10), class_weight='balanced'
**Expected impact**: 1-2% improvement if different optimization helps
**Time cost**: ~15 minutes

### H15: Ensemble of diverse models ⭐
**Rationale**: If H13/H14 produce strong alternative models, blend with exp05
**Approach**: Average LogReg + LinearSVC + SGD predictions
**Expected impact**: 2-4% improvement if models are complementary
**Time cost**: ~10 minutes (just blending)

**Decision criteria:** Ship only if cv_mean < 0.3814 AND CIs don't overlap (non-overlapping with [0.3745, 0.3883])

## CV Strategy
- 5-fold StratifiedKFold (shuffle=True, random_state=42)
- Report mean ± std and 95% CI for log loss
- Track per-fold scores and fit times

## Validation Criteria
- Submit only if: cv_mean < previous_best AND CIs don't overlap
- Validate submission format matches sample_submission.csv
- Check for NaNs, infs, proper probability normalization
