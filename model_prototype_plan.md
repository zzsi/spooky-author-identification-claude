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

## Execution Plan (Iteration 7)
**Previous best:** exp12 (Simple 2-layer MLP): 0.3656 ± 0.0078, CI [0.3559, 0.3754]

**Key learnings from iterations 1-6:**
- TF-IDF + LogReg >> LightGBM (linear models excel on high-dim sparse features)
- Sentence embeddings performed poorly (0.6785) - semantics don't help authorship attribution
- C=10.0 is optimal for LogReg (tested 2-25, peaked at 10)
- Stylometric features degraded by 42.7%, n-gram tuning failed, ensemble of similar models failed
- LinearSVC+calibration failed (exp10: +8.7% worse)
- **BREAKTHROUGH in iter 6:** Simple MLP (256→128) beat LogReg baseline by 4.13%
- Neural networks capture non-linear feature interactions that linear models miss
- Early stopping (epoch ~6/20) prevents overfitting on 17k samples
- Current accuracy: ~86.8% (estimated from exp12)

**Priority hypotheses (building on MLP breakthrough):**

### H19: MLP hyperparameter tuning ⭐⭐⭐⭐
**Rationale**: exp12 showed MLP works well. Now optimize architecture, dropout, learning rate for further gains.
**Approach**:
- Test architectures: 3-layer (256→256→128), wider (512→256), narrower (128→64)
- Test dropout: {0.2, 0.4, 0.5}
- Test learning rate: {0.0005, 0.002}
- Keep early stopping (patience=5)
**Expected impact**: 2-5% improvement over exp12 (target: 0.348-0.358)
**Time cost**: ~20 minutes

### H20: Ensemble exp05 (LogReg) + exp12 (MLP) ⭐⭐⭐
**Rationale**: Linear and neural models capture complementary patterns. LogReg excels at lexical features, MLP at non-linear interactions. True diversity should help.
**Approach**:
- Load saved exp05 and exp12 predictions
- Simple average or weighted average (test weights {0.3/0.7, 0.5/0.5})
- Minimal compute cost
**Expected impact**: 1-3% improvement if models are complementary (target: 0.355-0.362)
**Time cost**: ~10 minutes

### H21 (Optional): Wider MLP with batch normalization ⭐⭐
**Rationale**: Batch norm can stabilize training and allow deeper/wider architectures. May capture more complex patterns.
**Approach**:
- 3-layer with BatchNorm: TF-IDF → Dense(512, BN, ReLU, dropout=0.3) → Dense(256, BN, ReLU, dropout=0.3) → Dense(128, BN, ReLU, dropout=0.3) → Dense(3, softmax)
- Early stopping on validation loss
**Expected impact**: 2-4% improvement if deeper model helps (target: 0.350-0.360)
**Time cost**: ~25 minutes

**Decision criteria:** Ship only if cv_mean < 0.3656 AND (CIs don't overlap with [0.3559, 0.3754] OR consistent per-fold wins)

## CV Strategy
- 5-fold StratifiedKFold (shuffle=True, random_state=42)
- Report mean ± std and 95% CI for log loss
- Track per-fold scores and fit times

## Validation Criteria
- Submit only if: cv_mean < previous_best AND CIs don't overlap
- Validate submission format matches sample_submission.csv
- Check for NaNs, infs, proper probability normalization
