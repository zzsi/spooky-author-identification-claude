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

## Execution Plan (Iteration 9)
**Previous best:** exp15 (Multi-seed ensemble, 3 seeds): 0.3447 ± 0.0070, CI [0.3360, 0.3534]

**Key learnings from iterations 1-8:**
- TF-IDF + LogReg >> LightGBM (linear models excel on high-dim sparse features)
- Sentence embeddings performed poorly (0.6785) - semantics don't help authorship attribution
- C=10.0 is optimal for LogReg (tested 2-25, peaked at 10)
- Stylometric features degraded by 42.7%, n-gram tuning failed, ensemble of similar models failed
- LinearSVC+calibration failed (exp10: +8.7% worse)
- **BREAKTHROUGH in iter 6:** Simple MLP (256→128) beat LogReg baseline by 4.13%
- **BREAKTHROUGH in iter 7:** Ensemble (LogReg 30% + MLP 70%) achieved 0.3495, 8.34% better than linear baseline
- **BREAKTHROUGH in iter 8:** Multi-seed ensemble (3 seeds) achieved 0.3447, 1.38% better than iter 7
- Learning rate 0.0005 optimal for MLP (tested in exp13)
- Constant lr > cosine annealing for early stopping scenarios (exp16: worse by 3.09%)
- Multi-seed ensembling highly effective for variance reduction
- Current accuracy: ~88.6% (estimated from exp15)
- Diminishing returns observed: 4.40% → 1.38%

**Priority hypotheses (further variance reduction and stability):**

### H25: 5-seed ensemble ⭐⭐⭐⭐
**Rationale**: Extending from 3 to 5 seeds may provide further variance reduction. Diminishing returns expected but could push us closer to optimal performance.
**Approach**:
- Train MLP (256→128, dropout=0.3, lr=0.0005) with seeds {42, 123, 456, 789, 1011}
- Train LogReg (C=10.0) with seeds {42, 123, 456, 789, 1011}
- Average predictions across all 10 models (5 LogReg + 5 MLP)
- 5-fold StratifiedKFold CV
- Use optimal weights from exp15 (LogReg=0.3, MLP=0.7)
**Expected impact**: 0.5-1.0% improvement from additional variance reduction (target: 0.341-0.345)
**Time cost**: ~50 minutes

### H26: Batch Normalization MLP ⭐⭐⭐
**Rationale**: BatchNorm can stabilize training and reduce internal covariate shift, potentially allowing better convergence and generalization.
**Approach**:
- 2-layer with BN: TF-IDF → Dense(256) → BN → ReLU → Dropout(0.3) → Dense(128) → BN → ReLU → Dropout(0.3) → Dense(3, softmax)
- Adam lr=0.0005, early stopping (patience=5)
- Single seed=42 for quick testing
**Expected impact**: 0.5-1.5% improvement if BN helps convergence (target: 0.340-0.345)
**Time cost**: ~25 minutes

**Decision criteria:** Ship only if cv_mean < 0.3447 AND (CIs don't overlap with [0.3360, 0.3534] OR consistent per-fold wins)

## CV Strategy
- 5-fold StratifiedKFold (shuffle=True, random_state=42)
- Report mean ± std and 95% CI for log loss
- Track per-fold scores and fit times

## Validation Criteria
- Submit only if: cv_mean < previous_best AND CIs don't overlap
- Validate submission format matches sample_submission.csv
- Check for NaNs, infs, proper probability normalization
