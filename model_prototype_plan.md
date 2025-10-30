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

## Execution Plan (Iteration 10)
**Previous best:** exp15 (Multi-seed ensemble, 3 seeds): 0.3447 ± 0.0070, CI [0.3360, 0.3534]

**Key learnings from iterations 1-9:**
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
- Multi-seed ensembling highly effective for variance reduction (3 seeds optimal)
- **Iteration 9 findings:**
  - 5 seeds worse than 3 seeds (exp17: 0.3541, +2.72%) - more seeds add noise, not diversity
  - BatchNorm catastrophically fails with sparse TF-IDF (exp18: 0.4799, +36%) - incompatible with sparse data
  - 3 seeds is optimal sweet spot for multi-seed ensembling
- Current accuracy: ~88.6% (estimated from exp15)
- Diminishing returns observed: 4.40% → 1.38% → negative returns
- Approaching task ceiling (~90% accuracy)

**Priority hypotheses (fundamentally different approaches):**

### H27: Stacking Ensemble with Meta-Learner ⭐⭐⭐⭐⭐
**Rationale**: Instead of fixed weights (0.3/0.7), train a meta-learner (LogReg) on out-of-fold predictions from base models. May learn better per-sample weighting and capture complementary patterns.
**Approach**:
- Stage 1: Generate out-of-fold predictions from LogReg (C=10) and MLP (lr=0.0005) on train set
- Stage 2: Train LogReg meta-learner on concatenated OOF predictions (6 features: 3 proba per model)
- Use 3 seeds for each base model for variance reduction
- 5-fold StratifiedKFold CV
**Expected impact**: 0.5-1.5% improvement if meta-learner finds better combination (target: 0.340-0.345)
**Time cost**: ~30 minutes

### H28: Learned Ensemble Weights (Per-Sample) ⭐⭐⭐⭐
**Rationale**: Fixed 0.3/0.7 weights may be suboptimal. Train a small meta-model to predict optimal weights per sample based on prediction confidence/uncertainty.
**Approach**:
- Extract confidence features: prediction entropy, max probability, prediction agreement between models
- Train small MLP (8 → 4 → 2) to predict optimal weights per sample
- Use cross-validation to avoid overfitting
- 3 seeds for base models
**Expected impact**: 0.3-1.0% improvement if per-sample weights help (target: 0.341-0.345)
**Time cost**: ~20 minutes

### H29: Diversity-Driven Seed Selection ⭐⭐⭐
**Rationale**: Not all seeds contribute equally. Analyze which seeds provide most diversity and select optimal subset.
**Approach**:
- Train 5-7 different seeds: {42, 123, 456, 789, 1011, 2048, 3141}
- Compute prediction diversity metrics (pairwise disagreement, ensemble diversity)
- Select top 3 seeds that maximize diversity
- Test if selected seeds outperform default {42, 123, 456}
**Expected impact**: 0.2-0.8% improvement if seed selection matters (target: 0.342-0.345)
**Time cost**: ~15 minutes

**Decision criteria:** Ship only if cv_mean < 0.3447 AND (CIs don't overlap with [0.3360, 0.3534] OR consistent per-fold wins)

## CV Strategy
- 5-fold StratifiedKFold (shuffle=True, random_state=42)
- Report mean ± std and 95% CI for log loss
- Track per-fold scores and fit times

## Validation Criteria
- Submit only if: cv_mean < previous_best AND CIs don't overlap
- Validate submission format matches sample_submission.csv
- Check for NaNs, infs, proper probability normalization
