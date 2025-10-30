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

## Execution Plan (Iteration 8)
**Previous best:** exp14 (Ensemble LogReg + MLP): 0.3495 ± 0.0074, CI [0.3403, 0.3586]

**Key learnings from iterations 1-7:**
- TF-IDF + LogReg >> LightGBM (linear models excel on high-dim sparse features)
- Sentence embeddings performed poorly (0.6785) - semantics don't help authorship attribution
- C=10.0 is optimal for LogReg (tested 2-25, peaked at 10)
- Stylometric features degraded by 42.7%, n-gram tuning failed, ensemble of similar models failed
- LinearSVC+calibration failed (exp10: +8.7% worse)
- **BREAKTHROUGH in iter 6:** Simple MLP (256→128) beat LogReg baseline by 4.13%
- **BREAKTHROUGH in iter 7:** Ensemble (LogReg 30% + MLP 70%) achieved 0.3495, 8.34% better than linear baseline
- Learning rate 0.0005 optimal for MLP (tested in exp13)
- Current accuracy: ~88.2% (estimated from exp14)

**Priority hypotheses (building on ensemble success):**

### H22: Multi-seed ensemble (3 seeds) ⭐⭐⭐⭐
**Rationale**: Training with different random seeds produces diverse models that may capture different patterns. Averaging predictions reduces variance and improves robustness.
**Approach**:
- Train MLP (256→128, dropout=0.3, lr=0.0005) with seeds {42, 123, 456}
- Train LogReg (C=10.0) with seeds {42, 123, 456}
- Average predictions across all 6 models
- 5-fold StratifiedKFold CV
**Expected impact**: 1-2% improvement from variance reduction (target: 0.343-0.349)
**Time cost**: ~35 minutes

### H23: MLP with cosine annealing LR schedule ⭐⭐⭐
**Rationale**: Cosine annealing gradually reduces learning rate, allowing better fine-grained optimization near convergence. May find better local minima.
**Approach**:
- Same architecture: 256→128, dropout=0.3
- Start with lr=0.001, cosine decay to 0.0001 over epochs
- CosineAnnealingLR scheduler
- Early stopping (patience=5) on validation loss
**Expected impact**: 1-2% improvement from better convergence (target: 0.345-0.350)
**Time cost**: ~20 minutes

### H24 (Optional): Batch Normalization MLP ⭐⭐
**Rationale**: BatchNorm can stabilize training and reduce internal covariate shift, potentially allowing deeper architectures.
**Approach**:
- 2-layer with BN: TF-IDF → Dense(256, BN, ReLU, dropout=0.3) → Dense(128, BN, ReLU, dropout=0.3) → Dense(3, softmax)
- Adam lr=0.0005, early stopping (patience=5)
**Expected impact**: 1-2% improvement if BN helps (target: 0.345-0.350)
**Time cost**: ~20 minutes

**Decision criteria:** Ship only if cv_mean < 0.3495 AND (CIs don't overlap with [0.3403, 0.3586] OR consistent per-fold wins)

## CV Strategy
- 5-fold StratifiedKFold (shuffle=True, random_state=42)
- Report mean ± std and 95% CI for log loss
- Track per-fold scores and fit times

## Validation Criteria
- Submit only if: cv_mean < previous_best AND CIs don't overlap
- Validate submission format matches sample_submission.csv
- Check for NaNs, infs, proper probability normalization
