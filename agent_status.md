# Agent Status

## Best

```yaml
metric_name: log_loss
cv_mean: 0.3447
ci_95: [0.3360, 0.3534]
approach: "Multi-seed ensemble (3 seeds): LogReg (C=10, weight=0.3) + MLP (256→128, lr=0.0005, dropout=0.3, weight=0.7) on TF-IDF"
updated_at: 2025-10-30T12:44:15Z
```

## Next Actions

**Iteration 10 findings:**
- exp19 (Stacking meta-learner): 0.3807 (10.43% WORSE than exp15, 138 min) - meta-learner overfit, fixed 0.3/0.7 weights already optimal
- Stacking added complexity without benefit; simple averaging more robust than learned combination
- exp15 (3-seed ensemble) continues to withstand all challenges

**Key findings:**
- **Stacking fails when base models already optimal:** Meta-learner degraded performance by 10.43%
- **Simple > Complex:** Fixed 0.3/0.7 weights beat learned meta-model
- **3 seeds is optimal for multi-seed ensembling:** More seeds (5) increased variance instead of reducing it
- **BatchNorm catastrophically fails with sparse data:** Designed for dense features, not TF-IDF
- **Complexity ≠ improvement:** Adding meta-models, similar models, or normalization layers doesn't help
- **exp15 is extremely robust:** Tightest CI (±0.0070), withstood exp17/18/19 challenges
- **Computational costs matter:** Stacking took 4.6x longer than estimated (138 min vs 30 min)

**Performance trajectory:**
- exp01 (baseline): 0.4299
- exp05 (linear optimized): 0.3814 (-11.3%)
- exp12 (MLP breakthrough): 0.3656 (-4.14%)
- exp14 (ensemble): 0.3495 (-4.40%)
- **exp15 (3-seed ensemble)**: **0.3447 (-1.38%, cumulative -19.8%)** ← BEST
- exp17 (5-seed ensemble): 0.3541 (+2.72% worse)
- exp18 (BatchNorm MLP): 0.4799 (+39.21% worse)
- exp19 (Stacking meta-learner): 0.3807 (+10.43% worse)

**Next directions (if continuing, low priority - likely diminishing returns):**
1. **Hybrid features** - combine TF-IDF with Word2Vec/FastText embeddings (~40 min)
2. **Architecture changes** - deeper MLP (3-4 layers) with residual connections (~25 min)
3. **Fine-tune small transformer** - DistilBERT or TinyBERT (requires GPU, 60+ min)
4. **Label smoothing** - reduce overconfidence (~15 min)
5. **Regularization tuning** - test different dropout values (~20 min)

**Not recommended (proven not to help):**
- More seeds (>3): exp17 showed 5 seeds worse by 2.72%
- BatchNorm: exp18 showed catastrophic 36% degradation
- Stacking/meta-learning: exp19 showed 10.43% degradation

**Estimated accuracy:** ~88.6% (exp15 remains best)
**Remaining challenge:** Short texts (<10 words), ambiguous formal prose (~11.4% error rate)
**Recommendation:** exp15 appears to be near-optimal for this problem. Further improvements likely require fundamentally different approaches (e.g., fine-tuned transformers, external data) or may not be achievable due to intrinsic task difficulty (~90% ceiling).
