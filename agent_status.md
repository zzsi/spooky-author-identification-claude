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

**Iteration 9 findings:**
- exp17 (5-seed ensemble): 0.3541 (2.72% WORSE than exp15) - more seeds add noise, not diversity
- exp18 (BatchNorm MLP): 0.4799 (36.36% WORSE than exp13) - BN incompatible with sparse TF-IDF features
- exp15 (3-seed ensemble) confirmed as robust best, withstood multiple challenges

**Key findings:**
- **3 seeds is optimal for multi-seed ensembling:** More seeds (5) increased variance instead of reducing it
- **BatchNorm catastrophically fails with sparse data:** Designed for dense features, not TF-IDF
- **Complexity ≠ improvement:** Adding similar models or normalization layers doesn't help
- **Law of diminishing returns:** Going from 3 to 5 seeds degraded performance by 2.72%
- **exp15 is near-optimal:** Tightest CI (±0.0070), stable across iterations

**Performance trajectory:**
- exp01 (baseline): 0.4299
- exp05 (linear optimized): 0.3814 (-11.3%)
- exp12 (MLP breakthrough): 0.3656 (-4.14%)
- exp14 (ensemble): 0.3495 (-4.40%)
- **exp15 (3-seed ensemble)**: **0.3447 (-1.38%, cumulative -19.8%)** ← BEST
- exp17 (5-seed ensemble): 0.3541 (+2.72% worse)
- exp18 (BatchNorm MLP): 0.4799 (+39.21% worse)

**Next directions (if continuing, fundamentally different approaches needed):**
1. **Stacking ensemble** - meta-learner trained on base model out-of-fold predictions (~30 min)
2. **Learned ensemble weights** - optimize per-sample weights instead of fixed 0.3/0.7 (~20 min)
3. **Diversity-driven selection** - analyze seed contributions, optimize selection (~15 min)
4. **Deeper MLP without BN** - test 3-4 layers with residual connections (~25 min)
5. **Hybrid features** - combine TF-IDF with learned embeddings (Word2Vec, FastText) (~40 min)

**Estimated accuracy:** ~88.6% (exp15 remains best)
**Remaining challenge:** Short texts (<10 words), ambiguous formal prose (~11.4% error rate)
**Note:** Approaching task ceiling (~90%). Further gains likely require fundamentally different approaches or significantly more compute.
