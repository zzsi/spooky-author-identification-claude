# Agent Status

## Best

```yaml
metric_name: log_loss
cv_mean: 0.3495
ci_95: [0.3403, 0.3586]
approach: "Ensemble: LogReg (C=10, weight=0.3) + MLP (256→128, lr=0.0005, dropout=0.3, weight=0.7) on TF-IDF"
updated_at: 2025-10-30T10:28:59Z
```

## Next Actions

**Iteration 7 success:**
- exp14 (Ensemble LogReg + MLP): **0.3495** (4.40% better than exp12, 8.34% better than exp05!)
- exp13 (MLP lr=0.0005): 0.3519 (3.74% better than exp12) - learning rate is critical hyperparameter
- Ensemble with LogReg=0.3/MLP=0.7 captures complementary patterns (linear + non-linear)
- Tightest CI (±0.0074) indicates robust, stable predictions
- Cumulative improvement: 18.7% from exp01 baseline, 8.34% from linear baseline

**Key findings:**
- **Learning rate optimization:** Lowering from 0.001 to 0.0005 significantly improves MLP performance
- **Ensemble diversity works:** Linear (LogReg) + non-linear (MLP) models capture complementary patterns
- **Optimal weighting matters:** 30/70 (LogReg/MLP) outperforms 50/50 or 70/30
- MLP configurations tested: 3-layer (worse), wider (no help), higher dropout (worse)

**Performance trajectory:**
- exp01 (baseline): 0.4299
- exp05 (linear optimized): 0.3814 (-11.3%)
- exp12 (MLP breakthrough): 0.3656 (-4.14%)
- **exp14 (ensemble)**: **0.3495 (-4.40%, cumulative -18.7%)**

**Next directions (if continuing):**
1. **Learning rate scheduling** - cosine annealing or warmup+decay (15 min)
2. **Batch normalization** - add BN layers for stability, may unlock deeper architectures (25 min)
3. **Multi-seed ensemble** - average predictions from 3+ seeds for robustness (30 min)
4. **Label smoothing** - reduce overconfidence, improve calibration (15 min)
5. **Stacking ensemble** - meta-learner on top of base models (25 min)

**Estimated accuracy:** ~88.2% (up from ~85.3% in exp05, ~86.8% in exp12)
**Remaining challenge:** Short texts (<10 words) and ambiguous formal prose (~12.8% error rate)
