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

**Iteration 8 success:**
- exp15 (Multi-seed ensemble): **0.3447** (1.38% better than exp14, 9.62% better than exp05!)
- exp16 (Cosine annealing): 0.3628 (3.09% worse than exp13) - constant lr=0.0005 is optimal
- Multi-seed ensemble with 3 seeds {42, 123, 456} reduces variance and improves robustness
- Even tighter CI (±0.0070) indicates highly stable predictions
- Cumulative improvement: 19.8% from exp01 baseline, 9.62% from linear baseline

**Key findings:**
- **Multi-seed ensembling is highly effective:** Simple approach yields 1.38% improvement through variance reduction
- **Variance reduction works:** Averaging models with different random seeds reduces overfitting
- **Constant lr > cosine annealing:** For early stopping scenarios, constant 0.0005 outperforms cosine decay
- **CIs getting tighter:** From ±0.0074 (exp14) to ±0.0070 (exp15) indicates more stable predictions
- **Diminishing returns:** Improvements getting smaller (4.40% → 1.38%), approaching task ceiling

**Performance trajectory:**
- exp01 (baseline): 0.4299
- exp05 (linear optimized): 0.3814 (-11.3%)
- exp12 (MLP breakthrough): 0.3656 (-4.14%)
- exp14 (ensemble): 0.3495 (-4.40%)
- **exp15 (multi-seed)**: **0.3447 (-1.38%, cumulative -19.8%)**

**Next directions (if continuing):**
1. **More seeds (5-7)** - further variance reduction with diminishing returns (~40 min)
2. **Batch normalization MLP** - add BN layers for stability, may unlock deeper architectures (~25 min)
3. **Stacking ensemble** - meta-learner trained on base model predictions (~30 min)
4. **Label smoothing** - reduce overconfidence, improve calibration (~15 min)
5. **Weighted ensemble tuning** - re-optimize LogReg/MLP weights with multi-seed (~10 min)

**Estimated accuracy:** ~88.6% (up from ~88.2% in exp14, ~86.8% in exp12, ~85.3% in exp05)
**Remaining challenge:** Short texts (<10 words) and ambiguous formal prose (~11.8% error rate)
**Note:** Diminishing returns observed. May need more complex approaches or larger compute for further gains.
