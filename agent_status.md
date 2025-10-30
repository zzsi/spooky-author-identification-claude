# Agent Status

## Best

```yaml
metric_name: log_loss
cv_mean: 0.3656
ci_95: [0.3559, 0.3754]
approach: "Simple 2-layer MLP (256→128→3) on TF-IDF (word 1-2 + char 3-5), dropout=0.3, early stopping"
updated_at: 2025-10-30T06:36:18Z
```

## Next Actions

**Iteration 6 breakthrough:**
- exp12 (Simple MLP): **0.3656** (4.13% better than exp05!) - First improvement after 5 failed iterations!
- Consistent wins across all 5 folds (1-9% improvements per fold)
- Neural network captures non-linear feature interactions that linear LogReg cannot
- Early stopping (epoch 6/20) prevents overfitting, dropout=0.3 provides regularization

**Failed experiments:**
- exp11 (Diverse ensemble): 0.4210 (10.38% worse) - mixing strong/weak models degraded performance

**Key insight:**
- Non-linear models (neural nets) can beat linear baselines on this task
- Simple architecture (2-layer MLP) is sufficient - no need for complex architectures
- Model architecture changes effective where feature engineering (stylometric, n-grams) failed

**Next directions (promising):**
- MLP hyperparameter tuning (architecture, dropout, learning rate)
- Ensemble of exp05 (linear) + exp12 (neural) for complementary patterns
- Learning rate scheduling, batch normalization, label smoothing
- 3-layer or wider MLP architectures
