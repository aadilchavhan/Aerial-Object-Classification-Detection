# Project State: Aerial Object Classification (Bird vs Drone)

## Model Selection Rule

**The final model is chosen on the VALIDATION set ONLY.**

Selection criteria (in order of priority):
1. **Highest drone recall** on the validation set
2. **Tie-break: highest accuracy** on the validation set
3. **Tie-break: smaller file size** (deployment footprint)
4. **Tie-break: faster inference** (lower ms/image on CPU)

The TEST set is used ONLY for reporting unbiased final numbers after the model has been selected. Test set metrics must never influence the selection decision.

## Current Status

- STEP 7a: Evaluation of custom_cnn and mobilenetv2 completed
- STEP 7a-fix: Clean subset bug fixed, metrics updated, compatibility verified
- STEP 7b: Model comparison and final model selection (in progress)

## Validation Set Results (from STEP 7a)

| Model | Val Accuracy | Val Drone Recall | Val Loss |
|-------|-------------|------------------|----------|
| custom_cnn | 0.8416 | 0.8311 | 0.3975 |
| mobilenetv2 | 0.9887 | 0.9867 | 0.0312 |

**Current leader on validation: mobilenetv2** (highest drone recall: 0.9867 vs 0.8311)

## Next Steps

1. Evaluate EfficientNetB0 on VALID/TEST (add to metrics.json, comparison.csv)
2. Run McNemar's test on TEST set for all model pairs
3. Apply selection rule using VALID numbers only
4. Save clean deployment copy of chosen model
5. Final reporting and commit