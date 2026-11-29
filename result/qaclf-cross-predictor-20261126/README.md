# Cross-predictor normalization analysis

This archive accompanies the five-predictor comparison in the current manuscript. It is separate from the earlier eight-model benchmark: the VLSA ECDF result here is 0.7053 after refitting the omics branch, versus 0.7050 in the archived benchmark.

VLSA, ABMIL, TransMIL, ILRA, and DSMIL are held fixed on the same five TCGA cohorts and precomputed CONCH features. Within each outer fold, one training-only RNA-seq/CNV PCA64-Cox fit supplies scores to all predictors. The four variants use unaligned, z-score, min-max, or ECDF scores, with fixed 0.80/0.20 pathology/omics weights. Reference transformations use only training-fold scores. Min-max does not clip held-out scores. Both pathology-only references are included.

Relative to ECDF-mapped pathology alone, macro C-index increases with ECDF fusion ranged from 0.0097 to 0.0185 across the five pathology predictors. All five descriptive paired intervals were above zero. All five intervals for ECDF minus z-score included zero; four of five intervals for ECDF minus min-max were above zero. These comparisons do not establish equivalence, and the cohorts and predictors are not independent replications. They measure survival ranking, not probability calibration or external validity.

## Files

| File | Contents |
|---|---|
| [summary.csv](summary.csv) | 30 cohort or macro rows: both pathology-only references and four fusion estimates. |
| [paired_intervals.csv](paired_intervals.csv) | 420 descriptive paired 95% bootstrap intervals, with explicit candidates and references. |
| [fold_metrics.csv](fold_metrics.csv) | 125 fold-by-predictor rows, with test counts, event counts, and six C-indices. |
| [fold_audit.csv](fold_audit.csv) | 25 fold-level audit rows, including feature counts, random seeds, and digests of omics scores. No individual scores or identifiers. |
| [manifest.json](manifest.json) | Input SHA-256 checksums in the replay layout, output hashes, and recorded versions. |

Each interval uses 5,000 paired patient resamples within each held-out fold. Fold metrics and paired draws are averaged within cohorts and across cohorts with equal weight. All variants and predictors share resample indices within a fold. Intervals are conditional on the evaluated predictions and are not adjusted for multiple comparisons.

## Audit the public outputs

From the repository root, after installing the top-level `requirements.txt`:

```bash
python tools/reproduce_cross_predictor.py --verify-only
```

This checks the public CSV hashes, rebuilds cohort and macro means from the fold metrics, and verifies that interval point differences match their stated references. It does not recompute the bootstrap endpoints.

## Replay from inputs

Full replay does not retrain any pathology model or require a GPU. You need the five original compressed CAT-with-TPL tables described in [DATA.md](../../DATA.md) and the frozen train/test curve exports used in the analysis. Get the original exports from the study authors, subject to applicable data access and sharing terms. The repository already contains the fixed splits, outcome tables, gene signatures, and the held-out MIL test exports; it **does not** contain all of the training-fold curve exports. Do not substitute predictions from a different run. The manifest checks exact input bytes before fitting.

Organize the original curve files and configs under `<predictions-dir>/<predictor>/<cohort>/fold_<n>/`. Use lower-case predictor and cohort names, folds numbered 0 to 4, and these three filenames per fold:

```text
config.yaml
bag_clf_train_last_pred_train.csv
bag_clf_train_last_pred_test.csv
```

For example, the BLCA VLSA fold 0 config is `vlsa/blca/fold_0/config.yaml`. Paths to the outcome table and patient split inside each saved config are resolved to the public repository copies by the replay script. Keep additional inputs and the replay output outside the checkout.

```bash
python tools/reproduce_cross_predictor.py \
  --predictions-dir /path/to/frozen-predictions \
  --omics-dir /path/to/omics-tables \
  --output /path/to/new-replay-output \
  --workers 4
```

The replay checks cohort/fold membership and labels, verifies the accelerated paired statistic against the SurvivalEVAL reference, and compares all numeric results and bootstrapped endpoints against this archive. The original run used Python 3.10.20, NumPy 1.26.4, pandas 2.3.3, SciPy 1.15.3, scikit-learn 1.7.2, and PyTorch 2.12.0.dev20260408+cu128 with CPU execution. Floating-point score hashes can vary by environment; verification uses the numeric metrics, not bytewise equality of recomputed scores.
