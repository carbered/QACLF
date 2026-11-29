"""Replay the archived five-predictor normalization comparison on a CPU."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.integrate import IntegrationWarning
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import torch
import yaml

from compare_paired_survival_predictions import build_meta, c_index, predicted_event_times
from probe_cat_omics_complementarity import train_empirical_cdf
from probe_cat_omics_signal import fit_cox, signature_features


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "result/qaclf-cross-predictor-20261126"
TABLES = ROOT / "external/CAT-with-TPL-master/dataset_csv"
COHORTS = ("blca", "brca", "gbmlgg", "luad", "ucec")
METHODS = ("VLSA", "ABMIL", "TransMIL", "ILRA", "DSMIL")
FUSIONS = ("raw", "zscore", "minmax", "ecdf")
REFERENCES = ("pathology_raw", "pathology_ecdf")
VARIANTS = (*REFERENCES, *FUSIONS)
COMPARISONS = (
    ("zscore", "raw"), ("minmax", "raw"), ("ecdf", "raw"),
    ("ecdf", "zscore"), ("ecdf", "minmax"), ("zscore", "minmax"),
) + tuple((a, b) for a in FUSIONS for b in REFERENCES)
SEED = 42
BOOTSTRAP = 5000
ALPHA = 0.20
TRAIN = "bag_clf_train_last_pred_train.csv"
TEST = "bag_clf_train_last_pred_test.csv"
RESULT_KEYS = {
    "summary.csv": ["dataset", "backbone"],
    "paired_intervals.csv": ["dataset", "candidate", "reference", "backbone"],
    "fold_metrics.csv": ["dataset", "fold", "backbone"],
    "fold_audit.csv": ["dataset", "fold"],
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_digest(values):
    return hashlib.sha256(np.asarray(values, dtype="<f8").tobytes()).hexdigest()


def verify_hashes(base, hashes):
    for relative, expected in hashes.items():
        path = base / relative
        if not path.is_file():
            raise FileNotFoundError(f"Missing replay input or archive file: {path}")
        require(sha256(path) == expected, f"SHA-256 mismatch: {path}")


def check_tables(path, frames):
    for name, keys in RESULT_KEYS.items():
        expected = pd.read_csv(path / name).set_index(keys, verify_integrity=True).sort_index()
        actual = frames[name].set_index(keys, verify_integrity=True).sort_index()
        if name == "fold_audit.csv":
            # The original run additionally checked parity against a separate local refit.
            expected = expected.drop(columns="omics_test_score_max_abs_diff_from_previous")
            # Bytewise hashes of floating-point scores can differ across CPU builds.
            expected = expected.select_dtypes(include="number")
            actual = actual.select_dtypes(include="number")
        pd.testing.assert_frame_equal(actual[expected.columns], expected,
                                      check_exact=False, rtol=0, atol=1e-12)


def verify_archive():
    manifest = json.loads((ARCHIVE / "manifest.json").read_text(encoding="utf-8"))
    verify_hashes(ARCHIVE, manifest["output_hashes"])
    fold = pd.read_csv(ARCHIVE / "fold_metrics.csv")
    audit = pd.read_csv(ARCHIVE / "fold_audit.csv")
    summary = pd.read_csv(ARCHIVE / "summary.csv").set_index(
        ["dataset", "backbone"], verify_integrity=True
    ).sort_index()
    intervals = pd.read_csv(ARCHIVE / "paired_intervals.csv").set_index(
        RESULT_KEYS["paired_intervals.csv"], verify_integrity=True
    )
    require(len(fold) == 125 and len(audit) == 25 and len(summary) == 30
            and len(intervals) == 420, "Unexpected archive table dimensions")
    fold.set_index(RESULT_KEYS["fold_metrics.csv"], verify_integrity=True)
    cohorts = fold.groupby(["dataset", "backbone"])[list(VARIANTS)].mean()
    macro = cohorts.groupby("backbone").mean().assign(dataset="MACRO")
    macro = macro.set_index("dataset", append=True).reorder_levels(cohorts.index.names)
    rebuilt = pd.concat([cohorts, macro]).sort_index()
    pd.testing.assert_frame_equal(summary, rebuilt, check_exact=False, rtol=0, atol=1e-12)
    require(intervals.bootstrap_replicates.eq(BOOTSTRAP).all(), "Incorrect bootstrap size")
    require((intervals.ci95_low <= intervals.ci95_high).all(), "Reversed interval")
    for (dataset, candidate, reference, method), row in intervals.iterrows():
        expected = summary.loc[(dataset, method), candidate] - summary.loc[(dataset, method), reference]
        np.testing.assert_allclose(row.delta, expected, rtol=0, atol=1e-12)
    gains = intervals.xs(("MACRO", "ecdf", "pathology_ecdf"),
                         level=["dataset", "candidate", "reference"])
    require(len(gains) == 5 and gains.ci95_low.gt(0).all(), "Unexpected main contrasts")
    print(f"Archive verified: 125 fold scores, 30 summaries, 420 contrasts. "
          f"Macro gains: {gains.delta.min():.4f} to {gains.delta.max():.4f}.")
    return manifest


def fold_scores(table, features, train_ids, test_ids):
    train = table.loc[train_ids]
    x = train[features].to_numpy(dtype=np.float64, copy=True)
    y = table.loc[test_ids, features].to_numpy(dtype=np.float64, copy=True)
    require(np.isfinite(x).all() and np.isfinite(y).all(), "Nonfinite omics inputs")
    scaler = StandardScaler()
    pca = PCA(n_components=64, svd_solver="randomized", random_state=SEED)
    x = pca.fit_transform(scaler.fit_transform(x))
    y = pca.transform(scaler.transform(y))
    weight, bias, _ = fit_cox(x, train.survival_months.to_numpy(float),
                              1 - train.censorship.to_numpy(float), 1200, 0.02, 0.10)
    return -(x @ weight + bias), -(y @ weight + bias)


def read_curves(path, ids, meta):
    frame = pd.read_csv(path, dtype={"patient_id": str}).set_index("patient_id")
    require(frame.index.is_unique and set(frame.index) == set(ids), f"Patient mismatch: {path}")
    frame = frame.loc[ids]
    expected = meta.pat_data.set_index("patient_id").loc[ids]
    np.testing.assert_array_equal(frame["e"], expected["e"])
    np.testing.assert_array_equal(frame["t"], expected["y_t"])
    curves = frame[[name for name in frame if name.startswith("surf_")]].to_numpy(float)
    require(curves.shape[1] == len(meta.time_coordinates) and np.isfinite(curves).all()
            and curves.min() >= -1e-6 and curves.max() <= 1 + 1e-6
            and np.diff(curves, axis=1).max() <= 1e-6, f"Invalid curves: {path}")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", IntegrationWarning)
        scores = predicted_event_times(curves, meta.time_coordinates)
    require(np.isfinite(scores).all(), f"Nonfinite pathology scores: {path}")
    return scores, sum(issubclass(w.category, IntegrationWarning) for w in caught)


def read_pathology(folder, split, labels, train_ids, test_ids):
    config = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
    config.update(data_split_path=str(split), path_table=str(labels))
    with redirect_stdout(StringIO()):
        meta = build_meta(config)
    train, train_warnings = read_curves(folder / TRAIN, train_ids, meta)
    test, test_warnings = read_curves(folder / TEST, test_ids, meta)
    return train, test, train_warnings + test_warnings


def normalize(train, test):
    sd, span = train.std(ddof=0), np.ptp(train)
    require(np.isfinite(sd) and np.isfinite(span) and min(sd, span) > 0, "Constant score")
    return {"raw": test, "zscore": (test - train.mean()) / sd,
            "minmax": (test - train.min()) / span, "ecdf": train_empirical_cdf(train, test)}


def paired_metrics(evaluation, predictions, seed):
    matrix = np.stack(list(predictions.values()))
    observed = [c_index(row, *evaluation) for row in matrix]
    time, event = evaluation[:2]
    t1, t2 = time[:, None], time[None, :]
    e1, e2 = event[:, None].astype(bool), event[None, :].astype(bool)
    same = (t1 == t2) & e1 & ~e2
    i, j = np.where((e1 & (t1 < t2)) | same)
    time_ties = same[i, j].astype(float)
    den = 1 + time_ties
    delta = matrix[:, j] - matrix[:, i]
    numerator = (delta > 1e-8) + 0.5 * (np.abs(delta) <= 1e-8) + 0.5 * time_ties
    weights = np.stack([den, *numerator], axis=1)
    np.testing.assert_allclose(weights.sum(axis=0)[1:] / den.sum(),
                               observed, rtol=0, atol=1e-12)
    draws = np.empty((BOOTSTRAP, len(matrix)))
    rng = np.random.default_rng(seed)
    size, offset, attempts = len(time), 0, 0
    while offset < BOOTSTRAP:
        batch = min(BOOTSTRAP - offset, 64)
        indices = rng.integers(0, size, size=(batch, size))
        counts = np.zeros((batch, size), dtype=float)
        np.add.at(counts, (np.arange(batch)[:, None], indices), 1.0)
        totals = (counts[:, i] * counts[:, j]) @ weights
        valid = totals[:, 0] > 0
        values = totals[valid, 1:] / totals[valid, :1]
        if not offset:
            for idx, value in zip(indices[valid][:2], values[:2]):
                test = (time[idx], event[idx], *evaluation[2:])
                np.testing.assert_allclose(value, [c_index(row[idx], *test) for row in matrix],
                                           rtol=0, atol=1e-12)
        draws[offset:offset + len(values)] = values
        offset += len(values)
        attempts += batch
        require(attempts <= BOOTSTRAP + 1000, "Too many invalid bootstrap resamples")
    return dict(zip(predictions, observed)), dict(zip(predictions, draws.T)), attempts - BOOTSTRAP


def evaluate_cohort(cohort, predictions_dir, tables_dir):
    torch.set_num_threads(1)
    dataset = cohort.upper()
    signatures = pd.read_csv(TABLES / "signatures.csv")
    table = (pd.read_csv(tables_dir / f"tcga_{cohort}_all_clean.csv.zip", low_memory=False)
             .drop_duplicates("case_id").set_index("case_id"))
    features, _ = signature_features(table.columns, signatures)
    folds_dir = ROOT / f"data_split/5foldcv/tcga_{cohort}"
    label_path = folds_dir / f"mahmoodlab_tcga_{cohort}_survival.csv"
    labels = pd.read_csv(label_path).drop_duplicates("patient_id").set_index("patient_id")
    records, audits, seen = [], [], set()
    for fold in range(5):
        split_path = folds_dir / f"splits_{fold}.csv"
        split = pd.read_csv(split_path, dtype=str)
        train_ids, test_ids = (split[key].dropna().tolist() for key in ("train", "val"))
        require(len(set(train_ids)) == len(train_ids) and len(set(test_ids)) == len(test_ids)
                and not (set(train_ids) & set(test_ids) or seen & set(test_ids)),
                f"Overlapping or duplicate patients: {cohort} fold {fold}")
        seen.update(test_ids)
        test_actual = labels.loc[test_ids, ["t", "e"]].to_numpy(float).T
        train_actual = labels.loc[train_ids, ["t", "e"]].to_numpy(float).T
        for ids, (time, event) in ((train_ids, train_actual), (test_ids, test_actual)):
            np.testing.assert_allclose(table.loc[ids, "survival_months"], time, rtol=0, atol=1e-4)
            np.testing.assert_array_equal(1 - table.loc[ids, "censorship"], event)
        train_o, test_o = fold_scores(table, features, train_ids, test_ids)
        norm_o = normalize(train_o, test_o)
        audit = dict(dataset=dataset, fold=fold, n_train=len(train_ids), n_test=len(test_ids),
                     events=int(test_actual[1].sum()), selected_omics_features=len(features),
                     omics_train_score_sha256=array_digest(train_o),
                     omics_test_score_sha256=array_digest(test_o))
        predictions = {}
        for method in METHODS:
            folder = predictions_dir / method.lower() / cohort / f"fold_{fold}"
            train_p, test_p, caught = read_pathology(folder, split_path, label_path,
                                                     train_ids, test_ids)
            norm_p = normalize(train_p, test_p)
            for name, val in zip(REFERENCES, (norm_p["raw"], norm_p["ecdf"])):
                predictions[method, name] = val
            for name in FUSIONS:
                predictions[method, name] = (1.0 - ALPHA) * norm_p[name] + ALPHA * norm_o[name]
            audit[f"{method}_integration_warnings"] = caught
        seed = SEED + 100 * COHORTS.index(cohort) + fold
        scores, draws, invalid = paired_metrics((*test_actual, *train_actual), predictions, seed)
        audits.append(dict(audit, bootstrap_seed=seed, invalid_bootstrap_draws=invalid))
        for method in METHODS:
            record = dict(dataset=dataset, fold=fold, backbone=method,
                          n=len(test_ids), events=audit["events"])
            record.update({name: scores[method, name] for name in VARIANTS})
            records.append((record, {name: draws[method, name] for name in VARIANTS}))
        print(f"{dataset} fold {fold}: evaluated five predictors", flush=True)
    return records, audits


def assemble(completed):
    records = [record for fold_results, _ in completed for record in fold_results]
    audits = [audit for _, fold_audits in completed for audit in fold_audits]
    summaries, intervals = [], []
    for method in METHODS:
        for dataset in (*(c.upper() for c in COHORTS), "MACRO"):
            selected = [(r, d) for r, d in records if r["backbone"] == method
                        and (dataset == "MACRO" or r["dataset"] == dataset)]
            avg = {name: float(np.mean([r[name] for r, _ in selected])) for name in VARIANTS}
            summaries.append(dict(dataset=dataset, **avg, backbone=method))
            for a, b in COMPARISONS:
                draws = np.mean([d[a] - d[b] for _, d in selected], axis=0)
                low, high = np.quantile(draws, [0.025, 0.975])
                delta = np.array([r[a] - r[b] for r, _ in selected])
                intervals.append(dict(dataset=dataset, candidate=a, reference=b,
                                      delta=avg[a] - avg[b], ci95_low=low, ci95_high=high,
                                      bootstrap_replicates=BOOTSTRAP,
                                      positive_folds=int((delta > 1e-12).sum()),
                                      negative_folds=int((delta < -1e-12).sum()),
                                      backbone=method))
    tables = (summaries, intervals, [record for record, _ in records], audits)
    return {name: pd.DataFrame(table) for name, table in zip(RESULT_KEYS, tables)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Check bundled outputs without private inputs.")
    parser.add_argument("--predictions-dir", type=Path, help="Root of the frozen train/test curve files.")
    parser.add_argument("--omics-dir", type=Path, default=TABLES)
    parser.add_argument("--output", type=Path, help="New output directory; do not overwrite an existing run.")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    manifest = verify_archive()
    if args.verify_only:
        return
    if args.predictions_dir is None or args.output is None or not 1 <= args.workers <= len(COHORTS):
        parser.error("Replay needs --predictions-dir, --output and 1 to 5 workers.")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    for base, key in ((args.predictions_dir, "predictions"), (args.omics_dir, "omics"),
                      (ROOT, "repository")):
        verify_hashes(base, manifest["input_hashes"][key])
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "1"
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        completed = [executor.submit(evaluate_cohort, cohort, args.predictions_dir.resolve(),
                                     args.omics_dir.resolve()) for cohort in COHORTS]
        frames = assemble([future.result() for future in completed])
    check_tables(ARCHIVE, frames)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, frame in frames.items():
        frame.to_csv(args.output / name, index=False)
    print(f"Replay matches the archived scores and intervals: {args.output}")


if __name__ == "__main__":
    main()
