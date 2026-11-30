"""Grouped RBF-SVM experiments and rule-based fingering feedback."""

import csv
from time import perf_counter

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from benchmark import optimize
from metrics import write_table
from settings import SVM


SVM_BOUNDS = np.asarray(SVM.bounds)
FEATURE_CONFIGS = ("G", "K", "S", "G+K", "G+S", "K+S", "G+K+S")
STRATEGIES = ("DE", "PF", "HI", "MS", "NoJoint", "MADE")
METRIC_FIELDS = ("accuracy_pct", "macro_precision_pct", "macro_recall_pct", "macro_f1_pct")


def transform_fold(train, *evaluation_sets):
    """Fit scaling and PCA on the training partition only."""
    scaler = StandardScaler().fit(train)
    scaled_train = scaler.transform(train)
    pca = PCA(n_components=SVM.variance_retained, svd_solver="full").fit(scaled_train)
    matrices = (pca.transform(scaled_train),)
    return matrices + tuple(pca.transform(scaler.transform(x)) for x in evaluation_sets)


def fit_svm(train, labels, parameters):
    """Convert the search coordinates to positive RBF parameters."""
    penalty, gamma = np.exp2(parameters)
    return SVC(C=float(penalty), gamma=float(gamma), kernel="rbf",
               decision_function_shape="ovr", cache_size=128).fit(train, labels)


def prediction_margin(model, x, predicted):
    """Measure the score gap between the predicted class and its best rival."""
    scores = model.decision_function(x)
    if scores.ndim == 1:
        return np.abs(scores)
    selected = np.searchsorted(model.classes_, predicted)
    indices = np.arange(len(scores))
    selected_scores = scores[indices, selected].copy()
    scores[indices, selected] = -np.inf
    return selected_scores - np.max(scores, axis=1)


def classification_metrics(truth, predictions, classes):
    """Macro scores give each finger class equal weight."""
    pr, rc, f1, _ = precision_recall_fscore_support(
        truth, predictions, labels=classes, average="macro", zero_division=0
    )
    values = 100 * np.array([accuracy_score(truth, predictions), pr, rc, f1])
    return dict(zip(METRIC_FIELDS, map(float, values)))


def build_split(split, recordings, performers, labels, independent_performer):
    """Validate the holdout before constructing folds from training recordings."""
    if set(np.unique(split)) != {"train", "validation", "test"}:
        raise ValueError("Each protocol requires train, validation, and test events.")
    train, val, test = (np.flatnonzero(split == s) for s in ("train", "validation", "test"))
    for unit in (recordings, performers) if independent_performer else (recordings,):
        subsets = tuple(set(unit[idx]) for idx in (train, val, test))
        if any(subsets[i] & subsets[j] for i, j in ((0, 1), (0, 2), (1, 2))):
            raise ValueError("Recordings or held-out performers overlap between partitions.")
    if any(np.unique(unit_labels).size < 2 for unit_labels in (labels[train], labels[val])):
        raise ValueError("Train and validation each need at least two classes.")
    classes = np.unique(labels[train])
    if not set(labels[val]) <= set(classes) or not set(labels[test]) <= set(classes):
        raise ValueError("Holdout includes labels absent from the training partition.")
    splitter = GroupKFold(n_splits=SVM.folds)
    folds = []
    for local_train, local_val in splitter.split(train, labels[train], recordings[train]):
        a, b = train[local_train], train[local_val]
        if set(labels[a]) != set(classes):
            raise ValueError("A training fold has lost a class. Check group/label coverage.")
        folds.append((a, b))
    return train, val, test, classes, folds


def prepare_features(blocks, config, split):
    """Reuse fold-local transformed features across optimizer candidates."""
    x = np.concatenate([blocks[feature] for feature in config.split("+")], axis=1)
    train, val, test, _, folds = split
    fold_matrices = [(*transform_fold(x[a], x[b]), a, b) for a, b in folds]
    return fold_matrices, transform_fold(x[train], x[val], x[test])


def cv_objective(fold_matrices, labels):
    """Return the mean validation-fold error and cache repeated points."""
    cache = {}

    def error(parameters):
        key = tuple(map(float, parameters))
        if key not in cache:
            errors = []
            for x_train, x_val, a, b in fold_matrices:
                model = fit_svm(x_train, labels[a], parameters)
                errors.append(np.mean(model.predict(x_val) != labels[b]))
            cache[key] = float(np.mean(errors))
        return cache[key]

    return error


def read_reference(path):
    """Read independently recorded fingering decisions and optional ratings."""
    references = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            event_id = row["event_id"]
            acceptable = tuple(part.strip() for part in row["acceptable_fingers"].split("|")
                               if part.strip())
            rating = row.get("teacher_approved", "").strip().lower()
            rated_pair = (row.get("rated_prediction", "").strip(),
                          row.get("rated_recommendation", "").strip())
            if event_id in references or rating not in ("", "true", "false"):
                raise ValueError(f"Invalid reference row for {event_id}.")
            if not acceptable and (row.get("actual_finger", "").strip() or rating):
                raise ValueError(f"Teaching assessment for {event_id} has no acceptable fingering.")
            if rating and (not rated_pair[0] or rated_pair[1] not in acceptable):
                raise ValueError(f"Teacher rating for {event_id} is missing its recommendation pair.")
            actual = row.get("actual_finger", "").strip()
            fingers = set(acceptable) | {finger for finger in (actual, *rated_pair) if finger}
            if not fingers <= {"1", "2", "3", "4", "5"}:
                raise ValueError(f"Finger IDs for {event_id} must be in 1–5.")
            references[event_id] = (acceptable, actual, rating, rated_pair)
    return references


def teaching_feedback(predictions, references, source_kind, seed):
    """Score deviations from the acceptable fingering set and align teacher ratings."""
    rows = []
    for row in predictions:
        event_id = row["event_id"]
        if event_id not in references:
            continue
        acceptable, actual, rating, rated_pair = references[event_id]
        predicted = row["predicted_finger"]
        review = row["below_confidence_threshold"]
        status = "recognition_only"
        recommendation = ""
        error = ""
        if acceptable and review:
            status = "manual_review"
        elif acceptable:
            error = int(predicted not in acceptable)
            status = "fingering_error" if error else "acceptable"
            if error:
                recommendation = (f"At {row['onset_s']:.3f} s, note {row['midi_note']}: "
                                  f"predicted {predicted}; practice with {acceptable[0]}.")
        rows.append({"event_id": event_id, "recording_id": row["recording_id"], "seed": seed,
                     "source_kind": source_kind, "predicted_finger": predicted, "actual_finger": actual,
                     "acceptable_fingers": "|".join(acceptable), "status": status,
                     "model_error": error, "reference_error": int(actual not in acceptable) if actual else "",
                     "recommendation": recommendation,
                     "teacher_approved": rating if recommendation and (predicted, acceptable[0]) == rated_pair else ""})

    evaluated = [r for r in rows if r["model_error"] != "" and r["reference_error"] != ""]
    tp = sum(r["model_error"] == 1 and r["reference_error"] == 1 for r in evaluated)
    fp = sum(r["model_error"] == 1 and r["reference_error"] == 0 for r in evaluated)
    fn = sum(r["model_error"] == 0 and r["reference_error"] == 1 for r in evaluated)
    tn = sum(r["model_error"] == 0 and r["reference_error"] == 0 for r in evaluated)
    rated = [r for r in rows if r["teacher_approved"]]
    approved = sum(r["teacher_approved"] == "true" for r in rated)

    def percent(numerator, denominator):
        return 100 * numerator / denominator if denominator else None

    summary = {"source_kind": source_kind, "seed": seed, "reference_events": len(rows),
               "manual_review": sum(r["status"] == "manual_review" for r in rows),
               "assessed_events": len(evaluated), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
               "accuracy_pct": percent(tp + tn, len(evaluated)), "precision_pct": percent(tp, tp + fp),
               "recall_pct": percent(tp, tp + fn), "f1_pct": percent(2 * tp, 2 * tp + fp + fn),
               "recommendations_generated": sum(bool(r["recommendation"]) for r in rows),
               "recommendations_rated": len(rated), "teacher_approved": approved,
               "approval_rate_pct": percent(approved, len(rated))}
    return rows, summary


def run_recognition(blocks, metadata, out, *, protocols, source_kind, seeds, population, generations,
                    ablations, reference_path=None, log=None):
    """Fit and score fingering classifiers on the selected holdout protocols."""
    out.mkdir(parents=True, exist_ok=True)
    labels = np.array([m["finger"] for m in metadata], dtype=str)
    recordings = np.array([m["recording_id"] for m in metadata], dtype=str)
    performers = np.array([m["performer_id"] for m in metadata], dtype=str)
    references = read_reference(reference_path) if reference_path else {}
    run_rows, prediction_rows, feedback_rows, teaching_rows, fold_rows, confusion_rows = [], [], [], [], [], []
    budget = population * (1 + generations)
    checkpoints = sorted({max(1, budget * n // 4) for n in range(1, 5)})
    for protocol in protocols:
        key = "segment_split" if protocol == "segment" else "performer_split"
        split = build_split(np.array([m[key] for m in metadata]), recordings, performers,
                            labels, independent_performer=protocol == "performer")
        train, val, test, classes, folds = split
        if log:
            log.event("split_ready", protocol=protocol, train_events=len(train), validation_events=len(val),
                      test_events=len(test), folds=[{"train_events": len(a), "validation_events": len(b)}
                                                   for a, b in folds], classes=classes.tolist())
        for k, (a, b) in enumerate(folds, start=1):
            for role, indices in (("train", a), ("validation", b)):
                for group in sorted(set(recordings[indices])):
                    fold_rows.append({"protocol": protocol, "fold": k, "role": role, "recording_id": group})
        configs = [("G+K+S", "MADE")]
        if ablations:
            configs += [(f, "MADE") for f in FEATURE_CONFIGS if f != "G+K+S"]
            configs += [("G+K+S", v) for v in STRATEGIES if v != "MADE"]
        feature_cache = {}
        objective_cache = {}
        for config, variant in configs:
            if config not in feature_cache:
                feature_cache[config] = prepare_features(blocks, config, split)
                objective_cache[config] = cv_objective(feature_cache[config][0], labels)
            _, (x_train, x_val, x_test) = feature_cache[config]
            for seed in seeds:
                run_context = dict(protocol=protocol, features=config, optimizer=variant, seed=seed)
                if log:
                    log.event("training_started", **run_context, evaluation_budget=budget)
                started = perf_counter()
                visited = {}

                def objective(parameters):
                    key = tuple(map(float, parameters))
                    if key not in visited:
                        visited[key] = objective_cache[config](parameters)
                    return visited[key]

                result = optimize(objective, SVM_BOUNDS, seed=seed,
                                  population_size=population, generations=generations, variant=variant,
                                  repair="clip", milestones=checkpoints)
                if log:
                    for evaluations, error in result.checkpoints.items():
                        log.event("search_checkpoint", **run_context, evaluations=evaluations, cv_error=error)
                # Holdout validation resolves tied CV solutions using a fixed fit allowance.
                ties = [tuple(result.parameters)]
                ties.extend(point for point, loss in visited.items()
                            if loss == result.fitness and point != ties[0])
                best_validation_accuracy = -1.0
                for candidate in ties[:SVM.validation_tie_limit]:
                    candidate_model = fit_svm(x_train, labels[train], candidate)
                    val_accuracy = float(np.mean(candidate_model.predict(x_val) == labels[val]))
                    if val_accuracy > best_validation_accuracy:
                        model, selected = candidate_model, candidate
                        best_validation_accuracy = val_accuracy
                predicted = model.predict(x_test)
                val_margins = prediction_margin(model, x_val, model.predict(x_val))
                threshold = float(np.quantile(val_margins, SVM.review_margin_quantile))
                margins = prediction_margin(model, x_test, predicted)
                c, gamma = map(float, np.exp2(selected))
                run_row = {"source_kind": source_kind, **run_context, "train_events": len(train),
                                 "validation_events": len(val), "test_events": len(test),
                                 "evaluations": result.evaluations, "unique_parameters": len(visited),
                                 "cv_error": result.fitness, "C": c,
                                 "gamma": gamma, "principal_components": x_train.shape[1],
                                 "validation_accuracy_pct": 100 * best_validation_accuracy,
                                 "confidence_threshold": threshold,
                                 **classification_metrics(labels[test], predicted, classes)}
                run_rows.append(run_row)
                if log:
                    log.event("training_finished", **run_row, elapsed_seconds=perf_counter() - started)
                confusion = confusion_matrix(labels[test], predicted, labels=classes)
                confusion_rows.extend({**run_context, "actual_finger": str(a), "predicted_finger": str(b),
                                       "events": int(confusion[i, j])}
                                      for i, a in enumerate(classes) for j, b in enumerate(classes))
                if (config, variant) != ("G+K+S", "MADE"):
                    continue
                predictions = []
                for i, prediction, margin in zip(test, predicted, margins):
                    event = metadata[i]
                    predictions.append({"source_kind": source_kind, "protocol": protocol, "seed": seed,
                                        "event_id": event["event_id"], "recording_id": event["recording_id"],
                                        "performer_id": event["performer_id"], "hand": event["hand"],
                                        "onset_s": float(event["onset_s"]),
                                        "midi_note": int(event["midi_note"]), "actual_finger": labels[i],
                                        "predicted_finger": str(prediction), "decision_margin": float(margin),
                                        "below_confidence_threshold": bool(margin < threshold)})
                prediction_rows.extend(predictions)
                if references and protocol == "segment":
                    if seed == seeds[0]:
                        rows, summary = teaching_feedback(predictions, references, source_kind, seed)
                        feedback_rows.extend(rows)
                        teaching_rows.append(summary)
    summary_rows = []
    for protocol, config, variant in dict.fromkeys((r["protocol"], r["features"], r["optimizer"]) for r in run_rows):
        subgroup = [r for r in run_rows if (r["protocol"], r["features"], r["optimizer"]) == (protocol, config, variant)]
        report = {"source_kind": source_kind, "protocol": protocol, "features": config,
                  "optimizer": variant, "test_events": subgroup[0]["test_events"], "runs": len(subgroup)}
        for metric in METRIC_FIELDS:
            values = [r[metric] for r in subgroup]
            report[f"{metric}_mean"] = float(np.mean(values))
            report[f"{metric}_sample_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        summary_rows.append(report)
    write_table(out / "classification_runs.csv", run_rows)
    write_table(out / "classification_summary.csv", summary_rows)
    write_table(out / "confusion_counts.csv", confusion_rows)
    write_table(out / "note_predictions.csv", prediction_rows)
    write_table(out / "cv_groups.csv", fold_rows)
    if teaching_rows:
        write_table(out / "instructional_feedback_summary.csv", teaching_rows)
        if feedback_rows:
            write_table(out / "instructional_feedback_events.csv", feedback_rows)
    return summary_rows
