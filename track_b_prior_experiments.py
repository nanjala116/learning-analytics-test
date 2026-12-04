#!/usr/bin/env python3
"""Compare Track B mastery-prior choices on a learner-held-out synthetic split.

The synthetic hidden mastery file is used only as an evaluation label. The
experiment never supplies it to the Track B updater. Results are simulator
diagnostics, not evidence that the priors are valid for real learners.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Tuple

from mastery_bn import (
    CONCEPT_ORDER,
    EDUCATION_PRIORS,
    FAMILIARITY_PRIORS,
    ROOT_MASTERY_PRIOR,
    ancestors,
    posterior_mastery,
    prerequisite_prior,
    profile_concept_prior,
)

SENSITIVITY_MAPS = {
    "default": FAMILIARITY_PRIORS,
    "compressed": {"unfamiliar": 0.30, "vaguely_familiar": 0.40, "familiar": 0.60, "confident": 0.70},
    "expanded": {"unfamiliar": 0.05, "vaguely_familiar": 0.30, "familiar": 0.70, "confident": 0.95},
}


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def truth_labels(rows: Iterable[Mapping[str, str]]) -> Dict[Tuple[str, str], int]:
    labels = {}
    for row in rows:
        concepts = set(filter(None, row.get("hidden_mastery_concepts", "").split(";")))
        for concept in CONCEPT_ORDER:
            labels[(row["learner_id"], concept)] = int(concept in concepts)
    return labels


def baseline_scores(rows: Iterable[Mapping[str, str]]) -> Dict[Tuple[str, str], Tuple[int, int]]:
    totals: Dict[Tuple[str, str], List[int]] = defaultdict(lambda: [0, 0])
    for row in rows:
        if row["assessment_block"] != "baseline":
            continue
        key = (row["learner_id"], row["concept"])
        totals[key][0] += int(row["correct"])
        totals[key][1] += 1
    return {key: (value[0], value[1]) for key, value in totals.items()}


def prior_for_mode(
    mode: str,
    learner: Mapping[str, str],
    familiarity: Mapping[str, str],
    concept: str,
    previous: Mapping[str, float],
    familiarity_mapping: Mapping[str, float],
) -> float:
    if mode == "neutral":
        return ROOT_MASTERY_PRIOR
    if mode == "familiarity":
        return familiarity_mapping.get(familiarity.get(concept, ""), ROOT_MASTERY_PRIOR)
    if mode == "education":
        return EDUCATION_PRIORS.get((learner.get("education_stage", ""), concept), ROOT_MASTERY_PRIOR)
    if mode == "combined":
        familiarity_prior = familiarity_mapping.get(familiarity.get(concept, ""))
        if familiarity_prior is not None:
            return familiarity_prior
        education_prior = EDUCATION_PRIORS.get((learner.get("education_stage", ""), concept))
        if education_prior is not None:
            return education_prior
        return prerequisite_prior(concept, previous)[0]
    raise ValueError(f"unknown prior mode: {mode}")


def score_metrics(predictions: List[Tuple[float, int]]) -> Dict[str, float]:
    if not predictions:
        return {"brier": math.nan, "log_loss": math.nan, "accuracy_at_0_5": math.nan}
    brier = sum((prob - label) ** 2 for prob, label in predictions) / len(predictions)
    log_loss = sum(
        -(label * math.log(max(prob, 1e-12)) + (1 - label) * math.log(max(1 - prob, 1e-12)))
        for prob, label in predictions
    ) / len(predictions)
    accuracy = sum((prob >= 0.5) == bool(label) for prob, label in predictions) / len(predictions)
    return {"brier": brier, "log_loss": log_loss, "accuracy_at_0_5": accuracy}


def calibration_rows(predictions: List[Tuple[float, int]], bins: int = 5) -> List[Tuple[str, float]]:
    output = []
    for bin_index in range(bins):
        lower = bin_index / bins
        upper = (bin_index + 1) / bins
        selected = [(prob, label) for prob, label in predictions if lower <= prob < upper or (bin_index == bins - 1 and prob == upper)]
        if selected:
            output.append((f"calibration_bin_{bin_index + 1}", sum(label for _, label in selected) / len(selected)))
    return output


def evaluate(
    data_dir: Path,
    seed: int = 123,
    test_fraction: float = 0.20,
) -> List[Dict[str, object]]:
    learners = read_csv(data_dir / "learners.csv")
    familiarity_rows = read_csv(data_dir / "familiarity.csv")
    observed = read_csv(data_dir / "assessments_observed.csv")
    truth = read_csv(data_dir / "ground_truth_evaluation_only.csv")
    learner_by_id = {row["learner_id"]: row for row in learners}
    familiarity_by_id: Dict[str, Dict[str, str]] = defaultdict(dict)
    for row in familiarity_rows:
        familiarity_by_id[row["learner_id"]][row["concept"]] = row["self_reported_familiarity"]
    scores = baseline_scores(observed)
    labels = truth_labels(row for row in truth if row["assessment_block"] == "baseline")

    ids = sorted(learner_by_id)
    test_count = max(1, round(len(ids) * test_fraction))
    test_ids = set(random.Random(seed).sample(ids, test_count))
    variants = [("neutral", "default"), ("familiarity", "default"), ("education", "default"), ("combined", "default")]
    variants += [("familiarity", mapping_name) for mapping_name in ("compressed", "expanded")]
    results: List[Dict[str, object]] = []
    for mode, mapping_name in variants:
        mapping = SENSITIVITY_MAPS[mapping_name]
        prior_predictions: List[Tuple[float, int]] = []
        posterior_predictions: List[Tuple[float, int]] = []
        observed_by_state: Dict[int, List[int]] = defaultdict(list)
        for learner_id in sorted(test_ids):
            previous: Dict[str, float] = {}
            for concept in CONCEPT_ORDER:
                prior = prior_for_mode(mode, learner_by_id[learner_id], familiarity_by_id[learner_id], concept, previous, mapping)
                correct, total = scores[(learner_id, concept)]
                posterior = posterior_mastery(prior, correct, total)
                label = labels[(learner_id, concept)]
                prior_predictions.append((prior, label))
                posterior_predictions.append((posterior, label))
                observed_by_state[label].extend([int(row["correct"]) for row in observed if row["assessment_block"] == "baseline" and row["learner_id"] == learner_id and row["concept"] == concept])
                previous[concept] = prior
        for stage, predictions in (("prior_only", prior_predictions), ("posterior_after_baseline", posterior_predictions)):
            for metric, value in score_metrics(predictions).items():
                results.append({"variant": mode, "sensitivity_mapping": mapping_name, "stage": stage, "metric": metric, "value": round(value, 6), "sample_size": len(predictions), "split": "learner_held_out_test"})
            for metric, value in calibration_rows(predictions):
                results.append({"variant": mode, "sensitivity_mapping": mapping_name, "stage": stage, "metric": metric, "value": round(value, 6), "sample_size": len(predictions), "split": "learner_held_out_test"})
        for state, values in sorted(observed_by_state.items()):
            if values:
                expected = 0.80 if state else 0.45
                results.append({"variant": mode, "sensitivity_mapping": mapping_name, "stage": "response_rate_check", "metric": f"observed_correct_rate_hidden_state_{state}", "value": round(sum(values) / len(values), 6), "sample_size": len(values), "split": "learner_held_out_test"})
                results.append({"variant": mode, "sensitivity_mapping": mapping_name, "stage": "response_rate_check", "metric": f"absolute_difference_from_calibration_{state}", "value": round(abs(sum(values) / len(values) - expected), 6), "sample_size": len(values), "split": "learner_held_out_test"})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--output", type=Path, default=Path("data/synthetic/track_b_prior_ablation.csv"))
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--test-fraction", type=float, default=0.20)
    args = parser.parse_args()
    if not 0.0 < args.test_fraction < 1.0:
        raise SystemExit("--test-fraction must be between 0 and 1")
    results = evaluate(args.data_dir, args.seed, args.test_fraction)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print(f"Wrote {len(results)} prior-ablation metrics to {args.output}")


if __name__ == "__main__":
    main()
