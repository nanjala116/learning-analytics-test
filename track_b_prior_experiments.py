#!/usr/bin/env python3
"""Evaluate Track B priors and likelihood sensitivities on synthetic held-out learners.

Evaluation-only hidden mastery labels are used exclusively to score predictions;
they are never passed to prior construction or posterior updates. These scenarios
are simulator diagnostics, not evidence of real-world learner validity.
"""

from __future__ import annotations

import argparse
import csv
import json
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
    posterior_mastery,
    prerequisite_prior,
)

SENSITIVITY_MAPS = {
    "default": FAMILIARITY_PRIORS,
    "compressed": {"unfamiliar": 0.30, "vaguely_familiar": 0.40, "familiar": 0.60, "confident": 0.70},
    "expanded": {"unfamiliar": 0.05, "vaguely_familiar": 0.30, "familiar": 0.70, "confident": 0.95},
}
FAMILIARITY_SCENARIOS = ("informative", "uninformative", "misleading", "permuted")
RATING_ORDER = ("unfamiliar", "vaguely_familiar", "familiar", "confident", "not_sure")
REVERSED_RATINGS = {
    "unfamiliar": "confident", "vaguely_familiar": "familiar",
    "familiar": "vaguely_familiar", "confident": "unfamiliar", "not_sure": "not_sure",
}
RESPONSE_BETA_SENSITIVITY = {
    "default": ((8.0, 2.0), (9.0, 11.0)),
    "diffuse_same_means": ((4.0, 1.0), (4.5, 5.5)),
    "concentrated_same_means": ((16.0, 4.0), (18.0, 22.0)),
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


def scenario_ratings(
    rows: List[Mapping[str, str]], scenario: str, seed: int
) -> Dict[str, Dict[str, str]]:
    """Make controlled rating variants without changing assessment outcomes."""
    if scenario not in FAMILIARITY_SCENARIOS:
        raise ValueError(f"unknown familiarity scenario: {scenario}")
    output: Dict[str, Dict[str, str]] = defaultdict(dict)
    for row in rows:
        output[row["learner_id"]][row["concept"]] = row["self_reported_familiarity"]
    if scenario == "informative":
        return output
    rng = random.Random(seed + 104_729)
    if scenario == "misleading":
        for ratings in output.values():
            for concept, rating in list(ratings.items()):
                ratings[concept] = REVERSED_RATINGS.get(rating, rating)
    elif scenario == "uninformative":
        for ratings in output.values():
            for concept in list(ratings):
                ratings[concept] = rng.choice(RATING_ORDER)
    else:  # permuted: preserve each concept's rating distribution but break learner alignment
        learner_ids = sorted(output)
        for concept in CONCEPT_ORDER:
            ratings = [output[learner_id].get(concept, "not_sure") for learner_id in learner_ids]
            rng.shuffle(ratings)
            for learner_id, rating in zip(learner_ids, ratings):
                output[learner_id][concept] = rating
    return output


def prior_for_mode(
    mode: str,
    learner: Mapping[str, str],
    familiarity: Mapping[str, str],
    concept: str,
    previous: Mapping[str, float],
    familiarity_mapping: Mapping[str, float],
) -> float:
    familiarity_prior = familiarity_mapping.get(familiarity.get(concept, ""))
    education_prior = EDUCATION_PRIORS.get((learner.get("education_stage", ""), concept))
    if mode == "neutral":
        return ROOT_MASTERY_PRIOR
    if mode == "familiarity":
        return familiarity_prior if familiarity_prior is not None else ROOT_MASTERY_PRIOR
    if mode == "education":
        return education_prior if education_prior is not None else ROOT_MASTERY_PRIOR
    if mode == "combined":
        if familiarity_prior is not None and education_prior is not None:
            return (familiarity_prior + education_prior) / 2.0
        if familiarity_prior is not None:
            return familiarity_prior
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
        lower, upper = bin_index / bins, (bin_index + 1) / bins
        selected = [(prob, label) for prob, label in predictions
                    if lower <= prob < upper or (bin_index == bins - 1 and prob == upper)]
        if selected:
            output.append((f"calibration_bin_{bin_index + 1}", sum(label for _, label in selected) / len(selected)))
    return output


def evaluate(data_dir: Path, seed: int = 123, test_fraction: float = 0.20) -> List[Dict[str, object]]:
    metadata_path = data_dir / "metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        source_scenario = metadata.get("familiarity_generation_scenario", "informative")
        if source_scenario != "informative":
            raise ValueError("prior experiments require an informative source cohort; regenerate with --familiarity-scenario informative")
    learners = read_csv(data_dir / "learners.csv")
    familiarity_rows = read_csv(data_dir / "familiarity.csv")
    observed = read_csv(data_dir / "assessments_observed.csv")
    truth = read_csv(data_dir / "ground_truth_evaluation_only.csv")
    learner_by_id = {row["learner_id"]: row for row in learners}
    scores = baseline_scores(observed)
    labels = truth_labels(row for row in truth if row["assessment_block"] == "baseline")
    ids = sorted(learner_by_id)
    test_count = max(1, round(len(ids) * test_fraction))
    test_ids = set(random.Random(seed).sample(ids, test_count))
    observed_by_state: Dict[int, List[int]] = defaultdict(list)
    for row in observed:
        if row["assessment_block"] != "baseline" or row["learner_id"] not in test_ids:
            continue
        state = labels[(row["learner_id"], row["concept"])]
        observed_by_state[state].append(int(row["correct"]))
    prior_variants = [("neutral", "default"), ("familiarity", "default"),
                      ("education", "default"), ("combined", "default")]
    prior_variants += [("familiarity", name) for name in ("compressed", "expanded")]
    results: List[Dict[str, object]] = []

    def emit(scenario: str, mode: str, mapping_name: str, beta_name: str,
             stage: str, metric: str, value: float, sample_size: int) -> None:
        results.append({
            "familiarity_scenario": scenario,
            "variant": mode,
            "sensitivity_mapping": mapping_name,
            "response_beta_sensitivity": beta_name,
            "stage": stage,
            "metric": metric,
            "value": round(value, 6),
            "sample_size": sample_size,
            "split": "learner_held_out_test",
        })

    for scenario in FAMILIARITY_SCENARIOS:
        familiarity_by_id = scenario_ratings(familiarity_rows, scenario, seed)
        for mode, mapping_name in prior_variants:
            mapping = SENSITIVITY_MAPS[mapping_name]
            prior_predictions: List[Tuple[float, int]] = []
            posterior_predictions: List[Tuple[float, int]] = []
            for learner_id in sorted(test_ids):
                previous_priors: Dict[str, float] = {}
                previous_posteriors: Dict[str, float] = {}
                for concept in CONCEPT_ORDER:
                    prior_only = prior_for_mode(mode, learner_by_id[learner_id], familiarity_by_id[learner_id],
                                                concept, previous_priors, mapping)
                    correct, total = scores[(learner_id, concept)]
                    label = labels[(learner_id, concept)]
                    posterior_prior = prior_for_mode(mode, learner_by_id[learner_id], familiarity_by_id[learner_id],
                                                     concept, previous_posteriors, mapping)
                    posterior = posterior_mastery(posterior_prior, correct, total)
                    prior_predictions.append((prior_only, label))
                    posterior_predictions.append((posterior, label))
                    previous_priors[concept] = prior_only
                    # Posterior-stage prerequisite fallback uses earlier concepts' latest posteriors.
                    previous_posteriors[concept] = posterior
            for stage, predictions in (("prior_only", prior_predictions),
                                       ("posterior_after_baseline", posterior_predictions)):
                for metric, value in score_metrics(predictions).items():
                    emit(scenario, mode, mapping_name, "default", stage, metric, value, len(predictions))
                for metric, value in calibration_rows(predictions):
                    emit(scenario, mode, mapping_name, "default", stage, metric, value, len(predictions))

    # Isolate likelihood-prior concentration sensitivity with informative ratings,
    # the combined mastery prior, and identical held-out learners/outcomes.
    familiar = scenario_ratings(familiarity_rows, "informative", seed)
    for beta_name, (mastered_beta, not_mastered_beta) in RESPONSE_BETA_SENSITIVITY.items():
        prior_predictions = []
        posterior_predictions = []
        for learner_id in sorted(test_ids):
            previous_priors: Dict[str, float] = {}
            previous_posteriors: Dict[str, float] = {}
            for concept in CONCEPT_ORDER:
                prior_only = prior_for_mode("combined", learner_by_id[learner_id], familiar[learner_id],
                                            concept, previous_priors, SENSITIVITY_MAPS["default"])
                posterior_prior = prior_for_mode("combined", learner_by_id[learner_id], familiar[learner_id],
                                                 concept, previous_posteriors, SENSITIVITY_MAPS["default"])
                correct, total = scores[(learner_id, concept)]
                label = labels[(learner_id, concept)]
                posterior = posterior_mastery(posterior_prior, correct, total, mastered_beta, not_mastered_beta)
                prior_predictions.append((prior_only, label))
                posterior_predictions.append((posterior, label))
                previous_priors[concept] = prior_only
                previous_posteriors[concept] = posterior
        for stage, predictions in (("prior_only", prior_predictions),
                                   ("posterior_after_baseline", posterior_predictions)):
            for metric, value in score_metrics(predictions).items():
                emit("informative", "combined", "default", beta_name, stage, metric, value, len(predictions))
            for metric, value in calibration_rows(predictions):
                emit("informative", "combined", "default", beta_name, stage, metric, value, len(predictions))
        for state, values in sorted(observed_by_state.items()):
            if values:
                alpha, beta = mastered_beta if state else not_mastered_beta
                expected = alpha / (alpha + beta)
                observed_rate = sum(values) / len(values)
                emit("informative", "combined", "default", beta_name, "response_rate_check",
                     f"observed_correct_rate_hidden_state_{state}", observed_rate, len(values))
                emit("informative", "combined", "default", beta_name, "response_rate_check",
                     f"absolute_difference_from_calibration_{state}", abs(observed_rate - expected), len(values))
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
