#!/usr/bin/env python3
"""Version 3: sequential Beta-Binomial readiness model with informed priors."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Tuple

from synthetic_mvp import CONCEPTS, PREREQUISITES, score_band

KAPPA = 10.0
PREREQUISITE_WEIGHT = 0.35
ACTIVITY_LOGIT_EFFECT = 0.35
ROOT_MEAN = 0.50
FAMILIARITY_MEANS = {
    "unfamiliar": 0.15,
    "vaguely_familiar": 0.35,
    "familiar": 0.60,
    "confident": 0.80,
}
EDUCATION_MEANS = {
    ("primary", "addition"): 0.65,
    ("lower_secondary", "addition"): 0.75,
    ("upper_secondary", "addition"): 0.82,
    ("undergraduate", "addition"): 0.88,
    ("postgraduate", "addition"): 0.90,
    ("adult_continuing_education", "addition"): 0.78,
}
BACKGROUND_EFFECTS = {
    "limited": -0.08,
    "ordinary": 0.00,
    "strong": 0.08,
    "uneven": 0.00,
}
BLOCK_ORDER = {
    "baseline": 0,
    "formative_1": 1,
    "formative_2": 2,
    "formative_3": 3,
    "formative_4": 4,
    "targeted_retest": 5,
    "final": 6,
}
CONCEPT_ORDER = [
    "counting_and_number_sense", "place_value", "number_types", "addition",
    "fractions", "subtraction", "decimals", "multiplication", "division",
    "exponents", "logarithms", "operation_properties",
]


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def clamp(value: float, low: float = 0.03, high: float = 0.97) -> float:
    return max(low, min(high, value))


def logit(probability: float) -> float:
    probability = clamp(probability)
    return math.log(probability / (1.0 - probability))


def logistic(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def beta_parameters(mean: float, kappa: float = KAPPA) -> Tuple[float, float]:
    if not 0.0 < mean < 1.0 or kappa <= 0:
        raise ValueError("mean must be in (0,1) and kappa must be positive")
    return kappa * mean, kappa * (1.0 - mean)


def beta_update(alpha: float, beta: float, correct: int, total: int) -> Tuple[float, float]:
    if alpha <= 0 or beta <= 0 or total < 0 or correct < 0 or correct > total:
        raise ValueError("invalid Beta parameters or score")
    return alpha + correct, beta + total - correct


def profile_mean(learner: Mapping[str, str], familiarity: Mapping[str, str], concept: str) -> Tuple[float, str]:
    familiarity_mean = FAMILIARITY_MEANS.get(familiarity.get(concept, ""))
    education_mean = EDUCATION_MEANS.get((learner.get("education_stage", ""), concept))
    if familiarity_mean is not None and education_mean is not None:
        mean, source = (familiarity_mean + education_mean) / 2.0, "familiarity+education"
    elif familiarity_mean is not None:
        mean, source = familiarity_mean, "familiarity"
    elif education_mean is not None:
        mean, source = education_mean, "education"
    else:
        mean, source = ROOT_MEAN, "neutral"
    effect = BACKGROUND_EFFECTS.get(learner.get("prior_math_exposure", "ordinary"), 0.0)
    return clamp(logistic(logit(mean) + effect)), source


def prerequisite_mean(concept: str, profile: float, previous_means: Mapping[str, float]) -> Tuple[float, str]:
    parents = PREREQUISITES.get(concept, [])
    available = [previous_means[parent] for parent in parents if parent in previous_means]
    if not available:
        return profile, "profile"
    parent_mean = sum(available) / len(available)
    mean = (1.0 - PREREQUISITE_WEIGHT) * profile + PREREQUISITE_WEIGHT * parent_mean
    return clamp(mean), "profile+direct_prerequisites"


def activity_adjusted_prior(previous_alpha: float, previous_beta: float, activity: bool) -> Tuple[float, float, str]:
    previous_mean = previous_alpha / (previous_alpha + previous_beta)
    if not activity:
        return previous_alpha, previous_beta, "previous_posterior"
    mean = clamp(logistic(logit(previous_mean) + ACTIVITY_LOGIT_EFFECT))
    alpha, beta = beta_parameters(mean)
    return alpha, beta, "previous_posterior+review_activity"


def aggregate(rows: Iterable[Mapping[str, str]]) -> Dict[Tuple[str, str, str], Tuple[int, int, int]]:
    totals: Dict[Tuple[str, str, str], List[int]] = defaultdict(lambda: [0, 0, 0])
    for row in rows:
        key = (row["learner_id"], row["assessment_block"], row["concept"])
        totals[key][0] += int(row["correct"])
        totals[key][1] += 1
        totals[key][2] += int(row.get("resource_activity", 0) == "1")
    return {key: (value[0], value[1], value[2]) for key, value in totals.items()}


def posterior_sd(alpha: float, beta: float) -> float:
    total = alpha + beta
    return math.sqrt(alpha * beta / (total * total * (total + 1.0)))


def actions(correct: int, total: int) -> Tuple[str, str, List[str]]:
    band = score_band(correct, total)
    recommendation = {
        "mastered": "proceed",
        "passed": "more_practice",
        "weak": "view_summary",
        "very_weak": "review_course",
    }[band]
    # These are learner choices, not restrictions. Any combination is allowed.
    available = ["retake_test", "view_summary", "review_course"]
    return band, recommendation, available


def sequential_posteriors(
    rows: List[Mapping[str, str]],
    learners: List[Mapping[str, str]],
    familiarity_rows: List[Mapping[str, str]],
) -> List[Dict[str, object]]:
    totals = aggregate(rows)
    learner_by_id = {row["learner_id"]: row for row in learners}
    familiarity_by_id: Dict[str, Dict[str, str]] = defaultdict(dict)
    for row in familiarity_rows:
        familiarity_by_id[row["learner_id"]][row["concept"]] = row["self_reported_familiarity"]
    blocks_by_learner: Dict[str, List[str]] = defaultdict(list)
    for learner_id, block, _ in totals:
        if block not in blocks_by_learner[learner_id]:
            blocks_by_learner[learner_id].append(block)

    output: List[Dict[str, object]] = []
    for learner_id in sorted(blocks_by_learner):
        learner = learner_by_id[learner_id]
        profile = familiarity_by_id[learner_id]
        previous: Dict[str, Tuple[float, float]] = {}
        for block in sorted(blocks_by_learner[learner_id], key=lambda item: BLOCK_ORDER.get(item, 99)):
            current_means: Dict[str, float] = {}
            current_parameters: Dict[str, Tuple[float, float]] = {}
            for concept in CONCEPT_ORDER:
                key = (learner_id, block, concept)
                if key not in totals:
                    if concept in previous:
                        current_parameters[concept] = previous[concept]
                        current_means[concept] = previous[concept][0] / sum(previous[concept])
                    continue
                correct, total, activity_questions = totals[key]
                activity = activity_questions > 0
                if block == "baseline":
                    profile_prior, profile_source = profile_mean(learner, profile, concept)
                    prior_mean, prior_source = prerequisite_mean(concept, profile_prior, current_means)
                    prior_alpha, prior_beta = beta_parameters(prior_mean)
                    if prior_source == "profile" and profile_source != "neutral":
                        prior_source = profile_source
                else:
                    previous_alpha, previous_beta = previous.get(concept, beta_parameters(ROOT_MEAN))
                    prior_alpha, prior_beta, prior_source = activity_adjusted_prior(previous_alpha, previous_beta, activity)
                    prior_mean = prior_alpha / (prior_alpha + prior_beta)
                posterior_alpha, posterior_beta = beta_update(prior_alpha, prior_beta, correct, total)
                posterior_mean = posterior_alpha / (posterior_alpha + posterior_beta)
                sd = posterior_sd(posterior_alpha, posterior_beta)
                band, recommendation, available_actions = actions(correct, total)
                current_means[concept] = posterior_mean
                current_parameters[concept] = (posterior_alpha, posterior_beta)
                output.append({
                    "learner_id": learner_id,
                    "assessment_block": block,
                    "concept": concept,
                    "correct": correct,
                    "total": total,
                    "resource_activity": int(activity),
                    "score_band": band,
                    "recommended_next_step": recommendation,
                    "prior_source": prior_source,
                    "prior_mean": round(prior_mean, 6),
                    "prior_alpha": round(prior_alpha, 6),
                    "prior_beta": round(prior_beta, 6),
                    "posterior_mean": round(posterior_mean, 6),
                    "posterior_alpha": round(posterior_alpha, 6),
                    "posterior_beta": round(posterior_beta, 6),
                    "posterior_sd": round(sd, 6),
                    "available_actions": ";".join(available_actions),
                })
            previous = current_parameters
    return output


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        if not rows:
            return
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--output", type=Path, default=Path("data/synthetic/mastery_v3_posteriors.csv"))
    args = parser.parse_args()
    results = sequential_posteriors(
        read_csv(args.data_dir / "assessments_observed.csv"),
        read_csv(args.data_dir / "learners.csv"),
        read_csv(args.data_dir / "familiarity.csv"),
    )
    write_csv(args.output, results)
    print(f"Wrote {len(results)} Version 3 posterior rows to {args.output}")


if __name__ == "__main__":
    main()
