#!/usr/bin/env python3
"""Generate synthetic learners and event-indexed assessment evidence.

Learners are not assigned archetypes. Their observed assessment scores determine
score bands, and those bands influence later simulated performance. Hidden skill
and mastery are written only to the evaluation file.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

CONCEPTS = [
    "counting_and_number_sense", "place_value", "number_types", "addition",
    "subtraction", "multiplication", "fractions", "decimals", "division",
    "exponents", "logarithms", "operation_properties",
]

PREREQUISITES = {
    "place_value": ["counting_and_number_sense"],
    "number_types": ["place_value"],
    "addition": ["number_types"],
    "subtraction": ["addition"],
    "multiplication": ["addition", "subtraction"],
    "fractions": ["number_types"],
    "decimals": ["fractions"],
    "division": ["multiplication", "fractions", "decimals"],
    "exponents": ["multiplication"],
    "logarithms": ["exponents"],
    "operation_properties": ["addition", "multiplication"],
}

BASELINE_BLUEPRINT = {
    "counting_and_number_sense": 4, "place_value": 4, "number_types": 4,
    "addition": 4, "subtraction": 4, "multiplication": 5, "fractions": 5,
    "decimals": 4, "division": 4, "exponents": 3, "logarithms": 1,
    "operation_properties": 3,
}
FORMATIVE_BLUEPRINTS = {
    "foundations": {"counting_and_number_sense": 4, "place_value": 4, "number_types": 3, "addition": 3, "subtraction": 3, "operation_properties": 3},
    "operations": {"addition": 3, "subtraction": 3, "multiplication": 4, "division": 4, "operation_properties": 3, "number_types": 3},
    "fractions_decimals": {"fractions": 7, "decimals": 6, "division": 4, "number_types": 3},
    "powers_volume": {"multiplication": 4, "exponents": 6, "division": 3, "operation_properties": 3, "fractions": 4},
}

SCORE_BANDS = [
    ("very_weak", 0.00, 0.30),
    ("weak", 0.30, 0.50),
    ("passed", 0.50, 0.80),
    ("mastered", 0.80, 1.01),
]
EDUCATION_STAGES = ["primary", "lower_secondary", "upper_secondary", "undergraduate", "postgraduate", "adult_continuing_education"]
FAMILIARITY_RATINGS = ("unfamiliar", "vaguely_familiar", "familiar", "confident", "not_sure")
FAMILIARITY_CONDITIONALS = {
    "informative": {
        True: {"unfamiliar": .03, "vaguely_familiar": .12, "familiar": .38, "confident": .39, "not_sure": .08},
        False: {"unfamiliar": .38, "vaguely_familiar": .34, "familiar": .15, "confident": .04, "not_sure": .09},
    },
    "uninformative": {
        True: {"unfamiliar": .20, "vaguely_familiar": .20, "familiar": .20, "confident": .20, "not_sure": .20},
        False: {"unfamiliar": .20, "vaguely_familiar": .20, "familiar": .20, "confident": .20, "not_sure": .20},
    },
    "misleading": {
        True: {"unfamiliar": .38, "vaguely_familiar": .34, "familiar": .15, "confident": .04, "not_sure": .09},
        False: {"unfamiliar": .03, "vaguely_familiar": .12, "familiar": .38, "confident": .39, "not_sure": .08},
    },
}


@dataclass(frozen=True)
class Learner:
    learner_id: str
    age_band: str
    education_stage: str
    prior_math_exposure: str
    programming_exposure: str
    learning_goal: str


def score_band(correct: int, total: int) -> str:
    if total <= 0 or correct < 0 or correct > total:
        raise ValueError("score must satisfy total > 0 and 0 <= correct <= total")
    proportion = correct / total
    for name, lower, upper in SCORE_BANDS:
        if lower <= proportion < upper:
            return name
    return "mastered"


def bounded(value: float, low: float = 0.03, high: float = 0.97) -> float:
    return max(low, min(high, value))


def beta_for_mean(mean: float, concentration: float) -> Tuple[float, float]:
    mean = bounded(mean)
    return mean * concentration, (1.0 - mean) * concentration


def sampled_probability(rng: random.Random, mean: float, concentration: float = 24.0) -> float:
    alpha, beta = beta_for_mean(mean, concentration)
    return bounded(rng.betavariate(alpha, beta))


def make_learners(rng: random.Random, count: int) -> List[Learner]:
    if count != 50:
        raise ValueError("The MVP cohort is defined as exactly 50 learners")
    learners = []
    for index in range(1, count + 1):
        learners.append(Learner(
            learner_id=f"L{index:03d}",
            age_band=rng.choice(["7-9", "10-12", "13-15", "16-18", "19-25", "26+"]),
            education_stage=rng.choice(EDUCATION_STAGES),
            prior_math_exposure=rng.choice(["limited", "ordinary", "strong", "uneven"]),
            programming_exposure=rng.choice(["none", "informal", "introductory", "substantial", "mixed"]),
            learning_goal=rng.choice(["arithmetic_foundations", "fractions", "division", "volume_applications"]),
        ))
    return learners


def profile_skill_mean(learner: Learner, rng: random.Random) -> float:
    exposure_adjustment = {"limited": -.12, "ordinary": 0.0, "strong": .12, "uneven": rng.uniform(-.10, .10)}[learner.prior_math_exposure]
    education_adjustment = {"primary": -.05, "lower_secondary": 0.0, "upper_secondary": .04, "undergraduate": .03, "postgraduate": .03, "adult_continuing_education": .01}[learner.education_stage]
    return bounded(.52 + exposure_adjustment + education_adjustment + rng.uniform(-.14, .14))


def concept_mean(base_skill: float, concept: str, block: str, score_band_at_baseline: str | None, learning_response: float) -> float:
    advanced = {"fractions", "decimals", "division", "exponents", "logarithms", "operation_properties"}
    foundational = {"counting_and_number_sense", "place_value", "number_types", "addition", "subtraction"}
    value = base_skill
    if concept in advanced:
        value -= .04
    if concept in {"fractions", "division", "exponents"}:
        value -= .03
    if block == "baseline":
        return bounded(value)
    if block == "formative":
        value += .04 + learning_response
    elif block == "retest":
        value += .08 + learning_response
    elif block == "final":
        value += .06 + learning_response
    if score_band_at_baseline == "very_weak":
        value += .02
    elif score_band_at_baseline == "weak":
        value += .05
    elif score_band_at_baseline == "passed":
        value += .04
    elif score_band_at_baseline == "mastered":
        value += .02
    # A band-dependent learning response permits improvement without naming a type.
    return bounded(value)


def question_category(concept: str, index: int, rng: random.Random) -> str:
    if concept in {"counting_and_number_sense", "place_value", "addition", "subtraction", "multiplication"}:
        return "procedural" if index % 3 else "word_problem"
    if concept in {"fractions", "decimals", "division"}:
        return rng.choice(["procedural", "representation", "word_problem"])
    if concept == "exponents":
        return rng.choice(["procedural", "notation", "volume_application"])
    return rng.choice(["procedural", "transfer", "word_problem"])


def sample_familiarity(rng: random.Random, mastered: bool, scenario: str = "informative") -> str:
    """Sample a noisy pre-course rating conditional on baseline mastery."""
    if scenario == "permuted":
        scenario = "informative"
    if scenario not in FAMILIARITY_CONDITIONALS:
        raise ValueError(f"unknown familiarity scenario: {scenario}")
    distribution = FAMILIARITY_CONDITIONALS[scenario][bool(mastered)]
    return rng.choices(list(distribution), weights=list(distribution.values()), k=1)[0]


def write_csv(path: Path, rows: Iterable[Dict[str, object]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def generate(count: int, seed: int, familiarity_scenario: str = "informative") -> Tuple[List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]]]:
    if familiarity_scenario not in {"informative", "uninformative", "misleading", "permuted"}:
        raise ValueError("familiarity_scenario must be informative, uninformative, misleading, or permuted")
    rng = random.Random(seed)
    learners = make_learners(rng, count)
    learner_rows = [vars(learner) for learner in learners]
    # Preserve the legacy assessment stream: familiarity has its own random stream
    # and cannot perturb simulated ability or assessment outcomes.
    for _learner in learners:
        for _concept in CONCEPTS:
            rng.choice(FAMILIARITY_RATINGS)
    familiarity_rng = random.Random(seed + 104_729)
    familiarity_rows: List[Dict[str, object]] = []
    observed_rows: List[Dict[str, object]] = []
    truth_rows: List[Dict[str, object]] = []
    baseline_scores: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    latent_skill: Dict[str, float] = {learner.learner_id: profile_skill_mean(learner, rng) for learner in learners}
    learning_response: Dict[str, float] = {learner.learner_id: rng.uniform(-.03, .16) for learner in learners}
    baseline_mastery = {
        (learner.learner_id, concept): concept_mean(
            latent_skill[learner.learner_id], concept, "baseline", None,
            learning_response[learner.learner_id]
        ) >= .60
        for learner in learners for concept in CONCEPTS
    }
    for learner in learners:
        for concept in CONCEPTS:
            rating = sample_familiarity(
                familiarity_rng, baseline_mastery[(learner.learner_id, concept)],
                "informative" if familiarity_scenario == "permuted" else familiarity_scenario,
            )
            familiarity_rows.append({"learner_id": learner.learner_id, "concept": concept,
                                     "self_reported_familiarity": rating})
    if familiarity_scenario == "permuted":
        permutation_rng = random.Random(seed + 7_919)
        for concept in CONCEPTS:
            concept_rows = [row for row in familiarity_rows if row["concept"] == concept]
            ratings = [str(row["self_reported_familiarity"]) for row in concept_rows]
            permutation_rng.shuffle(ratings)
            for row, rating in zip(concept_rows, ratings):
                row["self_reported_familiarity"] = rating
    baseline_band: Dict[str, str] = {}
    question_counter = 1

    def emit_block(learner: Learner, block_name: str, block_type: str, blueprint: Dict[str, int], attempt_number: int, prior_attempts: Dict[str, str]) -> None:
        nonlocal question_counter
        learner_id = learner.learner_id
        for concept, n_questions in blueprint.items():
            mean = concept_mean(latent_skill[learner_id], concept, block_type, baseline_band.get(learner_id), learning_response[learner_id])
            assessment_id = f"{learner_id}_{block_name}"
            for local_index in range(1, n_questions + 1):
                category = question_category(concept, local_index, rng)
                difficulty = rng.choice(["introductory", "standard", "challenging"])
                difficulty_adjustment = {"introductory": .08, "standard": 0.0, "challenging": -.10}[difficulty]
                category_mean = bounded(mean - .16) if category in {"transfer", "word_problem", "volume_application"} and learner.prior_math_exposure == "uneven" else mean
                category_mean = bounded(category_mean + difficulty_adjustment)
                correct = int(rng.random() < sampled_probability(rng, category_mean, 28.0))
                observed_rows.append({
                    "learner_id": learner_id, "assessment_id": assessment_id, "assessment_block": block_name,
                    "assessment_type": block_type, "concept": concept, "question_id": f"Q{question_counter:05d}",
                    "question_category": category, "difficulty": difficulty,
                    "correct": correct, "attempt_number": attempt_number, "prior_attempt_id": prior_attempts.get(concept, ""),
                    "resource_activity": int(block_type in {"formative", "retest"} and rng.random() < .65),
                })
                if block_name == "baseline":
                    baseline_scores[learner_id][0] += correct
                    baseline_scores[learner_id][1] += 1
                question_counter += 1
        if block_name == "baseline":
            correct, total = baseline_scores[learner_id]
            baseline_band[learner_id] = score_band(correct, total)
            learning_response[learner_id] += {
                "very_weak": .02,
                "weak": .04,
                "passed": .05,
                "mastered": .02,
            }[baseline_band[learner_id]]

    for learner in learners:
        prior_attempts: Dict[str, str] = {}
        emit_block(learner, "baseline", "baseline", BASELINE_BLUEPRINT, 1, prior_attempts)
        for position, (_, blueprint) in enumerate(FORMATIVE_BLUEPRINTS.items(), start=1):
            emit_block(learner, f"formative_{position}", "formative", blueprint, 1, prior_attempts)
            for concept in blueprint:
                prior_attempts[concept] = f"{learner.learner_id}_formative_{position}"
        target = "multiplication" if baseline_band[learner.learner_id] in {"very_weak", "weak"} else rng.choice(["addition", "multiplication", "fractions", "division"])
        emit_block(learner, "targeted_retest", "retest", {target: 20}, 2, prior_attempts)
        prior_attempts[target] = f"{learner.learner_id}_targeted_retest"
        emit_block(learner, "final", "final", BASELINE_BLUEPRINT, 1, prior_attempts)

        for block_name, block_type in [("baseline", "baseline"), ("formative_1", "formative"), ("formative_2", "formative"), ("formative_3", "formative"), ("formative_4", "formative"), ("targeted_retest", "retest"), ("final", "final")]:
            truth_rows.append({
                "learner_id": learner.learner_id, "assessment_block": block_name,
                "latent_skill_for_evaluation_only": round(latent_skill[learner.learner_id], 6),
                "hidden_mastery_threshold": 0.60,
                "hidden_mastery_concepts": ";".join(c for c in CONCEPTS if concept_mean(latent_skill[learner.learner_id], c, block_type, baseline_band.get(learner.learner_id), learning_response[learner.learner_id]) >= 0.60),
            })
    return learner_rows, familiarity_rows, observed_rows, truth_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--learners", type=int, default=50)
    parser.add_argument("--output-dir", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--familiarity-scenario", choices=["informative", "uninformative", "misleading", "permuted"], default="informative")
    args = parser.parse_args()
    learners, familiarity, observations, truth = generate(args.learners, args.seed, args.familiarity_scenario)
    output = args.output_dir
    write_csv(output / "learners.csv", learners, list(learners[0]))
    write_csv(output / "familiarity.csv", familiarity, list(familiarity[0]))
    write_csv(output / "assessments_observed.csv", observations, list(observations[0]))
    write_csv(output / "ground_truth_evaluation_only.csv", truth, list(truth[0]))
    baseline_totals: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    for row in observations:
        if row["assessment_block"] == "baseline":
            baseline_totals[str(row["learner_id"])][0] += int(row["correct"])
            baseline_totals[str(row["learner_id"])][1] += 1
    band_counts = Counter(score_band(c, t) for c, t in baseline_totals.values())
    metadata = {
        "seed": args.seed, "learner_count": args.learners, "question_count": len(observations),
        "familiarity_generation_scenario": args.familiarity_scenario,
        "note": "ground_truth_evaluation_only.csv must not be supplied to inference",
        "assessment_sizes": {"baseline": 45, "formative": 20, "targeted_retest": 20, "final": 45},
        "score_band_definition": {
            "very_weak": "below 30%",
            "weak": "30% to below 50%",
            "passed": "50% to below 80%",
            "mastered": "80% or higher",
        },
        "baseline_score_band_counts": dict(sorted(band_counts.items())),
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {len(learners)} learners and {len(observations)} observed question rows in {output}")
    print(f"Baseline score bands: {dict(sorted(band_counts.items()))}")


if __name__ == "__main__":
    main()
