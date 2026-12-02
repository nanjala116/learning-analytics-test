#!/usr/bin/env python3
"""Generate synthetic learners and event-indexed assessment evidence.

The simulator is deliberately separate from inference. It writes observed CSVs
without hidden mastery and a separate ground-truth CSV for evaluation only.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

CONCEPTS = [
    "counting_and_number_sense",
    "place_value",
    "number_types",
    "addition",
    "subtraction",
    "multiplication",
    "fractions",
    "decimals",
    "division",
    "exponents",
    "logarithms",
    "operation_properties",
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

# Baseline and final are comprehensive parallel forms. Formatives sum to 20.
BASELINE_BLUEPRINT = {
    "counting_and_number_sense": 4,
    "place_value": 4,
    "number_types": 4,
    "addition": 4,
    "subtraction": 4,
    "multiplication": 5,
    "fractions": 5,
    "decimals": 4,
    "division": 4,
    "exponents": 3,
    "logarithms": 1,
    "operation_properties": 3,
}
FORMATIVE_BLUEPRINTS = {
    "foundations": {
        "counting_and_number_sense": 4,
        "place_value": 4,
        "number_types": 3,
        "addition": 3,
        "subtraction": 3,
        "operation_properties": 3,
    },
    "operations": {
        "addition": 3,
        "subtraction": 3,
        "multiplication": 4,
        "division": 4,
        "operation_properties": 3,
        "number_types": 3,
    },
    "fractions_decimals": {
        "fractions": 7,
        "decimals": 6,
        "division": 4,
        "number_types": 3,
    },
    "powers_volume": {
        "multiplication": 4,
        "exponents": 6,
        "division": 3,
        "operation_properties": 3,
        "fractions": 4,
    },
}

ARCHETYPE_COUNTS = {
    "consistent_high_performer": 8,
    "steady_average": 12,
    "struggling_foundational": 10,
    "late_bloomer": 8,
    "uneven_transfer": 6,
    "inconsistent_test_anxious": 6,
}

EDUCATION_STAGES = [
    "primary",
    "lower_secondary",
    "upper_secondary",
    "undergraduate",
    "postgraduate",
    "adult_continuing_education",
]

@dataclass(frozen=True)
class Learner:
    learner_id: str
    archetype: str
    age_band: str
    education_stage: str
    prior_math_exposure: str
    programming_exposure: str
    learning_goal: str


def beta_mean(alpha: float, beta: float) -> float:
    return alpha / (alpha + beta)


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
    archetypes = [name for name, n in ARCHETYPE_COUNTS.items() for _ in range(n)]
    rng.shuffle(archetypes)
    learners = []
    for index, archetype in enumerate(archetypes, start=1):
        if archetype in {"consistent_high_performer", "late_bloomer"}:
            exposure = rng.choice(["ordinary", "strong", "uneven"])
        elif archetype == "struggling_foundational":
            exposure = rng.choice(["limited", "uneven", "ordinary"])
        else:
            exposure = rng.choice(["limited", "ordinary", "strong", "uneven"])
        if archetype == "uneven_transfer":
            programming = rng.choice(["introductory", "substantial", "mixed"])
        else:
            programming = rng.choice(["none", "informal", "introductory", "substantial", "mixed"])
        learners.append(
            Learner(
                learner_id=f"L{index:03d}",
                archetype=archetype,
                age_band=rng.choice(["7-9", "10-12", "13-15", "16-18", "19-25", "26+"]),
                education_stage=rng.choice(EDUCATION_STAGES),
                prior_math_exposure=exposure,
                programming_exposure=programming,
                learning_goal=rng.choice(["arithmetic_foundations", "fractions", "division", "volume_applications"]),
            )
        )
    return learners


def archetype_mean(archetype: str, block: str, concept: str, rng: random.Random) -> float:
    """Return the expected question-correct probability for a learner/block."""
    base = {
        "consistent_high_performer": {"baseline": .84, "formative": .88, "retest": .91, "final": .90},
        "steady_average": {"baseline": .56, "formative": .63, "retest": .70, "final": .72},
        "struggling_foundational": {"baseline": .34, "formative": .41, "retest": .50, "final": .55},
        "late_bloomer": {"baseline": .36, "formative": .43, "retest": .76, "final": .82},
        "uneven_transfer": {"baseline": .64, "formative": .68, "retest": .72, "final": .73},
        "inconsistent_test_anxious": {"baseline": .62, "formative": .62, "retest": .68, "final": .70},
    }[archetype][block]
    foundational = {"counting_and_number_sense", "place_value", "number_types", "addition", "subtraction"}
    advanced = {"fractions", "decimals", "division", "exponents", "logarithms", "operation_properties"}
    if archetype == "struggling_foundational" and concept in foundational:
        base -= .10
    if archetype == "struggling_foundational" and concept in advanced:
        base -= .05
    if archetype == "consistent_high_performer" and concept in {"fractions", "division", "exponents"}:
        base -= .04
    if archetype == "late_bloomer" and block in {"baseline", "formative"} and concept in {"multiplication", "division", "fractions"}:
        base -= .10
    if archetype == "uneven_transfer":
        # The question-category adjustment is applied when rows are generated.
        if concept in {"fractions", "division", "exponents"}:
            base -= .04
    if archetype == "inconsistent_test_anxious":
        base += rng.uniform(-.16, .12)
    return bounded(base)


def hidden_mastery(archetype: str, concept: str, block: str) -> bool:
    mean = archetype_mean(archetype, block, concept, random.Random(0))
    # Ground truth is a deliberately coarse simulated state, not an input feature.
    return mean >= .60


def question_category(concept: str, index: int, rng: random.Random) -> str:
    if concept in {"counting_and_number_sense", "place_value", "addition", "subtraction", "multiplication"}:
        return "procedural" if index % 3 else "word_problem"
    if concept in {"fractions", "decimals", "division"}:
        return rng.choice(["procedural", "representation", "word_problem"])
    if concept == "exponents":
        return rng.choice(["procedural", "notation", "volume_application"])
    return rng.choice(["procedural", "transfer", "word_problem"])


def write_csv(path: Path, rows: Iterable[Dict[str, object]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def generate(count: int, seed: int) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]]]:
    rng = random.Random(seed)
    learners = make_learners(rng, count)
    learner_rows = [vars(learner) for learner in learners]
    familiarity_rows: List[Dict[str, object]] = []
    rating_choices = ["unfamiliar", "vaguely_familiar", "familiar", "confident", "not_sure"]
    for learner in learners:
        for concept in CONCEPTS:
            rating = rng.choice(rating_choices)
            familiarity_rows.append({
                "learner_id": learner.learner_id,
                "concept": concept,
                "self_reported_familiarity": rating,
            })
    observed_rows: List[Dict[str, object]] = []
    truth_rows: List[Dict[str, object]] = []
    question_counter = 1
    for learner in learners:
        prior_attempts: Dict[str, str] = {}
        blocks = [("baseline", "baseline", BASELINE_BLUEPRINT)]
        for position, (name, blueprint) in enumerate(FORMATIVE_BLUEPRINTS.items(), start=1):
            blocks.append((f"formative_{position}", "formative", blueprint))
        # A targeted retest is included for every learner, but its target is selected
        # from the learner's observed baseline/formative evidence below.
        blocks.append(("final", "final", BASELINE_BLUEPRINT))
        for block_name, block_type, blueprint in blocks:
            assessment_id = f"{learner.learner_id}_{block_name}"
            attempt_number = 1
            for concept, n_questions in blueprint.items():
                mean = archetype_mean(learner.archetype, block_type, concept, rng)
                for local_index in range(1, n_questions + 1):
                    category = question_category(concept, local_index, rng)
                    category_mean = mean
                    if learner.archetype == "uneven_transfer" and category in {"transfer", "word_problem", "volume_application"}:
                        category_mean = bounded(mean - .18)
                    p = sampled_probability(rng, category_mean, concentration=28.0)
                    correct = int(rng.random() < p)
                    observed_rows.append({
                        "learner_id": learner.learner_id,
                        "assessment_id": assessment_id,
                        "assessment_block": block_name,
                        "assessment_type": block_type,
                        "concept": concept,
                        "question_id": f"Q{question_counter:05d}",
                        "question_category": category,
                        "difficulty": rng.choice(["introductory", "standard", "challenging"]),
                        "correct": correct,
                        "attempt_number": attempt_number,
                        "prior_attempt_id": prior_attempts.get(concept, ""),
                        "resource_activity": int(block_type in {"formative", "retest"} and rng.random() < .65),
                    })
                    question_counter += 1
                prior_attempts[concept] = assessment_id
            # Truth is kept separately and is indexed by block/concept, not exposed.
            for concept in blueprint:
                truth_rows.append({
                    "learner_id": learner.learner_id,
                    "assessment_block": block_name,
                    "concept": concept,
                    "hidden_mastery": int(hidden_mastery(learner.archetype, concept, block_type)),
                    "archetype_for_evaluation_only": learner.archetype,
                })
        # Add a targeted retest after the formative sequence. It is intentionally
        # based on a prerequisite/advanced pair and gives the retest recommendation
        # layer a direct evidence block to consume.
        target = "multiplication" if learner.archetype == "late_bloomer" else rng.choice(["addition", "multiplication", "fractions", "division"])
        block_name, block_type, blueprint = "targeted_retest", "retest", {target: 20}
        assessment_id = f"{learner.learner_id}_{block_name}"
        prior_id = prior_attempts.get(target, "")
        mean = archetype_mean(learner.archetype, block_type, target, rng)
        for local_index in range(1, 21):
            category = question_category(target, local_index, rng)
            p = sampled_probability(rng, mean, concentration=24.0)
            observed_rows.append({
                "learner_id": learner.learner_id,
                "assessment_id": assessment_id,
                "assessment_block": block_name,
                "assessment_type": block_type,
                "concept": target,
                "question_id": f"Q{question_counter:05d}",
                "question_category": category,
                "difficulty": rng.choice(["introductory", "standard", "challenging"]),
                "correct": int(rng.random() < p),
                "attempt_number": 2,
                "prior_attempt_id": prior_id,
                "resource_activity": 1,
            })
            question_counter += 1
        truth_rows.append({
            "learner_id": learner.learner_id,
            "assessment_block": block_name,
            "concept": target,
            "hidden_mastery": int(hidden_mastery(learner.archetype, target, block_type)),
            "archetype_for_evaluation_only": learner.archetype,
        })
    return learner_rows, familiarity_rows, observed_rows, truth_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--learners", type=int, default=50)
    parser.add_argument("--output-dir", type=Path, default=Path("data/synthetic"))
    args = parser.parse_args()
    learners, familiarity, observations, truth = generate(args.learners, args.seed)
    output = args.output_dir
    write_csv(output / "learners.csv", learners, list(learners[0]))
    write_csv(output / "familiarity.csv", familiarity, list(familiarity[0]))
    write_csv(output / "assessments_observed.csv", observations, list(observations[0]))
    write_csv(output / "ground_truth_evaluation_only.csv", truth, list(truth[0]))
    metadata = {
        "seed": args.seed,
        "learner_count": args.learners,
        "question_count": len(observations),
        "note": "ground_truth_evaluation_only.csv must not be supplied to inference",
        "assessment_sizes": {"baseline": 45, "formative": 20, "targeted_retest": 20, "final": 45},
        "archetype_counts": ARCHETYPE_COUNTS,
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {len(learners)} learners and {len(observations)} observed question rows in {output}")


if __name__ == "__main__":
    main()
