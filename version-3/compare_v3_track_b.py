#!/usr/bin/env python3
"""Compare Version 3 and Track B on held-out assessment responses.

The comparison uses the same synthetic observations for both models. Learners are
split before inference. For each held-out learner, every assessment block is
predicted before that block's answers are used, then the block updates the model
for the next block. Resource activity is deliberately disabled in both models so
this experiment focuses on the probabilistic update and prior structure.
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
    MASTERED_RESPONSE_BETA,
    NOT_MASTERED_RESPONSE_BETA,
    posterior_mastery,
    prerequisite_prior,
    profile_concept_prior,
)
from mastery_v3 import (
    KAPPA,
    ROOT_MEAN,
    beta_parameters,
    beta_update,
    logit,
    logistic,
    prerequisite_mean,
    profile_mean,
)

BLOCK_ORDER = {
    "baseline": 0,
    "formative_1": 1,
    "formative_2": 2,
    "formative_3": 3,
    "formative_4": 4,
    "targeted_retest": 5,
    "final": 6,
}


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def group_rows(rows: Iterable[Mapping[str, str]]) -> Dict[Tuple[str, str, str], List[Mapping[str, str]]]:
    grouped: Dict[Tuple[str, str, str], List[Mapping[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["learner_id"], row["assessment_block"], row["concept"])].append(row)
    return grouped


def ordered_blocks(grouped: Mapping[Tuple[str, str, str], List[Mapping[str, str]]], learner_id: str) -> List[str]:
    return sorted(
        {block for current_learner, block, _ in grouped if current_learner == learner_id},
        key=lambda block: BLOCK_ORDER.get(block, 99),
    )


def clip_probability(value: float) -> float:
    return min(max(value, 1e-9), 1.0 - 1e-9)


def metrics(predictions: Iterable[Tuple[float, int]]) -> Dict[str, float]:
    values = list(predictions)
    if not values:
        return {"brier": math.nan, "log_loss": math.nan, "accuracy_at_0_5": math.nan, "n_questions": 0}
    brier = sum((probability - correct) ** 2 for probability, correct in values) / len(values)
    log_loss = sum(
        -(correct * math.log(clip_probability(probability))
          + (1 - correct) * math.log(clip_probability(1.0 - probability)))
        for probability, correct in values
    ) / len(values)
    accuracy = sum((probability >= 0.5) == bool(correct) for probability, correct in values) / len(values)
    return {
        "brier": brier,
        "log_loss": log_loss,
        "accuracy_at_0_5": accuracy,
        "n_questions": len(values),
    }


def evaluate_v3_learner(
    learner_id: str,
    learner: Mapping[str, str],
    familiarity: Mapping[str, str],
    grouped: Mapping[Tuple[str, str, str], List[Mapping[str, str]]],
) -> List[Dict[str, object]]:
    """Predict held-out blocks with Version 3 and then update on each block."""
    previous: Dict[str, Tuple[float, float]] = {}
    output: List[Dict[str, object]] = []
    for block in ordered_blocks(grouped, learner_id):
        current_means: Dict[str, float] = {}
        current_parameters: Dict[str, Tuple[float, float]] = {}
        for concept in CONCEPT_ORDER:
            key = (learner_id, block, concept)
            question_rows = grouped.get(key)
            if not question_rows:
                if concept in previous:
                    current_parameters[concept] = previous[concept]
                    current_means[concept] = previous[concept][0] / sum(previous[concept])
                continue

            if block == "baseline":
                profile_prior, profile_source = profile_mean(learner, familiarity, concept)
                prior_mean, _ = prerequisite_mean(concept, profile_prior, current_means)
                prior_alpha, prior_beta = beta_parameters(prior_mean)
            else:
                prior_alpha, prior_beta = previous.get(concept, beta_parameters(ROOT_MEAN))
                # Resource activity is intentionally ignored in this comparison.
                profile_source = "previous_posterior_no_activity_effect"
                prior_mean = prior_alpha / (prior_alpha + prior_beta)

            for row in question_rows:
                output.append({
                    "model": "version_3",
                    "learner_id": learner_id,
                    "assessment_block": block,
                    "concept": concept,
                    "predicted_probability": prior_mean,
                    "correct": int(row["correct"]),
                    "prior_source": profile_source,
                    "resource_activity_used": 0,
                })

            correct = sum(int(row["correct"]) for row in question_rows)
            total = len(question_rows)
            posterior_alpha, posterior_beta = beta_update(prior_alpha, prior_beta, correct, total)
            current_parameters[concept] = (posterior_alpha, posterior_beta)
            current_means[concept] = posterior_alpha / (posterior_alpha + posterior_beta)
        previous = current_parameters
    return output


def track_b_predictive_probability(prior_mastery: float) -> float:
    mastered_mean = MASTERED_RESPONSE_BETA[0] / sum(MASTERED_RESPONSE_BETA)
    not_mastered_mean = NOT_MASTERED_RESPONSE_BETA[0] / sum(NOT_MASTERED_RESPONSE_BETA)
    return prior_mastery * mastered_mean + (1.0 - prior_mastery) * not_mastered_mean


def evaluate_track_b_learner(
    learner_id: str,
    learner: Mapping[str, str],
    familiarity: Mapping[str, str],
    grouped: Mapping[Tuple[str, str, str], List[Mapping[str, str]]],
) -> List[Dict[str, object]]:
    """Predict held-out blocks with Track B and then update on each block."""
    previous: Dict[str, float] = {}
    output: List[Dict[str, object]] = []
    for block in ordered_blocks(grouped, learner_id):
        current: Dict[str, float] = {}
        for concept in CONCEPT_ORDER:
            key = (learner_id, block, concept)
            question_rows = grouped.get(key)
            if not question_rows:
                if concept in previous:
                    current[concept] = previous[concept]
                continue

            if block == "baseline":
                profile_prior, profile_source = profile_concept_prior(learner, familiarity, concept)
                if profile_prior is None:
                    profile_prior, profile_source = prerequisite_prior(concept, {**previous, **current})
                prior_mastery = profile_prior
            else:
                prior_mastery = previous.get(concept, 0.50)
                profile_source = "previous_block_posterior_no_activity_effect"

            predicted_probability = track_b_predictive_probability(prior_mastery)
            for row in question_rows:
                output.append({
                    "model": "track_b",
                    "learner_id": learner_id,
                    "assessment_block": block,
                    "concept": concept,
                    "predicted_probability": predicted_probability,
                    "correct": int(row["correct"]),
                    "prior_source": profile_source,
                    "resource_activity_used": 0,
                })

            correct = sum(int(row["correct"]) for row in question_rows)
            total = len(question_rows)
            current[concept] = posterior_mastery(prior_mastery, correct, total)
        previous.update(current)
    return output


def compare(
    data_dir: Path,
    seed: int = 123,
    test_fraction: float = 0.20,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    learners = read_csv(data_dir / "learners.csv")
    familiarity_rows = read_csv(data_dir / "familiarity.csv")
    observed = read_csv(data_dir / "assessments_observed.csv")
    learner_by_id = {row["learner_id"]: row for row in learners}
    familiarity_by_id: Dict[str, Dict[str, str]] = defaultdict(dict)
    for row in familiarity_rows:
        familiarity_by_id[row["learner_id"]][row["concept"]] = row["self_reported_familiarity"]

    ids = sorted(learner_by_id)
    test_count = max(1, round(len(ids) * test_fraction))
    test_ids = sorted(random.Random(seed).sample(ids, test_count))
    train_ids = [learner_id for learner_id in ids if learner_id not in test_ids]
    grouped = group_rows(observed)

    predictions: List[Dict[str, object]] = []
    for learner_id in test_ids:
        predictions.extend(evaluate_v3_learner(
            learner_id, learner_by_id[learner_id], familiarity_by_id[learner_id], grouped,
        ))
        predictions.extend(evaluate_track_b_learner(
            learner_id, learner_by_id[learner_id], familiarity_by_id[learner_id], grouped,
        ))

    summary: Dict[str, object] = {
        "seed": seed,
        "test_fraction": test_fraction,
        "train_learner_count": len(train_ids),
        "test_learner_count": len(test_ids),
        "train_learner_ids": ";".join(train_ids),
        "test_learner_ids": ";".join(test_ids),
        "kappa": KAPPA,
        "resource_activity_used": False,
        "assessment_prediction_unit": "question",
        "prediction_protocol": "predict each block before updating from that block",
    }
    for model in ("version_3", "track_b"):
        model_predictions = [
            (float(row["predicted_probability"]), int(row["correct"]))
            for row in predictions if row["model"] == model
        ]
        summary[model] = metrics(model_predictions)
        for block in sorted({str(row["assessment_block"]) for row in predictions}, key=lambda b: BLOCK_ORDER.get(b, 99)):
            block_predictions = [
                (float(row["predicted_probability"]), int(row["correct"]))
                for row in predictions
                if row["model"] == model and row["assessment_block"] == block
            ]
            summary[f"{model}_{block}"] = metrics(block_predictions)
    return predictions, summary


def write_csv(path: Path, rows: List[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        if not rows:
            return
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_summary(path: Path, summary: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("# Version 3 versus Track B response-prediction comparison\n\n")
        handle.write("This experiment uses the same synthetic assessment responses and a learner-level holdout. "
                     "Each assessment block is predicted before its answers update the model. Resource activity "
                     "is disabled for both models.\n\n")
        handle.write("## Protocol\n\n")
        handle.write(f"- Other learners not used in this evaluation: {summary['train_learner_count']}\n")
        handle.write(f"- Learners in held-out split: {summary['test_learner_count']}\n")
        handle.write("- Model settings fitted on the other learners: no\n")
        handle.write(f"- Beta prior concentration for Version 3: kappa = {summary['kappa']}\n")
        handle.write("- Prediction unit: individual assessment question\n")
        handle.write("- Resource activity used: no\n\n")
        handle.write("## Held-out response metrics\n\n")
        handle.write("| Model | Questions | Brier score | Log loss | Accuracy at 0.5 |\n")
        handle.write("|---|---:|---:|---:|---:|\n")
        for model, label in (("version_3", "Version 3"), ("track_b", "Track B")):
            result = summary[model]
            handle.write(
                f"| {label} | {result['n_questions']} | {result['brier']:.6f} | "
                f"{result['log_loss']:.6f} | {result['accuracy_at_0_5']:.6f} |\n"
            )
        handle.write("\n## How to read the scores\n\n")
        handle.write("A Brier score is the average squared difference between a predicted probability and the "
                     "observed answer (0 or 1). Zero is perfect; lower is better. Log loss also scores probabilities "
                     "and penalizes confident wrong predictions more; lower is better. Accuracy at 0.5 is the share "
                     "of answers classified correctly when probabilities of at least 0.5 count as a prediction of "
                     "correct. These metrics score question responses, not mastery estimates.\n\n")
        handle.write("## Limits\n\n")
        handle.write("This is one evaluation split from generated learner data. The generator and models share "
                     "assumptions. The results prove nothing about real learners, mastery or teaching outcomes.\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--test-fraction", type=float, default=0.20)
    parser.add_argument("--predictions-output", type=Path,
                        default=Path("data/synthetic/v3_track_b_response_predictions.csv"))
    parser.add_argument("--summary-output", type=Path,
                        default=Path("docs/version-3-track-b-response-comparison.md"))
    args = parser.parse_args()
    predictions, summary = compare(args.data_dir, args.seed, args.test_fraction)
    write_csv(args.predictions_output, predictions)
    write_summary(args.summary_output, summary)
    for model in ("version_3", "track_b"):
        result = summary[model]
        print(
            f"{model}: n={result['n_questions']} brier={result['brier']:.6f} "
            f"log_loss={result['log_loss']:.6f} accuracy={result['accuracy_at_0_5']:.6f}"
        )
    print(f"Wrote predictions to {args.predictions_output}")
    print(f"Wrote summary to {args.summary_output}")


if __name__ == "__main__":
    main()
