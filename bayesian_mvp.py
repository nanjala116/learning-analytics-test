#!/usr/bin/env python3
"""Transparent first-pass Bayesian updater for the synthetic MVP.

This is intentionally a Beta-Bernoulli evidence model, not the final latent
mastery network. It estimates a concept's current correct-response probability
from the observed question evidence and keeps the hidden ground truth separate.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from synthetic_mvp import score_band

PRIOR_ALPHA = 1.0
PRIOR_BETA = 1.0


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def posterior_mean(alpha: float, beta: float, correct: int, total: int) -> float:
    if correct < 0 or total < 0 or correct > total:
        raise ValueError("correct/total must satisfy 0 <= correct <= total")
    return (alpha + correct) / (alpha + beta + total)


def classify(probability: float) -> str:
    if probability >= 0.80:
        return "high_confidence"
    if probability >= 0.50:
        return "uncertain"
    return "potential_gap"


def aggregate_by_block(rows: Iterable[Dict[str, str]]) -> Dict[Tuple[str, str, str], Tuple[int, int]]:
    totals: Dict[Tuple[str, str, str], List[int]] = defaultdict(lambda: [0, 0])
    for row in rows:
        key = (row["learner_id"], row["assessment_block"], row["concept"])
        totals[key][0] += int(row["correct"])
        totals[key][1] += 1
    return {key: (value[0], value[1]) for key, value in totals.items()}


def sequential_posteriors(rows: List[Dict[str, str]]) -> List[Dict[str, object]]:
    blocks = {row["assessment_block"] for row in rows}
    order = {"baseline": 0, "formative_1": 1, "formative_2": 2,
             "formative_3": 3, "formative_4": 4, "targeted_retest": 5, "final": 6}
    aggregate = aggregate_by_block(rows)
    state: Dict[Tuple[str, str], Tuple[float, float]] = {}
    output: List[Dict[str, object]] = []
    for learner_id, block, concept in sorted(
        aggregate, key=lambda key: (key[0], order.get(key[1], 99), key[2])
    ):
        correct, total = aggregate[(learner_id, block, concept)]
        alpha, beta = state.get((learner_id, concept), (PRIOR_ALPHA, PRIOR_BETA))
        prior_mean = alpha / (alpha + beta)
        posterior = posterior_mean(alpha, beta, correct, total)
        state[(learner_id, concept)] = (alpha + correct, beta + total - correct)
        output.append({
            "learner_id": learner_id,
            "assessment_block": block,
            "concept": concept,
            "correct": correct,
            "total": total,
            "score_band": score_band(correct, total),
            "prior_alpha": round(alpha, 6),
            "prior_beta": round(beta, 6),
            "prior_mean": round(prior_mean, 6),
            "posterior_alpha": round(alpha + correct, 6),
            "posterior_beta": round(beta + total - correct, 6),
            "posterior_mean": round(posterior, 6),
            "confidence_label": classify(posterior),
            "prior_source": "neutral_beta_1_1_then_previous_evidence",
        })
    return output


def recommend_retests(posteriors: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """Suggest direct prerequisite retests after a strong advanced result."""
    latest: Dict[Tuple[str, str], Dict[str, object]] = {}
    for row in posteriors:
        latest[(str(row["learner_id"]), str(row["concept"]))] = row
    recommendations = []
    prerequisite_pairs = {
        "multiplication": "division",
        "fractions": "division",
        "decimals": "division",
        "exponents": "logarithms",
    }
    for (learner_id, prerequisite), weak in sorted(latest.items()):
        advanced = prerequisite_pairs.get(prerequisite)
        if not advanced:
            continue
        advanced_row = latest.get((learner_id, advanced))
        if not advanced_row:
            continue
        if float(weak["posterior_mean"]) < 0.50 and float(advanced_row["posterior_mean"]) >= 0.80:
            recommendations.append({
                "learner_id": learner_id,
                "concept_to_retest": prerequisite,
                "evidence_concept": advanced,
                "reason": "advanced concept is strong while prerequisite remains below 0.50",
            })
    return recommendations


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/synthetic/assessments_observed.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/synthetic/mastery_posteriors.csv"))
    parser.add_argument("--recommendations", type=Path, default=Path("data/synthetic/retest_recommendations.csv"))
    args = parser.parse_args()
    rows = read_csv(args.input)
    posteriors = sequential_posteriors(rows)
    recommendations = recommend_retests(posteriors)
    write_csv(args.output, posteriors)
    write_csv(args.recommendations, recommendations)
    print(f"Wrote {len(posteriors)} sequential posterior rows and {len(recommendations)} retest recommendations")


if __name__ == "__main__":
    main()
