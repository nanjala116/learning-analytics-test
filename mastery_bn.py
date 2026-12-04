#!/usr/bin/env python3
"""Track B: explainable concept-mastery Bayesian network.

This module intentionally sits beside bayesian_mvp.py. The original module is a
Beta-Bernoulli response-probability baseline. This module estimates latent
mastery using profile/prerequisite priors and Beta-binomial response models
conditional on the latent mastery state.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

from synthetic_mvp import CONCEPTS, PREREQUISITES, score_band

ROOT_MASTERY_PRIOR = 0.50
MASTERY_IF_ALL_PREREQUISITES_KNOWN = 0.82
MASTERY_IF_SOME_PREREQUISITE_MISSING = 0.12
# Weakly informative calibration priors. Their means encode the transparent
# MVP assumption that mastery makes a correct response more likely, while the
# Beta distributions retain uncertainty about those response rates.
MASTERED_RESPONSE_BETA = (8.0, 2.0)       # prior mean 0.80
NOT_MASTERED_RESPONSE_BETA = (9.0, 11.0)  # prior mean 0.45
FAMILIARITY_PRIORS = {
    "unfamiliar": 0.15,
    "vaguely_familiar": 0.35,
    "familiar": 0.60,
    "confident": 0.80,
}
EDUCATION_PRIORS = {
    # These keys match synthetic_mvp.EDUCATION_STAGES exactly.
    ("primary", "addition"): 0.65,
    ("lower_secondary", "addition"): 0.75,
    ("upper_secondary", "addition"): 0.82,
    ("undergraduate", "addition"): 0.88,
    ("postgraduate", "addition"): 0.90,
    ("adult_continuing_education", "addition"): 0.78,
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
# A stable topological order matching the course graph.
CONCEPT_ORDER = [
    "counting_and_number_sense", "place_value", "number_types", "addition",
    "fractions", "subtraction", "decimals", "multiplication", "division",
    "exponents", "logarithms", "operation_properties",
]


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def profile_concept_prior(learner: Mapping[str, str], familiarity: Mapping[str, str], concept: str) -> Tuple[float | None, str]:
    familiarity_prior = FAMILIARITY_PRIORS.get(familiarity.get(concept, ""))
    education_prior = EDUCATION_PRIORS.get((learner.get("education_stage", ""), concept))
    if familiarity_prior is not None:
        return familiarity_prior, "concept_familiarity"
    if education_prior is not None:
        return education_prior, "education_history"
    return None, "none"


def prerequisite_prior(concept: str, previous: Mapping[str, float]) -> Tuple[float, str]:
    parents = PREREQUISITES.get(concept, [])
    if not parents:
        return ROOT_MASTERY_PRIOR, "neutral_root_prior"
    known = [previous[parent] for parent in parents if parent in previous]
    if len(known) != len(parents):
        return ROOT_MASTERY_PRIOR, "neutral_root_prior_missing_parent_evidence"
    probability_all_known = math.prod(known)
    prior = (
        MASTERY_IF_ALL_PREREQUISITES_KNOWN * probability_all_known
        + MASTERY_IF_SOME_PREREQUISITE_MISSING * (1.0 - probability_all_known)
    )
    return prior, "prerequisite_independence_approximation"


def beta_binomial_log_marginal_likelihood(correct: int, total: int, alpha: float, beta: float) -> float:
    """Return log P(x correct out of n | Beta(alpha, beta) response rate)."""
    if total < 0 or correct < 0 or correct > total or alpha <= 0 or beta <= 0:
        raise ValueError("invalid score or Beta parameters")
    return (
        math.lgamma(total + 1) - math.lgamma(correct + 1) - math.lgamma(total - correct + 1)
        + math.lgamma(alpha + correct) + math.lgamma(beta + total - correct)
        - math.lgamma(alpha + beta + total)
        - math.lgamma(alpha) - math.lgamma(beta) + math.lgamma(alpha + beta)
    )


def posterior_mastery(prior: float, correct: int, total: int) -> float:
    """Infer P(mastered) using Beta-binomial marginal likelihoods."""
    if not 0.0 <= prior <= 1.0 or total < 0 or correct < 0 or correct > total:
        raise ValueError("invalid prior or score")
    if total == 0:
        return prior
    if prior == 0.0 or prior == 1.0:
        return prior
    log_mastered = math.log(prior) + beta_binomial_log_marginal_likelihood(
        correct, total, *MASTERED_RESPONSE_BETA
    )
    log_not_mastered = math.log1p(-prior) + beta_binomial_log_marginal_likelihood(
        correct, total, *NOT_MASTERED_RESPONSE_BETA
    )
    scale = max(log_mastered, log_not_mastered)
    numerator = math.exp(log_mastered - scale)
    denominator = numerator + math.exp(log_not_mastered - scale)
    return numerator / denominator


def confidence_label(probability: float) -> str:
    if probability >= 0.80:
        return "high_confidence"
    if probability >= 0.50:
        return "uncertain"
    return "potential_gap"


def aggregate_by_block(rows: Iterable[Mapping[str, str]]) -> Dict[Tuple[str, str, str], Tuple[int, int]]:
    totals: Dict[Tuple[str, str, str], List[int]] = defaultdict(lambda: [0, 0])
    for row in rows:
        key = (row["learner_id"], row["assessment_block"], row["concept"])
        totals[key][0] += int(row["correct"])
        totals[key][1] += 1
    return {key: (value[0], value[1]) for key, value in totals.items()}


def action_options(correct: int, total: int) -> Tuple[str, List[str]]:
    band = score_band(correct, total)
    if band == "strong":
        return band, ["continue", "optional_extension"]
    if band == "ready":
        return band, ["practice", "view_summary", "retake_test"]
    if band == "progressing":
        return band, ["practice", "view_summary", "retake_test"]
    if band == "developing":
        return band, ["view_summary", "review_course"]
    return band, ["review_course", "view_summary"]


def ancestors(concept: str) -> List[str]:
    found: set[str] = set()

    def visit(node: str) -> None:
        for parent in PREREQUISITES.get(node, []):
            if parent not in found:
                found.add(parent)
                visit(parent)

    visit(concept)
    return sorted(found)


def sequential_mastery_posteriors(
    rows: List[Mapping[str, str]],
    learners: List[Mapping[str, str]],
    familiarity_rows: List[Mapping[str, str]],
) -> List[Dict[str, object]]:
    aggregate = aggregate_by_block(rows)
    learner_by_id = {row["learner_id"]: row for row in learners}
    familiarity_by_id: Dict[str, Dict[str, str]] = defaultdict(dict)
    for row in familiarity_rows:
        familiarity_by_id[row["learner_id"]][row["concept"]] = row["self_reported_familiarity"]
    blocks_by_learner: Dict[str, List[str]] = defaultdict(list)
    for learner_id, block, _ in aggregate:
        if block not in blocks_by_learner[learner_id]:
            blocks_by_learner[learner_id].append(block)
    output: List[Dict[str, object]] = []
    for learner_id in sorted(blocks_by_learner):
        previous: Dict[str, float] = {}
        for block in sorted(blocks_by_learner[learner_id], key=lambda b: BLOCK_ORDER.get(b, 99)):
            block_rows = {
                concept: aggregate[(learner_id, block, concept)]
                for learner_key, current_block, concept in aggregate
                if learner_key == learner_id and current_block == block
            }
            profile = familiarity_by_id[learner_id]
            learner = learner_by_id[learner_id]
            current: Dict[str, float] = {}
            for concept in CONCEPT_ORDER:
                if concept not in block_rows:
                    if concept in previous:
                        current[concept] = previous[concept]
                    continue
                correct, total = block_rows[concept]
                if block == "baseline":
                    profile_prior, source = profile_concept_prior(learner, profile, concept)
                    if profile_prior is None:
                        profile_prior, source = prerequisite_prior(concept, {**previous, **current})
                else:
                    profile_prior, source = previous.get(concept, ROOT_MASTERY_PRIOR), "previous_block_posterior"
                posterior = posterior_mastery(profile_prior, correct, total)
                band, actions = action_options(correct, total)
                current[concept] = posterior
                output.append({
                    "learner_id": learner_id,
                    "assessment_block": block,
                    "concept": concept,
                    "correct": correct,
                    "total": total,
                    "score_band": band,
                    "available_actions": ";".join(actions),
                    "prior_mastery": round(profile_prior, 6),
                    "posterior_mastery": round(posterior, 6),
                    "confidence_label": confidence_label(posterior),
                    "prior_source": source,
                    "mastered_response_prior_mean": round(MASTERED_RESPONSE_BETA[0] / sum(MASTERED_RESPONSE_BETA), 6),
                    "not_mastered_response_prior_mean": round(NOT_MASTERED_RESPONSE_BETA[0] / sum(NOT_MASTERED_RESPONSE_BETA), 6),
                    "prerequisite_gap_flag": False,
                    "prerequisite_gap_evidence": "",
                })
            previous.update(current)
    annotate_prerequisite_gap_actions(output)
    return output


def annotate_prerequisite_gap_actions(posteriors: List[Dict[str, object]]) -> None:
    """Add actionable flags to weak prerequisites exposed by strong concepts."""
    by_stage: Dict[Tuple[str, str], Dict[str, Dict[str, object]]] = defaultdict(dict)
    for row in posteriors:
        by_stage[(str(row["learner_id"]), str(row["assessment_block"]))][str(row["concept"])] = row
    for stage in by_stage.values():
        for advanced, advanced_row in stage.items():
            if float(advanced_row["posterior_mastery"]) < 0.80:
                continue
            for prerequisite in ancestors(advanced):
                weak = stage.get(prerequisite)
                if weak is None or float(weak["posterior_mastery"]) >= 0.50:
                    continue
                actions = str(weak["available_actions"]).split(";")
                if "retake_test" not in actions:
                    actions.append("retake_test")
                weak["available_actions"] = ";".join(dict.fromkeys(actions))
                weak["prerequisite_gap_flag"] = True
                evidence = [item for item in str(weak["prerequisite_gap_evidence"]).split(";") if item]
                if advanced not in evidence:
                    evidence.append(advanced)
                weak["prerequisite_gap_evidence"] = ";".join(evidence)


def recommend_retests_from_graph(posteriors: List[Mapping[str, object]]) -> List[Dict[str, object]]:
    """Recommend direct retests at the block where evidence first supports one."""
    by_stage: Dict[Tuple[str, str], Dict[str, Mapping[str, object]]] = defaultdict(dict)
    for row in posteriors:
        by_stage[(str(row["learner_id"]), str(row["assessment_block"]))][str(row["concept"])] = row
    results: List[Dict[str, object]] = []
    for (learner_id, block), stage in sorted(by_stage.items(), key=lambda item: (item[0][0], BLOCK_ORDER.get(item[0][1], 99))):
        for advanced, advanced_row in stage.items():
            advanced_posterior = float(advanced_row["posterior_mastery"])
            if advanced_posterior < 0.80:
                continue
            for prerequisite in ancestors(advanced):
                weak = stage.get(prerequisite)
                if weak and float(weak["posterior_mastery"]) < 0.50:
                    results.append({
                        "learner_id": learner_id,
                        "trigger_block": block,
                        "concept_to_retest": prerequisite,
                        "evidence_concept": advanced,
                        "reason": "advanced mastery evidence is strong while a graph ancestor remains below 0.50",
                    })
    unique = {(r["learner_id"], r["trigger_block"], r["concept_to_retest"]): r for r in results}
    return list(unique.values())


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("learner_id,trigger_block,concept_to_retest,evidence_concept,reason\n", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/synthetic"))
    args = parser.parse_args()
    rows = read_csv(args.data_dir / "assessments_observed.csv")
    learners = read_csv(args.data_dir / "learners.csv")
    familiarity = read_csv(args.data_dir / "familiarity.csv")
    posteriors = sequential_mastery_posteriors(rows, learners, familiarity)
    recommendations = recommend_retests_from_graph(posteriors)
    write_csv(args.data_dir / "mastery_bn_posteriors.csv", posteriors)
    write_csv(args.data_dir / "mastery_bn_retest_recommendations.csv", recommendations)
    print(f"Wrote {len(posteriors)} mastery posterior rows and {len(recommendations)} graph-driven retest recommendations")


if __name__ == "__main__":
    main()
