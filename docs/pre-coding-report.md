# Pre-Coding Report: Bayesian Learning-Gap and Exam-Readiness Tutor

**Project stage:** Design before implementation  
**Domain:** Basic arithmetic and prerequisite-aware learning  
**Purpose:** Define the project, mathematics, Bayesian-network architecture, synthetic data plan, and MVP boundaries before coding.

## 1. Project summary

This project is a prototype of a smart tutor that estimates a learner's concept-level mastery from assessment evidence and learner information. It identifies likely learning gaps, accounts for prerequisite relationships, estimates readiness for a major examination, and recommends a next action such as reviewing a mapped lecture or repeating an assessment.

The system is intentionally being tested first with basic arithmetic. The arithmetic course is a controlled domain with a known concept map, including number sense, place value, operations, fractions, decimals, division, exponents, and simple cubed-volume applications. The mathematical topic is primary-level or foundational rather than university-level; learners may nevertheless be adults, university students, or master's students with very different backgrounds.

The central research problem is:

> Can a probabilistic learner model infer hidden, concept-level mastery from observed assessment results and learner information, then use those estimates to identify learning gaps and estimate exam readiness?

Mastery is not directly observed. Assessment answers, learner background, concept familiarity, and learning activity are observed or potentially observed. The model must infer mastery from that evidence.

## 2. MVP scope

The MVP will use **event-indexed evidence blocks**, not chronological time-series analysis. The index `t` identifies a stage of evidence rather than elapsed clock time:

- `t = 0`: learner profile and comprehensive baseline assessment;
- `t = 1, 2, ...`: formative assessments or targeted retests;
- final block: a comprehensive parallel assessment for readiness.

The MVP does not need to model continuous forgetting, exact hours between events, or a full dynamic Bayesian network. A later assessment can update the current belief about mastery, but the first implementation can treat each assessment block as a discrete update.

The MVP should:

1. Preserve the current arithmetic concept map and prerequisite logic.
2. Represent learner background and concept-specific familiarity.
3. Generate realistic synthetic learners and assessment trajectories.
4. Use a 40–50 question baseline covering the course concepts.
5. Use approximately 20 questions for ordinary formative assessments and targeted retests.
6. Infer a mastery probability for each concept.
7. Identify likely prerequisite gaps rather than treating every failed advanced test as an isolated problem.
8. Recommend a retest when later evidence suggests that an earlier failed prerequisite may have improved.
9. Estimate readiness for a major examination.
10. Use an LLM to explain structured model outputs in learner-facing language.

RAG is optional. If the LMS already maps concepts to lectures and resources, deterministic concept-to-resource mappings are sufficient for the MVP.

## 3. Variables in the model

For learner `i`, concept `c`, and evidence block `t`, define:

### 3.1 Observed learner information

Let `X_i` contain information such as:

- age band or education stage;
- previous mathematics exposure;
- self-reported familiarity with each concept;
- related background such as programming experience;
- learner goal or course context.

These variables are not the learner's mastery. They provide information for setting an initial belief.

### 3.2 Latent mastery

Let:

\[
K_{i,c,t} \in \{0,1\}
\]

where `1` means that learner `i` has sufficient mastery of concept `c` at evidence block `t`, and `0` means that mastery has not been established.

This is the hidden state that the model estimates. In synthetic data, a hidden mastery value may be generated for evaluation, but it must not be supplied to the estimator.

### 3.3 Assessment observations

For question `q`, let:

\[
Y_{i,q,t} \in \{0,1\}
\]

where `1` represents a correct response and `0` an incorrect response.

For a concept-level assessment score:

\[
X_{i,c,t} = \sum_{q \in Q_{c,t}}Y_{i,q,t}
\]

where `Q_{c,t}` is the set of questions assessing concept `c` in block `t`.

### 3.4 Learning activity

A video view or resource review may be represented as an observed binary variable:

\[
S_{i,r,t} \in \{0,1\}
\]

where `1` means that the learner watched or reviewed resource `r` during block `t`.

For the MVP, learning activity should initially be treated as evidence or an intervention flag, not as proof that mastery increased. Its effect can be simulated under an explicit assumption and tested later.

## 4. Bayesian-network structure

A useful MVP graph is:

```text
Learner profile X_i ───────────────┐
                                   ▼
                         Initial mastery K_i,c,0
                                   ▲
Prerequisite mastery ──────────────┘
                                   │
Learning activity S_i,r,t ─────────┤
                                   ▼
                         Current mastery K_i,c,t
                                   │
Question and assessment features ──┤
                                   ▼
                       Observed response Y_i,q,t
```

At the concept level, the important dependencies are:

\[
X_i,\; \text{prerequisite mastery}
\longrightarrow K_{i,c,0}
\longrightarrow Y_{i,q,0}
\]

and for later evidence blocks:

\[
K_{i,c,t-1},\; S_{i,r,t},\; \text{prerequisite evidence}
\longrightarrow K_{i,c,t}
\longrightarrow Y_{i,q,t}
\]

The MVP may simplify the transition component by carrying the previous posterior forward as the next prior and using learning activity only through a documented update or simulated intervention effect.

The Prolog concept graph remains useful for the symbolic portion:

- concepts and prerequisite relationships;
- ancestor and upstream-gap calculation;
- learning-path generation;
- action rules;
- validation of the curriculum graph.

The Bayesian layer estimates probabilities; Prolog supplies structural and policy logic.

## 5. Priors and the Beta distribution

There is currently no collected empirical data. Therefore, the project must clearly distinguish two things:

1. **Model priors:** assumptions used by the inference model before observing a learner's assessment evidence.
2. **Synthetic-data generation distributions:** assumptions used to fabricate realistic test data for development and evaluation.

These are related but not identical.

### 5.1 Beta prior for a binary probability

For an unknown probability parameter `theta`:

\[
\theta \sim \operatorname{Beta}(\alpha,\beta)
\]

The Beta density is defined on `[0,1]`. It is appropriate for probabilities such as:

\[
P(\text{correct}\mid\text{mastered})
\]

or:

\[
P(K_{c}=1)
\]

For a first neutral prior:

\[
\theta \sim \operatorname{Beta}(1,1)
\]

This is the uniform distribution over `[0,1]`, with mean `0.5`. It is a proper prior and is suitable as a transparent starting point when there is genuinely no prior information.

`Beta(0,1)` is not a proper probability distribution and should not be used as the MVP prior. A normal distribution is also not directly suitable for a probability because it ranges over negative and positive infinity. Normal priors may be suitable for logistic-regression coefficients, not for the probability itself.

### 5.2 Beta-Bernoulli updating

If a probability parameter has a Beta prior and we observe `x` successes in `n` Bernoulli trials:

\[
\theta \sim \operatorname{Beta}(\alpha,\beta)
\]

\[
X\mid\theta \sim \operatorname{Binomial}(n,\theta)
\]

then:

\[
\theta\mid X=x \sim \operatorname{Beta}(\alpha+x,\beta+n-x)
\]

This conjugacy is useful for learning the accuracy of a response process or a population-level rate. However, an individual learner's mastery is still a binary latent variable:

\[
K_{i,c}\sim\operatorname{Bernoulli}(\theta_c)
\]

The Beta distribution describes uncertainty about the probability parameter; it does not replace the learner's Bernoulli mastery state.

## 6. Assessment likelihood

The simplest assessment model has two response probabilities:

\[
P(Y=1\mid K=1)=\theta_M
\]

\[
P(Y=1\mid K=0)=\theta_{\neg M}
\]

The MVP now represents these response probabilities with weakly informative conditional Beta priors. Their means encode the transparent initial assumptions while retaining uncertainty:

\[
\theta_M \sim \operatorname{Beta}(8,2)
\]

\[
\theta_{\neg M} \sim \operatorname{Beta}(9,11)
\]

The prior means are 0.80 and 0.45. These are explicit calibration assumptions, not learned facts. With an observed score of `x` correct out of `n`, the model uses the corresponding Beta-binomial marginal likelihood under each state and then applies Bayes' rule to the latent mastery probability. A neutral `Beta(1,1)` remains appropriate for an unconditioned response probability when no information is available, but identical `Beta(1,1)` priors for both conditional states would not distinguish mastery from non-mastery.

A richer model can include question category and difficulty:

\[
\operatorname{logit}P(Y_{i,q,t}=1)
=
\beta_0 + \beta_KK_{i,c,t} + \beta_DD_q + \beta_C C_q + \beta_A A_t
\]

where:

- `D_q` is question difficulty;
- `C_q` is question category, such as procedural or transfer;
- `A_t` is assessment type.

The coefficients can have normal or Student-t priors because logistic coefficients range over the real line. Beta priors are not required for these coefficients.

For the MVP, begin with the transparent two-state likelihood and add categories only when the synthetic data and evaluation require them.

## 7. Baseline assessment and the role of the prior

The learner profile produces an initial prior belief:

\[
P(K_{i,c,0}=1\mid X_i)
\]

The 40–50 question baseline then provides the first major evidence block. After observing the baseline results:

\[
P(K_{i,c,0}=1\mid X_i, Y_{i,\cdot,0})
\]

becomes the learner-specific posterior estimate.

That posterior can be carried forward as the prior for the next assessment block:

\[
P(K_{i,c,1}=1) ←
P(K_{i,c,0}=1\mid X_i,Y_{i,\cdot,0})
\]

Therefore, the baseline is not technically the prior. It is evidence that transforms a profile-based prior into an initial learner-specific posterior. In practical system language, it establishes the learner's starting mastery estimate.

The total baseline score is useful for reporting, but inference should be concept-level. A learner who scores 35/50 may be strong in addition and subtraction but weak in fractions and division. The model should preserve that structure rather than using only the total score.

A correct baseline answer is evidence for mastery, not proof of mastery. It could reflect mastery, memorization, an easy question, or guessing. An incorrect answer could reflect a gap, carelessness, wording, or test anxiety. The likelihood model represents this uncertainty.

The final assessment should be a **parallel form**: the same concepts, similar difficulty and category balance, but different question IDs, wording, and numerical values. This reduces direct memorization.

## 8. Synthetic assessment design

The synthetic environment should generate data through an explicit simulator rather than assigning arbitrary scores after recommendations.

Recommended assessment structure:

| Assessment block | Purpose | Approximate size |
|---|---|---:|
| Baseline | All course concepts; establishes starting evidence | 40–50 questions |
| Formative assessments | Focused concept groups | 20 questions each |
| Targeted retest | Reassess a suspected or previously failed concept | 20 questions |
| Final parallel assessment | Same blueprint as baseline, new items | 40–50 questions |

Each record should retain enough structure for inference and evaluation:

```text
learner_id
assessment_id
assessment_block
assessment_type
concept
question_id
question_category
difficulty
correct
attempt_number
prior_attempt_id
resource_activity
```

The simulator can use a learner-specific response probability:

\[
p_{i,c,t}\sim\operatorname{Beta}(\alpha_{i,c,t},\beta_{i,c,t})
\]

followed by:

\[
X_{i,c,t}\sim\operatorname{Binomial}(n_{c,t},p_{i,c,t})
\]

This Beta-binomial approach creates realistic variation: a strong learner can occasionally miss questions, and an average learner can sometimes perform unusually well.

## 9. Score-band-driven synthetic data

The first synthetic cohort contains 50 learners with varied observable backgrounds, but no assigned archetype label. The learner's score band is derived from observed performance and is not supplied as an explanatory learner category to the inference model.

The current score bands are:

| Score band | Score range | Interpretation |
|---|---:|---|
| `very_low` | 0–<30% | substantial evidence of a current gap |
| `developing` | 30–<50% | weak or emerging performance |
| `progressing` | 50–<70% | partial performance; further evidence needed |
| `ready` | 70–<80% | generally ready for the assessed material |
| `strong` | 80%+ | strong current performance |

The simulator first generates learner profiles and question-level baseline responses. It then derives the baseline band from the observed baseline score. That band influences later simulated response probabilities and learning-response assumptions. Thus, a learner can begin in a low band and later move into a higher band, or remain average, without being assigned a fixed persona in advance.

The population should include primary, secondary, undergraduate, postgraduate, and adult learners with varied mathematics exposure. Higher education status is background information, not a guarantee of arithmetic mastery. Programming exposure can be retained as a covariate, but it must not determine arithmetic mastery.

### Score-dependent retesting scenario

A critical test case is:

```text
Baseline multiplication:       7/20
Formative multiplication:      8/20
Advanced division assessment:  16/20
Suggested action:              retake multiplication
Multiplication retest:         16/20
```

The strong division result is indirect evidence that multiplication may have improved, but it should not automatically overwrite the earlier result. The score-band policy can recommend a targeted multiplication retest, and that retest supplies direct evidence for the next Bayesian update.

## 10. Readiness estimation

Define a readiness variable:

\[
R_i\in\{0,1\}
\]

where `R_i = 1` represents readiness for the defined major exam.

For a simple MVP, readiness can depend on the posterior mastery of the concepts required by the exam. Under an independence approximation:

\[
P(R_i=1\mid E)
\approx
\prod_{c\in C_{exam}}P(K_{i,c}=1\mid E)
\]

where `E` is all observed evidence so far.

This is easy to explain, but may be too conservative when many concepts are multiplied together. The system should therefore report both:

- an overall readiness estimate; and
- the critical unresolved concept gaps.

A later readiness model could use a logistic function:

\[
\operatorname{logit}P(R_i=1)
=
\gamma_0 + \sum_c\gamma_cP(K_{i,c}=1)
+\gamma_s\text{recent score}
+\gamma_g\text{gap count}
\]

For the MVP, the independent-product estimate plus transparent gap reporting is sufficient.

## 11. Tutor decision and LLM interpretability

The Bayesian model should produce structured outputs. The decision layer should use those outputs to select an action:

- continue to the next concept;
- review a mapped lecture or resource;
- take a targeted assessment;
- retake a failed prerequisite assessment;
- take the final readiness assessment.

The LLM should explain those structured results. It should not independently invent mastery probabilities or replace the Bayesian inference layer.

Example structured output:

```json
{
  "concept": "multiplication",
  "posterior_mastery": 0.38,
  "confidence_label": "potential_gap",
  "evidence": {"correct": 8, "total": 20},
  "prerequisite_context": {"addition_posterior": 0.81},
  "recommended_action": "targeted_reassessment",
  "mapped_resource": "Multiplication lecture"
}
```

Possible learner-facing interpretation:

> Your current evidence suggests that multiplication may still be a gap. You answered 8 of 20 questions correctly, while your estimated addition mastery is stronger. Review the mapped multiplication lecture and then take the targeted reassessment. The reassessment will help update the estimate rather than treating the first result as permanent.

RAG is optional because an LMS can already map concepts to lectures. RAG may become useful later for searching unstructured notes, transcripts, or external explanations, but it is not necessary for the core research contribution.

## 12. Recommended technology stack

A hybrid stack is the most practical choice:

### SWI-Prolog or Logtalk

Use Prolog for:

- concept inventory;
- prerequisite relations;
- ancestor and upstream-gap queries;
- curriculum path generation;
- deterministic action policies;
- graph validation.

Logtalk could improve organization through objects and protocols, but it does not automatically provide Beta inference, logistic regression, posterior sampling, or model evaluation. It is suitable for the symbolic curriculum layer, not necessarily the entire probabilistic engine.

### Python

Use Python for:

- synthetic learner generation;
- Beta-binomial assessment simulation;
- Bayesian updating and posterior calculations;
- readiness metrics;
- plots and evaluation;
- comparing alternative priors and likelihoods.

A transparent initial Python stack could be:

```text
Python
├── NumPy
├── pandas
├── SciPy
└── matplotlib
```

A probabilistic programming framework such as PyMC can be added if latent-variable inference, hierarchical priors, or logistic models become necessary.

### Interface between layers

Use JSON or CSV between the Prolog and Python components:

```text
Prolog / Logtalk concept and policy layer
                 │
                 ▼
Python synthetic-data and Bayesian-inference layer
                 │
                 ▼
Structured posterior and recommendation output
                 │
                 ▼
LLM explanation layer
```

## 13. Evaluation plan

Because there is no real learner dataset yet, evaluation must use synthetic ground truth carefully.

The simulator may generate hidden mastery states and response outcomes. The inference model must only receive the observations that would be available in the real system:

- learner profile;
- assessment responses and scores;
- assessment block and concept mappings;
- learning-activity flags;
- resource or lecture interactions, if included.

Hidden mastery is retained only for evaluating whether the model recovers the simulated state.

Initial metrics may include:

- concept-level classification accuracy at a chosen threshold;
- Brier score for probabilistic mastery estimates;
- calibration plots;
- precision and recall for detecting simulated gaps;
- readiness classification accuracy;
- retest recommendation quality;
- whether a later retest appropriately changes the posterior.

Synthetic performance must not be presented as real-world predictive validity. It only demonstrates behavior under the chosen simulator assumptions.

## 14. Decisions to lock before coding

The following decisions should be documented before implementation:

1. Use `Beta(1,1)` as the neutral starting prior where no prior information is available.
2. Keep mastery as a latent Bernoulli variable, not a Beta variable.
3. Use event-indexed assessment blocks rather than continuous time.
4. Treat the baseline as the first evidence block that produces a learner-specific posterior.
5. Carry that posterior forward as the next-stage prior.
6. Use concept-level baseline scores, not only the total baseline score.
7. Generate ordinary tests with approximately 20 questions and baseline/final tests with 40–50 questions.
8. Use parallel, non-identical baseline and final question forms.
9. Include late bloomers, high performers, average learners, struggling learners, uneven learners, and inconsistent learners.
10. Keep synthetic generation assumptions separate from inference priors.
11. Use Prolog for concept and curriculum logic.
12. Use Python for synthetic data and probabilistic computation.
13. Use the LLM only for interpretability and learner-facing explanations.
14. Keep RAG optional because LMS resource mappings are sufficient for the MVP.

## 15. Proposed one-sentence project definition

> This project develops an event-indexed Bayesian learner model that infers concept-level mastery and exam readiness from learner background information and staged assessment evidence, identifies probable prerequisite gaps, and uses an LLM to explain transparent, resource-linked recommendations.
