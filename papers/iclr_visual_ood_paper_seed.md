# ICLR Paper Seed: LeWorldModel Under Visual OOD Distractors

## What the current evidence supports

Your current results support a solid **visual OOD robustness and failure analysis** paper more naturally than a pure "slow features theory" paper.

The clearest empirical pattern from the repo today is:

| Environment | Baseline | Distractor x5 | Distractor x20 | Distractor x30 | Moving x20@3 |
|---|---:|---:|---:|---:|---:|
| TwoRoom | 86 | 86 | 86 | 84 | 86 |
| PushT | 96 | 98 | 90 | 84 | - |
| Reacher | 82 | 78 | 72 | 56 | - |

These numbers are already enough for a meaningful observation:

1. The same world-model planner can be nearly invariant in one environment and strongly fragile in another, even when the perturbation is purely visual and does not change physics.
2. Fragility grows with distractor size, but the effect is strongly task-dependent.
3. Reacher appears to be the most sensitive regime, while TwoRoom is almost unaffected.

That is a credible paper starting point.

## What is novel enough if framed carefully

The strongest novelty is probably **not**:

- "LeWM fails under visual OOD."
- "Slow features exist."

Those are too broad unless you formalize them much more deeply.

The strongest novelty is more likely one of these:

### Option A: Benchmark + diagnosis

**Claim:** compact latent world models can show task-dependent brittleness to non-causal visual distractors, and that brittleness is visible in closed-loop planning even when the environment dynamics are unchanged.

Why this works:

- Your perturbation is minimal and controlled.
- The same planner and checkpoint family are evaluated across multiple tasks.
- The perturbation is explicitly non-interactive and visual-only.
- The effect is heterogeneous across tasks, which makes the result more interesting than a simple average drop.

### Option B: Benchmark + diagnosis + mitigation

This is the more promising paper direction if you can validate it cleanly.

From the repo logs, Reacher already shows:

| Setting | Size 20 | Size 30 |
|---|---:|---:|
| No focal preprocessing | 72 | 56 |
| `focal_color` | 84 | 82 |
| `focal_oracle` | 80 | 80 |
| `focal_salient` | 44 | 42 |
| `focal_focal` | - | 44 |

This is much stronger than a pure failure story. It suggests:

1. Some preprocessing or attention-selection strategies recover performance.
2. Not all saliency-style fixes help.
3. The failure is structured enough that targeted filtering helps, while generic saliency may even hurt.

That is much closer to an ICLR-style contribution:

- a controlled perturbation benchmark,
- a mechanistic diagnosis hypothesis,
- and a comparative mitigation study.

## How to handle the "slow features" idea

Right now, "slow features" should be treated as a **hypothesis**, not the headline claim.

A safe wording is:

> We hypothesize that visually persistent distractors can occupy stable latent capacity and interfere with planning-relevant state prediction, producing a form of slow-feature dominance in latent world models.

That phrasing is useful because it does not overclaim.

What you would need to elevate this from hypothesis to evidence:

1. Show that the distractor is persistently represented in the latent rollout.
2. Show that distractor-sensitive latent dimensions correlate with failure.
3. Show that suppressing distractor information improves planning.
4. Show that this effect is stronger for static or slowly varying distractors than for transient ones.

You already have a head start because `latent_viz.py` records latent rollout arrays for the evaluation videos.

## Recommended paper framing

My recommendation is to avoid a paper title centered on "slow features" for now.

Use this structure instead:

**Main message:**  
LeWorldModel is not uniformly fragile or robust to visual OOD. Non-causal distractors can selectively disrupt latent planning in some regimes, and targeted masking can recover much of the loss.

That framing is both interesting and honest.

## Candidate titles

1. `Visual Distractors Break Latent Planning Unevenly: A Controlled OOD Study of LeWorldModel`
2. `When Non-Causal Pixels Matter: Visual OOD Fragility in Latent World Models`
3. `Task-Dependent Visual OOD Fragility in Latent World Models`
4. `Closed-Loop Planning Under Visual OOD: Failure Modes and Mitigation for LeWorldModel`
5. `Non-Causal Distractors in Latent World Models: Benchmark, Diagnosis, and Mitigation`

If you want the slow-feature angle in the title, keep it modest:

6. `Slow-Feature Dominance as a Hypothesis for Visual OOD Failures in Latent World Models`

## Concrete paper outline

### 1. Introduction

- World models plan in latent space and are often evaluated on task success, but less often on controlled visual OOD that preserves dynamics.
- In real deployment, irrelevant but persistent visual changes are common.
- We ask whether non-causal distractors degrade latent planning, when they do, and whether simple interventions can recover performance.

### 2. Controlled visual OOD benchmark

- Add a blue square distractor in a corner.
- Keep physics, task, and planner fixed.
- Sweep distractor size.
- Include static and moving variants.
- Evaluate across TwoRoom, PushT, and Reacher.

### 3. Empirical findings

- TwoRoom is nearly invariant.
- PushT degrades moderately with size.
- Reacher degrades sharply.
- Therefore visual OOD sensitivity is task-dependent, not universal.

### 4. Hypothesis and diagnosis

- Hypothesis: persistent distractors can dominate latent representation or interfere with planning-relevant encoding.
- Analyze latent rollout drift, separability, variance concentration, or failure-conditioned latent geometry.
- Compare successful and failed episodes under matched starts where possible.

### 5. Mitigation study

- Compare no masking, color-based masking, oracle masking, and saliency-based masking.
- Show that targeted masking can recover performance in Reacher.
- Show that generic saliency is not automatically beneficial.

### 6. Discussion

- Latent world models may need causal relevance filtering, not just reconstruction-free compression.
- Visual robustness is environment-dependent.
- Benchmarking only nominal task success can hide brittle representations.

## Minimum extra work needed before this looks paper-ready

If you want a publishable paper, I would prioritize these five additions:

1. **Statistical reliability**
   Run multiple seeds, not just seed 42.
   With only one seed, reviewers can dismiss the effect as variance.

2. **Latent analysis**
   Use the saved latent rollout arrays to quantify drift under distractors.
   Good first metrics:
   - distance between baseline and OOD latent trajectories for matched episode ids,
   - latent variance explained by distractor condition,
   - failure-vs-success trajectory divergence.

3. **Ablation on temporal persistence**
   Test static, slow-moving, and fast-moving distractors.
   If your slow-features hypothesis is right, slower or more persistent distractors should hurt more than transient ones.

4. **Location and color controls**
   Vary corner location and color contrast.
   This tells you whether the effect is about persistence, salience, or a specific pixel prior.

5. **Mitigation comparison table**
   Make the Reacher mitigation results a first-class table in the paper.
   Right now they may be the most novel part of the project.

## What not to claim yet

I would avoid claiming any of the following without more analysis:

- that LeWM specifically learns slow features,
- that JEPA-style world models are uniquely vulnerable,
- that the distractor causes collapse of causal representation,
- that the mitigation solves the problem in general.

Those claims might become true later, but the current evidence does not force them yet.

## A defensible contribution statement today

If you had to summarize the paper today in three bullets, I would use:

1. We introduce a controlled visual OOD protocol for latent world-model planning using non-causal distractors that preserve environment dynamics.
2. We show that LeWorldModel's closed-loop robustness is strongly task-dependent: TwoRoom is stable, PushT degrades moderately, and Reacher degrades sharply as distractor size increases.
3. We show that targeted distractor-aware preprocessing can substantially recover performance in the most fragile regime, while generic saliency-based preprocessing may fail.

## Best next step for this repo

The best immediate next artifact is not a full paper draft. It is:

1. a one-page experiment table with all current numbers,
2. a latent-analysis script for the saved rollout arrays,
3. and a short workshop-style abstract built around the benchmark + mitigation story.

Once those are in place, we can decide whether to push toward:

- a full ICLR submission centered on benchmark + diagnosis + mitigation, or
- a smaller paper/workshop submission if the latent analysis stays inconclusive.

## Important repo note

Your slide deck path in the message appears slightly off. In the repo I found:

- `Results/RESULTS0718.pptx`

not `Results/RESULTS0718.ppt`.
