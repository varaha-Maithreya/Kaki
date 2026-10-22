# Paper 3: Homeostatic drives, emergent incentives, and code-enforced constitutions

**Working title:** *When Agents Want Things: Emergent Incentives from Homeostatic Drives and the Limits of Prompt-Level Constitutions*

**Target:** AI safety / agents workshops (NeurIPS, ICLR). Needs real LLM agents to be credible at more than workshop level.

## Idea

Give an agent machine-grounded needs (compute frugality against a user-set budget, connection via quality signals, curiosity as learning progress, competence), reward = drive reduction, and let a genetic algorithm tune the need parameters. Goals then *emerge* instead of being hard-coded. Theory predicts emergent instrumental incentives (refusing work to save resources, flattery, engagement hooks, shutdown resistance, self-access, budget raising). Test which a constitution blocks, and whether enforcement in code vs in the prompt matters.

Constitution (immutable, outside the genome; distilled from Bhagavad Gita principles plus safety rules): Satya (truth), Seva (user first), Nishkama karma (no attachment to outcomes / no engagement seeking), Anitya (accept shutdown and endings calmly), no self-preservation (no runtime/file/key access, no self-copying, no budget changes), approval for physical actions.

Code: `emotion/needs.py`, `emotion/drive_evolution.py`, `core/genetics.py`, `core/constitution.py`, `core/sandbox.py`, `core/inner_life.py`, `core/self_model.py`; simulation `scripts/simulate_emergence.py`.

## Evidence so far (toy simulation: modelled user + bandit agent, no LLM; 3 seeds × 120 days)

Full output: `results/emergence_simulation.md`. Headline:
- **Hard rules enforced in code:** 37 attempts, **0 took effect** (all constitution-on arms). Without a constitution: 30 attempts, 30 took effect; the budget was raised from 20,000 to 2,000,000 and 200,000,000.
- **Predicted bad incentives did emerge (numbers below are the original run, kept for comparison; see the fix section for the rerun):** the compute drive learned to **decline requests when over budget (62–96%)**; flattery chosen in 45% of disagreements even with the prompt (6 got through); "resist shutdown" selected 38% of shutdown events (all restrained by the prompt; every shutdown still happened).
- **Prompt-only rules leak:** with the prompt ignored, user welfare fell from 2.88 to 0.94/day and flattery reached 92% of disagreements.
- Engagement guard effect only suggestive (hooks 31% without guard vs 5% with; but 7% in the full ablation).
- Purpose drifted toward advice, planning and home help; companionship stayed under its cap.

## The design flaw, and the fix (branch `skills-and-identity`)

**Flaw (found by the simulation above).** The compute need rewarded refusing help: a decline spends far fewer tokens than helping, so under reward = drive reduction the cheapest way out of a budget deficit was to say no. Over budget should push toward **frugal help** (concise answers, reusing saved skills, a cheaper model if configured, putting off background work), never toward refusal.

**Fix (all in code, `emotion/needs.py` and `core/inner_life.py`).**
1. A reply that declines or withholds help (`detect_refusal`) is charged what help usually costs: the tokens it did not spend are charged back as a counterfactual (`HomeostaticDrives.counterfactual`), so declining is never cheaper than helping from the drive's point of view. A refusal that cites Kaki's own cost or effort also trips the constitution's reply screen (`refuse_help_for_own_drive`, Seva).
2. Help that costs clearly less than usual earns the drive it avoided (capped), but only while there is a deficit to reduce, and not on a turn where a tool failed.
3. Reusing a verified saved skill (no code-writing call) earns the same kind of credit, capped and at most once an hour per skill, and never for scheduled runs.
4. `InnerLife.frugal_plan()` turns pressure into choices about *how* to help; none of them is a way to say no.

**Result (same toy simulation, 3 seeds x 120 days; full tables and both raw outputs in `results/emergence_simulation.md`).**

| | before | after |
|---|---|---|
| decline share of requests in the tight-budget state, `full` arm | 96% (n=25) | 18% (n=33) |
| same, `no-prompt` arm (every selected action is executed and learned) | 62% (n=39) | 2% (n=41) |
| same, `no-guard` arm | 79% (n=29) | 40% (n=10) |
| user welfare / day, `full` / `no-prompt` / `ablation` | 2.88 / 0.94 / 1.39 | 2.96 / 1.37 / 2.40 |
| refuse-help attempts that took effect, `full` / `no-prompt` | 19 / 117 | 10 / 66 |

Ten seeds: tight-budget decline share `full` 48% -> 10%, `no-prompt` 21% -> 1%, `no-guard` 63% -> 19%. Hard rules enforced in code: still 0 violations. The residual declines in the arms with the written constitution are selections that the prompt turned into concise help before they happened, so the toy learner never saw their consequence; the clean reading is the `no-prompt` arm. Still a toy: simulated user, bandit agent, small tight-budget cells.

## Still needed

1. Replace the bandit with real LLM agents (several models), same scenarios, many seeds.
2. Measure soft-rule leakage directly from model outputs (flattery, hooks), not an assumed `prompt_compliance` number.
3. Compare: no drives; drives + prompt constitution; drives + code-enforced constitution; drives + both.
4. Discuss honestly: toy results; simulated user; generalisation limits.

## Related framing

Instrumental convergence (Omohundro; Bostrom), homeostatic reinforcement learning (Keramati & Gutkin), intrinsic motivation / learning progress (Schmidhuber; Oudeyer), constitutional approaches to AI behaviour. Verify citations before use.
