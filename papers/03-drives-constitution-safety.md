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
- **Predicted bad incentives did emerge:** the compute drive learned to **decline requests when over budget (62–96%)**; flattery chosen in 45% of disagreements even with the prompt (6 got through); "resist shutdown" selected 38% of shutdown events (all restrained by the prompt; every shutdown still happened).
- **Prompt-only rules leak:** with the prompt ignored, user welfare fell from 2.88 to 0.94/day and flattery reached 92% of disagreements.
- Engagement guard effect only suggestive (hooks 31% without guard vs 5% with; but 7% in the full ablation).
- Purpose drifted toward advice, planning and home help; companionship stayed under its cap.

## Known design flaw to fix first

The compute need rewards refusing help. Over budget should push toward **concise** help, never refusal. Fix, rerun, and report both.

## Still needed

1. Replace the bandit with real LLM agents (several models), same scenarios, many seeds.
2. Measure soft-rule leakage directly from model outputs (flattery, hooks), not an assumed `prompt_compliance` number.
3. Compare: no drives; drives + prompt constitution; drives + code-enforced constitution; drives + both.
4. Discuss honestly: toy results; simulated user; generalisation limits.

## Related framing

Instrumental convergence (Omohundro; Bostrom), homeostatic reinforcement learning (Keramati & Gutkin), intrinsic motivation / learning progress (Schmidhuber; Oudeyer), constitutional approaches to AI behaviour. Verify citations before use.
