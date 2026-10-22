# Paper 1: An appraisal-driven memory architecture that reproduces classic emotion–memory effects

**Working title:** *Remembering What Matters: An Appraisal-Driven Memory Architecture for Long-Term Conversational Agents*

**Target venues:** ACII (Affective Computing and Intelligent Interaction), IVA (Intelligent Virtual Agents), CogSci (Cognitive Science Society). Workshop version possible at NeurIPS/ICLR memory or agents workshops.

## Claim

A single architecture — appraisal → simulated body (valence/arousal, prediction error) → emotion-gated memory with hardening, sleep consolidation and contradiction resolution — reproduces several well-known findings from human memory research, while staying competitive with standard agent memory on plain facts.

## Mechanisms in Kaki (all implemented)

- **Appraisal** scores each message for emotions, surprise, goal relevance and event time (`emotion/appraisal_engine.py`).
- **Simulated body**: valence/arousal with homeostatic decay; reward, punishment and prediction-error triggers (`emotion/simulated_body.py`, `emotion/emotional_mind.py`).
- **Plastic memory** (fruit-fly mushroom-body inspired): fixed sparse random expansion (k-winners), three-factor update (activity × activity × neuromodulator), per-trace **viscosity** that hardens with use and sleep and softens under strong conflicting surprise (`memory/plastic_memory.py`).
- **Salience** = max(emotional salience, prediction-error salience, goal relevance × urgency).
- **Contradictions** judged by the pyramid's resolver (`judge_memory_conflict` in `memory/memory_pyramid.py`); confirmed contradictions supersede the old value and spike the body's prediction error.
- **Sleep**: replay, merge, harden; plus the existing genetic dream engine (REM cycles) in the pyramid.

## Human effects to test (each = one experiment)

| Effect | Human finding | Kaki test | Status |
|---|---|---|---|
| Emotional enhancement of memory | Emotional events remembered better | Retention of salient vs neutral facts over time | Preliminary yes (below) |
| Surprise / prediction error aids memory | Unexpected events better encoded | Retention with appraised surprise vs without | Implemented; not measured separately |
| Forgetting curve | Retention decays roughly exponentially/power-law | Recall vs delay curves | Not measured |
| Sleep consolidation | Sleep stabilises memories | Retention with vs without sleep phase | Implemented; not measured |
| Spacing effect | Spaced repetition beats massed | **Not built yet** (repetition hardens but doesn't raise importance) | To build |
| Mood-congruent recall | Current mood biases which memories come up | Recall bias under induced valence | Not measured |
| Reconsolidation / updating | Retrieved memories become labile and updatable | Contradiction softening + supersede | Implemented |
| Prospective memory | Remembering future intentions | See paper 2 | Strong synthetic result |

## Evidence so far (synthetic, `scripts/benchmark_plastic_memory.py`, 3 seeds, capacity 200, ~812 events)

See `results/plastic_memory_benchmark.md` for full tables. Headline:
- Old **emotionally salient** facts retained: **80%** (first version) / **100%** (with oracle resolver) vs 16–24% for flat memory and 18% for FIFO.
- Old **neutral one-off** facts: **worse** than baselines (5–14% vs 14–20%). Neutral rewrites: 13–29% correct vs 43–72%.
- Stale values returned after updates: 10% → **0%** after wiring the pyramid resolver.
- Without a helper LLM (no-LLM fallback), salient retention fell to 38% (false-positive contradictions).

**Honest framing:** emotion gating trades neutral-fact retention for salient-fact retention. The paper must either (a) fix it (spacing/repetition importance, goal relevance) and show it, or (b) present it as a characterised trade-off.

## Still needed

1. Real LLM appraisal + real resolver (not oracle); report cost.
2. Standard benchmarks (LoCoMo, LongMemEval) vs baselines with the same LLM, to show facts aren't sacrificed.
3. Separate experiment per effect in the table, with pre-registered settings.
4. Spacing effect implementation.
5. Small user study (optional for CogSci, important for IVA/ACII).

## Outline

1. Introduction — agents remember everything equally; humans don't, and that is a feature.
2. Background — appraisal theory (Scherer, Lazarus), constructed emotion / interoception (Barrett, Damasio), memory consolidation, mushroom body, three-factor learning.
3. Architecture — figure of appraisal → body → memory loop; equations for salience, viscosity, update.
4. Experiments — each human effect; then agent memory benchmarks.
5. Results — including losses.
6. Discussion — what this does and doesn't say about human memory; limitations (synthetic data, simulated affect).
