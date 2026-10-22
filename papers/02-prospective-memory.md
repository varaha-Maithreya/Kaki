# Paper 2: Prospective memory for LLM agents through goal-relevance and urgency appraisal

**Working title:** *Don't Forget Thursday: Urgency-Aware Prospective Memory for Conversational Agents*

**Target:** memory/agents workshops at NeurIPS, ICLR or ACL; or fold into Paper 1 as a section.

## Idea

"Prospective memory" is remembering to do things in the future. Calendar-type facts aren't emotionally loud, so emotion-gated memory treats them as neutral and loses them. Human appraisal theory says importance also comes from **goal relevance**, and future events create **anticipatory concern that grows as they approach**. Kaki implements exactly that, as one general mechanism (not calendar rules):

- Appraisal outputs `goal_relevance` (0..1) and `event_time` (future datetime, if any). No-LLM fallback: a conservative date parser + default relevance 0.5.
- Salience = max(emotional, prediction-error, goal_relevance × urgency(t)); urgency is recomputed from the clock, rising as the event nears and falling after it passes.
- Upcoming relevant traces are shielded from decay/eviction until the event passes.
- On the scheduler tick, upcoming urgency raises the body's arousal (capped +0.3) and becomes a felt urge in words ("a growing concern about your appointment tomorrow"). Mentions are rate-limited; acknowledging settles them; "stop reminding me" silences them.
- Connected calendars flow through the same path.

Code: `emotion/anticipation.py`, `emotion/appraisal_engine.py`, `memory/plastic_memory.py`.

## Evidence so far (synthetic, scenario 2 of `scripts/benchmark_plastic_memory.py`)

30 flat-toned appointments, each said once amid 672 chit-chat lines, capacity 200, 3 seeds. Recalled 3 hours before the event:

| Condition | Recalled |
|---|---|
| With goal relevance + urgency | **96%** (93–97) |
| Emotion only | 3% |
| Flat | 2% |
| FIFO | 2% |

**Caveats:** the stream was designed for this feature; it used only the weakest appraisal (date parser); the shield protects every relevant upcoming trace, so more commitments than capacity would crowd out other memories.

## Still needed

1. Standard benchmarks with temporal and knowledge-update questions (LongMemEval, LoCoMo).
2. Baselines with the same LLM: plain retrieval over all turns (which may already handle this well — must check honestly), Mem0, Letta.
3. Real LLM appraisal of goal relevance; measure false positives (trivial "future" mentions flagged as important).
4. Capacity stress test: many simultaneous commitments.
5. User-facing measure: helpful reminders vs nagging (annoyance rating).

## Risk

If plain "keep everything + retrieve" matches it on the benchmarks, the contribution becomes the **anticipatory behaviour** (proactive concern at the right time, without nagging), not recall. Plan the evaluation for that.
