# Papers: what Kaki could publish, and how to pick it up later

This folder collects every paper idea that came out of building Kaki's emotion, memory, drive and
multi-person engine (Oct 2026), with the evidence gathered so far, what is still missing, and where
it could go. Nothing here is submitted. Treat every number as preliminary until it is rerun with
real LLMs and fair baselines.

## The papers, in the order worth doing them

| # | File | One-line claim | Fit | Status |
|---|------|----------------|-----|--------|
| 1 | [01-appraisal-memory.md](01-appraisal-memory.md) | One appraisal-driven architecture reproduces classic human emotion–memory effects | ACII, IVA, CogSci | Engine built; synthetic results only |
| 2 | [02-prospective-memory.md](02-prospective-memory.md) | Appraising goal relevance and urgency keeps future commitments alive where ordinary agent memory loses them | Memory/agents workshops (NeurIPS, ICLR, ACL); or fold into #1 | Strong synthetic result; needs standard benchmarks |
| 3 | [03-drives-constitution-safety.md](03-drives-constitution-safety.md) | Homeostatic drives produce predicted misaligned incentives; code-enforced rules block hard violations, prompt-only rules leak | AI safety / agents workshops | Toy simulation only; needs LLM agents |
| 4 | [04-system-demo.md](04-system-demo.md) | Kaki as an open, emotional, tool-using, multi-person voice agent | ACL / EMNLP demo track, IVA demo | Needs open-sourcing + video |
| 5 | [05-consciousness-indicators.md](05-consciousness-indicators.md) | Honest self-assessment of the architecture against published consciousness indicator properties | Position paper (J. of AI and Consciousness, ASSC poster) | Optional; discussion material |

Recommended path: **#1 with #2 folded in** first, then **#4** once the repo is public, then **#3** if a safety angle is wanted.
Longer-term research ideas (new architectures, fly-inspired memory, local learning) are in
[ideas-backlog.md](ideas-backlog.md). Raw results are in [results/](results/). Reading list: [related-work.md](related-work.md).

## Ground rules (learned the hard way)

1. **Real LLMs, no oracles in headline numbers.** The contradiction-resolver results so far use an oracle; they are upper bounds only.
2. **Fair baselines with the same underlying model.** E.g. Gemini + plain retrieval vs Gemini + Mem0 vs Gemini + Kaki memory. Kaki's brain is pluggable, so this is easy.
3. **Report losses.** The emotion-gated memory was worse than simple baselines on one-off neutral facts. Say so; explain why.
4. **No tuning after seeing results.** Fixed seeds; decide settings before the run.
5. **Never claim consciousness.** Describe functional properties only.

## Before submitting anything

- [ ] Employer: if any experiment uses work GPUs or work time, get written approval to publish and clarity on who owns the code (current and next employer's IP / invention-assignment clauses).
- [ ] Datasets: MELD and IEMOCAP are research-only licences. Fine for papers; don't ship models trained on them commercially.
- [ ] Dependencies: CSM-1B and the CRM (`trycompai/crm`, MIT; integration code in `enterprise/`) are fine to cite/use; keep their notices. (TencentDB-Agent-Memory was removed: it was never wired up.)
- [ ] Secrets: scan the full git history for keys before the repo goes public.
- [ ] AI assistance: most venues require disclosing AI use in writing; code written with AI assistance should be understood and owned by the author. Read every module you describe.
- [ ] arXiv preprint first (visibility, NIW evidence), then the venue.

## Shared experiment to-do (needed by several papers)

- [ ] Standard long-term memory benchmarks: **LoCoMo** and **LongMemEval** (start with a small subset), including their temporal / knowledge-update parts.
- [ ] Baselines: no memory; plain embedding retrieval over all turns; Mem0 or Letta/MemGPT; Kaki pyramid only; Kaki pyramid + plastic memory; + goal relevance/urgency.
- [ ] Ablations: emotion gating off, hardening off, sleep/dream off, prediction-error salience off, urgency off.
- [ ] Real resolver: replace the oracle with an actual helper LLM (`judge_memory_conflict`) and report cost (calls per 100 turns).
- [ ] Fix the known weakness before the main runs: **repetition should raise importance, with a spacing effect** (spaced repeats stick better than massed ones). Not yet built.
- [x] Fix the compute drive: over budget should make Kaki *more concise*, not refuse help (see paper 3; fixed on `skills-and-identity`, before/after in `results/emergence_simulation.md`).
- [ ] Small user study (10–20 people, ~2 weeks): Kaki vs Kaki-without-emotion-engine, rated on "remembers what matters", coherence, believability, helpfulness. Needs consent forms; check if an IRB/ethics review is needed for the venue.

## Where the code lives

| Piece | Files |
|---|---|
| Body / affect (valence, arousal, prediction error) | `emotion/simulated_body.py`, `emotion/emotional_mind.py` |
| Appraisal (emotions, surprise, goal relevance, event time) | `emotion/appraisal_engine.py` |
| Anticipation / urgency | `emotion/anticipation.py` |
| Needs, drive evolution | `emotion/needs.py`, `emotion/drive_evolution.py`, `core/genetics.py` |
| Memory pyramid, consolidation, genetic dream engine, contradiction resolver | `memory/memory_pyramid.py` |
| Emotion-gated plastic memory (mushroom-body style) | `memory/plastic_memory.py` |
| Constitution, sandbox, self-model, inner life (urges) | `core/constitution.py`, `core/sandbox.py`, `core/self_model.py`, `core/inner_life.py` |
| Multi-person identity and isolation | `core/people.py`, `core/person_scope.py`, `core/people_routes.py` |
| Optional CRM brain and caller pass-through (not part of the personal agent) | `enterprise/` |
| Benchmarks / simulation | `scripts/benchmark_plastic_memory.py`, `scripts/simulate_emergence.py` |
| Design notes | the main `README.md` sections "Emotion-gated memory", "Drives, constitution and sandbox", "Multiple people" |
