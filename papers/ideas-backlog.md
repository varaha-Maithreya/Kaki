# Research ideas backlog (not yet built)

Ideas discussed while building Kaki. Each needs a cheap falsification test before any real investment.

## 1. "Hardening" state-space layer (non-Newtonian memory)
States start fluid and harden with age/use/importance (viscosity ν grows); a large surprise softens a hardened state so it can be rewritten. Update: h ← h + (1/ν)(input − h). Related: Benna & Fusi cascade synapses, metaplasticity, EWC, liquid time-constant networks, Mamba's selective step size.
- Main hurdle: ν depending on state breaks the linear recurrence that allows parallel scans (fast training). Workarounds: ν from input + a slow per-chunk variable; or accept slow training for cheap inference.
- **2-week test:** changing-rules associative recall stream; compare small transformer, Mamba, liquid network, EWC at equal size; metrics: retention of old knowledge, adaptation speed after rule change, compute per step. Kill it if no signal.

## 2. Frequency-based memory + dream phase
Fast high-frequency modes hold fresh experience; slow low-frequency modes hold consolidated memory; an offline "dream" phase replays and recombines with relaxed constraints, migrating useful patterns to slow modes. Related: S4 (sums of damped oscillations), Fourier neural operators, SIREN, oscillatory RNNs, brain theta/gamma, World Models / Dreamer (learning in imagination), generative replay, the overfitted-brain hypothesis (Hoel). Note: "fractal subconscious" is inspiration, not a testable claim.

## 3. Fly connectome-inspired modules
Open connectomes: FlyWire (female adult brain, 2024, ~140k neurons) and MaleCNS v1.0 (Google Research + HHMI Janelia, Sept 2026, >166k neurons, ~125M synapses, downloadable). Use design principles, not whole-brain simulation:
- Mushroom body compartments with different learning/forgetting rates gated by dopamine → biological grounding for the hardening idea and Kaki's plastic memory.
- Central complex ring attractor → robot heading/navigation.
- Motion-vision (T4/T5) and bee-style optic-flow centering → cheap redundant cue for agricultural row guidance (alongside segmentation + row anchors, not instead of them).
Related: FlyHash (Dasgupta et al. 2017), fly-inspired continual learning (Shen, Dasgupta, Navlakha 2023).

## 4. Local / emotion-modulated learning instead of backprop for the personal memory
Three-factor rule with Kaki's affect as neuromodulator (partly implemented in plastic memory). Further: synthetic gradients (predict "what backprop would say" from local signals + affect), feedback alignment, predictive coding, equilibrium propagation, forward-forward, perturbation/forward gradients (MeZO). Patterns in gradients worth exploiting: low rank (GaLore, LoRA), compressibility (PowerSGD), Muon-style orthogonalised updates, weight-trajectory forecasting, learned optimisers (VeLO).

## 5. Tiered always-on architecture (cost)
Reflexes (rules/sensors, free) → senses (small always-on models) → local small LLM on salient events → cloud LLM rarely. Recurrent models (Mamba/RWKV) for constant-cost continuous sensing.

## 6. Kaki improvements that would also strengthen papers
- Repetition raises importance with a spacing effect.
- Compute drive: over budget → more concise, never refuse.
- Global workspace: explicit limited-capacity competition and broadcast between modules.
- Metacognition: expose memory viscosity as confidence ("I'm sure" vs "I think so").
- Evolutionary self-tuning of memory parameters per user; cell growth and pruning.

## Practical constraints
- Work GPUs (48 GB / 16 GB) need manager approval for publishing and IP clarity; otherwise rent cloud GPUs for work you want to own.
- Keep side research time-boxed alongside the job switch.
