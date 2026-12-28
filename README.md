<div align="center">
  <img src="./assets/hero-banner.svg" alt="Kaki — Real-Time Voice AI, 3D Mission Control, and Native Android Assistant" width="100%" />

  <br />

  <p>
    <a href="https://github.com/varaha-Maithreya/Kaki/stargazers"><img src="https://img.shields.io/github/stars/varaha-Maithreya/Kaki?style=for-the-badge&color=F59E0B&labelColor=0F172A" alt="Stars" /></a>
    <a href="https://github.com/varaha-Maithreya/Kaki/network/members"><img src="https://img.shields.io/github/forks/varaha-Maithreya/Kaki?style=for-the-badge&color=38BDF8&labelColor=0F172A" alt="Forks" /></a>
    <a href="https://github.com/varaha-Maithreya/Kaki/issues"><img src="https://img.shields.io/github/issues/varaha-Maithreya/Kaki?style=for-the-badge&color=818CF8&labelColor=0F172A" alt="Issues" /></a>
    <a href="https://github.com/varaha-Maithreya/Kaki/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/varaha-Maithreya/Kaki/ci.yml?branch=main&style=for-the-badge&label=CI&labelColor=0F172A" alt="CI" /></a>
  </p>
  <p>
    <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white&labelColor=0F172A" alt="Python 3.11+" />
    <img src="https://img.shields.io/badge/GPU-Optional%20(CPU%20Ready)-10F5A8?style=for-the-badge&labelColor=0F172A" alt="GPU Optional" />
    <img src="https://img.shields.io/badge/Clients-Web%20%C2%B7%203D%20HUD%20%C2%B7%20Android-A78BFA?style=for-the-badge&labelColor=0F172A" alt="Clients" />
    <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0%20%2F%20AGPLv3-38BDF8?style=for-the-badge&labelColor=0F172A" alt="Dual License" /></a>
  </p>

  <p>
    <strong>Real-time voice AI companion, 3D Mission Control HUD, and native Android assistant — built for low token burn, deterministic tools, and emotion-gated memory.</strong>
  </p>
</div>

> **Work in Progress:** Kaki is actively evolving — APIs, tools, and UI surfaces change frequently.
>
> **Collaborate:** Interested in contributing or building together? [Open a GitHub issue](https://github.com/varaha-Maithreya/Kaki/issues/new) with your contact details and I'll reach out directly.

---

## Why Kaki?

- **Runs Without a GPU (Optional Local CSM-1B):** Start in 60 seconds on a laptop CPU with `gTTS`, Google Cloud TTS, Gemini neural TTS, or Sarvam Bulbul Indic TTS — no PyTorch required. Plug in `sesame/csm-1b` whenever you have a GPU.
- **Built to Not Burn API Tokens (~75% Lower Burn):** Deterministic tool routing, `browser_batch` actions, DOM snapshot pruning, per-model 429 cooldowns, and pluggable LLM brains (`Gemini · Ollama · OpenAI · Anthropic · Groq · OpenRouter`).
- **Three Unified Surfaces, One Owner Session:** Talk through the **Voice Orb** (`/`), monitor live processes/browser/affect in the **3D Mission Control HUD** (`/dashboard.html`), or control your phone via the **native Kotlin/Compose Android app** (`android/`).
- **Emotion-Gated Memory & Auditable Safety:** Sparse-coded `PlasticMemory`, a memory pyramid, simulated affect, homeostatic drives, and a constitution/approval gate — documented as research notes in [`papers/`](./papers/).
- **Opt-In Self-Evolution:** Disabled by default (`KAKI_ALLOW_SELF_EDIT=1`), Kaki can search, edit, diff, and test its own code with automatic syntax rollback while keeping `.env`, settings, and key paths strictly protected.

---

## Architecture

```mermaid
flowchart LR
  subgraph Clients["Clients (Unified Owner Session)"]
    ORB["Voice Orb (/)"]
    HUD["3D Mission Control (/dashboard.html)"]
    APK["Android App (PCM VAD + Accessibility)"]
  end

  subgraph Core["Kaki Server (FastAPI)"]
    BRAIN["Pluggable Brain (Gemini / Ollama / OpenAI / Claude)"]
    VOICE["Voice Engine (Gemini TTS / Cloud TTS / gTTS / Sarvam / CSM-1B)"]
    MEM["Emotion-Gated Memory (PlasticMemory + Pyramid + Drives)"]
    TOOLS["Deterministic Tool Router (Laptop / Browser / Phone / Skills / Self-Edit)"]
  end

  subgraph Ext["Integrations"]
    IOT["Home Assistant · MQTT · ROS 2 · CalDAV · MCP"]
  end

  Clients <--> Core
  TOOLS <--> IOT
```

---

## 60-Second Quickstart (No GPU / No PyTorch)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install fastapi uvicorn pydantic requests numpy PyJWT gTTS av playwright
cp .env.example .env            # add GEMINI_API_KEY=... (never commit .env)
python server.py
```

Open in your browser:
- **`http://127.0.0.1:8000`** — Voice Orb & Settings
- **`http://127.0.0.1:8000/dashboard.html`** — 3D Mission Control HUD

<details>
<summary><b>Optional: 100% Local LLM (Ollama), GPU Voice (CSM-1B), & Android App</b></summary>

- **100% Local Brain (Ollama):** Point Settings → Brain at your local Ollama server (no cloud LLM key needed). Pair with `gTTS` or local CSM-1B.
- **GPU Voice (`sesame/csm-1b`):** Install full deps with `pip install -r requirements.txt` and see Hugging Face setup in [`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md).
- **Android Companion (`android/`):** Native Kotlin/Compose app with 16 kHz PCM RMS VAD recording, wake-word service, floating overlay bubble, and Accessibility automation. Served locally at `/download/kaki-agent.apk` when built.
- **Optional Integrations:** `paho-mqtt>=2.0`, `caldav>=1.3`, `mcp>=1.9`, and `sentence-transformers>=3.0` enable MQTT, CalDAV, MCP servers, and multilingual (Telugu + English) embeddings.

</details>

---

## Core Capabilities

| Layer | Highlights |
| :--- | :--- |
| **Voice & STT** | Gemini neural TTS with `generateContent` fallback and per-model 429 cooldowns, free zero-token `gTTS`, optional Sarvam Bulbul Indic TTS, optional GPU `sesame/csm-1b`, and `POST /api/transcribe` |
| **Native Android App** | Kotlin/Compose assistant (`android/`), 16 kHz PCM RMS VAD recorder, floating voice bubble, wake-up alarms, Accessibility screen reading, and touch automation |
| **3D Mission Control** | Interactive Three.js console (`ui/dashboard.*`) showing live telemetry, active tool runs, browser mirror, and process kill controls |
| **Laptop & Browser** | Sandboxed workspace shell (`~/AgentWorkspace`), live PID tracking, persistent Playwright browser with `browser_batch`, `browser_ocr`, and interactive click/type |
| **Self-Evolution** | Opt-in `KAKI_ALLOW_SELF_EDIT=1` (`tools/self_edit.py`) to inspect, search, edit, diff, and test Kaki's source with syntax rollback and protected secret paths |
| **Memory & Drives** | Sparse-coded `PlasticMemory`, memory pyramid, simulated affect, homeostatic drives, and an auditable constitution (`core/constitution.py`) |
| **IoT, Robotics & MCP** | Native tool support for Home Assistant, MQTT, ROS 2, CalDAV calendar, persistent reminders, MCP servers, and reusable Python skills |
| **Multi-Person & CRM** | Per-person memory isolation, retention limits, and erasure in core; optional lazy-loaded CRM integration under `enterprise/` |

---

## Research & Deep-Dive Docs

| Document | What's Inside |
| :--- | :--- |
| [`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md) | Complete reference: tool safety model, Home Assistant, MQTT, ROS 2, CalDAV, MCP, `PlasticMemory`, multi-person isolation, constitution, and skill library |
| [`papers/01-appraisal-memory.md`](./papers/01-appraisal-memory.md) | Emotion-gated plastic memory design (affect as a learning signal) |
| [`papers/02-prospective-memory.md`](./papers/02-prospective-memory.md) | Prospective memory, reminders, and temporal recall |
| [`papers/03-drives-constitution-safety.md`](./papers/03-drives-constitution-safety.md) | Homeostatic drives, frugal compute budgeting, constitution, and sandbox |
| [`papers/05-consciousness-indicators.md`](./papers/05-consciousness-indicators.md) | Indicator notes and evaluation framing ([all papers](./papers/README.md)) |
| [`enterprise/README.md`](./enterprise/README.md) | Optional CRM / customer-service plug point (lazily loaded, deletable without affecting personal mode) |

---

## Verification & Test Suite

Kaki includes **571 unit tests** runnable on CPU without PyTorch or a GPU (manual GPU scripts under `scripts/` are separate):

```bash
pytest tests -q
```

---

## Roadmap

- [x] Zero-GPU voice engine (`Gemini TTS`, `Cloud TTS`, `gTTS`, `Sarvam`) with per-model 429 cooldowns
- [x] Deterministic tool router, `browser_batch`, and snapshot pruning
- [x] 3D Mission Control HUD (`dashboard.html`) and native Kotlin/Compose Android assistant (`android/`)
- [x] Emotion-gated `PlasticMemory`, homeostatic drives, constitution, and skill library
- [ ] Reproducible memory/drive evaluation benchmarks in [`papers/results/`](./papers/results/)
- [ ] Expanded offline local TTS options (e.g., Kokoro / Piper) and wake-word tuning
- [ ] Pre-built CI checks for Android Gradle builds

---

## Contributing & Security

- **Contributing:** See [CONTRIBUTING.md](./CONTRIBUTING.md) for local setup, test commands, high-impact areas, and PR rules.
- **Security:** See [SECURITY.md](./SECURITY.md) for private vulnerability reporting and self-hosting safety boundaries.
- **Support the project:** If Kaki sparks ideas for your own voice agent or research, give it a ⭐ star — it helps others discover the project!

## License

Dual-licensed by directory (see [NOTICE](./NOTICE)):

- **Core (everything outside `enterprise/`):** [Apache License 2.0](./LICENSE)
- **`enterprise/` (CRM & customer-service integration):** [GNU AGPL v3](./enterprise/LICENSE) or a separate [commercial license](./enterprise/COMMERCIAL.md)
