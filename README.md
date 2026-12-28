# Kaki

Real-time voice companion, 3D Mission Control console, and Android assistant with deterministic tools and emotion-gated memory.

![Status](https://img.shields.io/badge/status-work%20in%20progress-f7c948?style=flat-square)
![License](https://img.shields.io/badge/license-Apache--2.0%20%2F%20AGPLv3-38f2ff?style=flat-square)
![GPU](https://img.shields.io/badge/GPU-optional%20(no%20PyTorch%20needed)-10f5a8?style=flat-square)
![Clients](https://img.shields.io/badge/clients-Web%20%C2%B7%203D%20HUD%20%C2%B7%20Android-a78bfa?style=flat-square)

> **Work in Progress:** Kaki is actively evolving — APIs, tools, and UI surfaces change frequently.
>
> **Collaborate:** Interested in contributing or building together? [Open a GitHub issue](https://github.com/varaha-Maithreya/Kaki/issues/new) with your contact details and I'll reach out directly.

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
    BRAIN["Pluggable Brain<br/>Gemini · Ollama · OpenAI · Claude"]
    VOICE["Voice Engine<br/>Gemini TTS · Cloud TTS · gTTS · Sarvam · CSM-1B"]
    MEM["Emotion-Gated Memory<br/>PlasticMemory + Pyramid + Drives"]
    TOOLS["Deterministic Tool Router<br/>Laptop · Browser · Phone · Skills · Self-Edit"]
  end

  Clients <--> Core
```

---

## Quickstart (Lightweight — No GPU / No PyTorch)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install fastapi uvicorn pydantic requests numpy PyJWT gTTS av playwright
cp .env.example .env            # add GEMINI_API_KEY=... (never commit .env)
python server.py
```

Open:
- **`http://127.0.0.1:8000`** — Voice Orb & Settings
- **`http://127.0.0.1:8000/dashboard.html`** — 3D Mission Control

*(Optional GPU voice synthesis with `sesame/csm-1b`: see `pip install -r requirements.txt` and Hugging Face setup in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).)*

---

## Capabilities

| Layer | Highlights |
| --- | --- |
| **Voice & STT** | Gemini neural TTS with `generateContent` fallback and per-model 429 cooldowns, free `gTTS`, optional Sarvam Bulbul Indic TTS, optional GPU CSM-1B, and `POST /api/transcribe` |
| **Android App** | Native Kotlin/Compose assistant (`android/`), 16 kHz PCM RMS VAD recorder, Accessibility screen reading and touch automation, served at `/download/kaki-agent.apk` |
| **Laptop & Browser** | Sandboxed workspace shell (`~/AgentWorkspace`), live PID tracking and kill controls, persistent Playwright browser with `browser_batch`, `browser_ocr`, and interactive click/type in Mission Control |
| **Self-Evolution** | Opt-in `KAKI_ALLOW_SELF_EDIT=1` (`tools/self_edit.py`) to inspect, search, edit, diff, and test Kaki's source files with syntax rollback while keeping `.env`, settings, and keys protected |
| **Memory & Drives** | Sparse-coded `PlasticMemory`, memory pyramid, simulated affect, homeostatic drives, and an auditable constitution |
| **Integrations** | Built-in support for Home Assistant, MQTT, ROS 2, CalDAV, MCP servers, and reusable Python skills |

---

## Docs & License

- **Deep-dive reference:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) (Tools, Home Assistant, MQTT, ROS 2, CalDAV, MCP, PlasticMemory, Multi-person isolation, Constitution, Skills)
- **License:** Dual-licensed — [Apache License 2.0](LICENSE) outside `enterprise/`; [GNU AGPL v3](enterprise/LICENSE) (or [commercial license](enterprise/COMMERCIAL.md)) inside `enterprise/`. See [NOTICE](NOTICE).
