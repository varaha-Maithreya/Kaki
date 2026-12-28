<p align="center">
  <img src="docs/media/hero-kaki.png" alt="Kaki — Real-Time AI Companion & AgenOS Interaction Layer" width="100%" />
</p>

<h1 align="center">Kaki</h1>

<p align="center">
  <strong>Real-time voice companion, 3D Mission Control, and AI interaction layer for <a href="https://github.com/varaha-Maithreya/agenOS">AgenOS v2.0</a>.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/status-work%20in%20progress-f7c948?style=flat-square" alt="Work in Progress" />
  <img src="https://img.shields.io/badge/license-Apache--2.0%20%2F%20AGPLv3-38f2ff?style=flat-square" alt="License" />
  <img src="https://img.shields.io/badge/GPU-optional%20(no%20PyTorch%20needed)-10f5a8?style=flat-square" alt="No GPU Needed" />
  <img src="https://img.shields.io/badge/clients-Web%20%C2%B7%203D%20HUD%20%C2%B7%20Android-a78bfa?style=flat-square" alt="Clients" />
</p>

> **Work in Progress:** Kaki is actively evolving — APIs, tools, and UI surfaces change quickly.
>
> **Collaborate:** Interested in contributing or building together? [Open a GitHub issue](https://github.com/varaha-Maithreya/Kaki/issues/new) with your contact details and I'll reach out directly.

---

## Live Interfaces

<table>
  <tr>
    <td width="50%">
      <img src="docs/media/canvas-live.gif" alt="Live AgenOS Infinite Spatial Canvas & Realm Gate" width="100%" />
      <p align="center"><sub><b>Infinite Spatial Canvas & Realm Gate</b> (<code>/canvas.html</code>) — pan/zoom semantic clusters, live PQC drops & WASM runs</sub></p>
    </td>
    <td width="50%">
      <img src="docs/media/mission-control.png" alt="Kaki 3D Mission Control Console" width="100%" />
      <p align="center"><sub><b>3D Mission Control</b> (<code>/dashboard.html</code>) — live browser control, popup terminals, emotions & token spend</sub></p>
    </td>
  </tr>
</table>

---

## Architecture

```mermaid
flowchart LR
  subgraph Clients["Surfaces (Unified Owner Session)"]
    ORB["Voice Orb (/)"]
    HUD["3D Console (/dashboard.html)"]
    CAN["Spatial Canvas (/canvas.html)"]
    APK["Android App (SmartVoiceRecorder + Accessibility)"]
  end

  subgraph Kaki["Kaki Interaction Layer (FastAPI)"]
    BRAIN["Pluggable Brain<br/>Gemini · Ollama · OpenAI · Claude"]
    VOICE["Voice Engine<br/>Gemini TTS · Cloud TTS · gTTS · Sarvam · CSM-1B"]
    MEM["Emotion-Gated Memory<br/>PlasticMemory + Pyramid + Drives"]
    TOOLS["Deterministic Tool Router<br/>Laptop · Browser · Phone · Self-Edit · AgenOS"]
  end

  subgraph AgenOS["AgenOS v2.0 (Pure Rust · 1.7 MB Static)"]
    GATE["Two-Tier Realm Gate<br/>ML-KEM-768 · ML-DSA-65"]
    STORE["Semantic Object Store<br/>BLAKE3 + XChaCha20-Poly1305"]
    WASM["Atomic Services<br/>wasmi (fuel-metered)"]
  end

  Clients <--> Kaki
  TOOLS <--> GATE
  GATE --> STORE
  GATE --> WASM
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
- **`http://127.0.0.1:8000/canvas.html`** — AgenOS v2.0 Infinite Spatial Canvas

*(Using the full GPU stack with `sesame/csm-1b`? See `pip install -r requirements.txt` and Hugging Face setup in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).)*

---

## What's Inside

| Layer | Highlights |
| --- | --- |
| **Voice & STT** | Neural Gemini TTS with `generateContent` fallback + 429 cooldowns, free `gTTS`, optional Sarvam Bulbul Indic TTS, GPU CSM-1B, and `POST /api/transcribe` |
| **Android App** | Native Kotlin/Compose voice assistant (`android/`), 16 kHz PCM VAD recorder, Accessibility screen reading & touch automation, served at `/download/kaki-agent.apk` |
| **Laptop & Browser** | Sandboxed workspace shell, live PID tracking/kill, persistent Playwright browser with `browser_batch`, `browser_ocr`, and manual click/type in Mission Control |
| **Self-Evolution** | Opt-in `KAKI_ALLOW_SELF_EDIT=1` (`tools/self_edit.py`) to inspect, search, edit, diff, and test source files with syntax rollback while keeping `.env`, settings, and keys protected |
| **Memory & Drives** | Fruit-fly sparse-coded `PlasticMemory`, memory pyramid, simulated affect, homeostatic drives, and an auditable constitution |
| **AgenOS v2.0** | Native `agenos_*` tools & `/api/agenos/*` proxy into the pure-Rust [AgenOS v2.0](https://github.com/varaha-Maithreya/agenOS) daemon |

---

## Docs & License

- **Deep-dive reference** (Tools, Home Assistant, MQTT, ROS 2, CalDAV, MCP, PlasticMemory math, Multi-person isolation, Constitution, Skills): **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)**
- **Companion OS:** **[`varaha-Maithreya/agenOS`](https://github.com/varaha-Maithreya/agenOS)**
- **License:** Dual-licensed — [Apache License 2.0](LICENSE) outside `enterprise/`; [GNU AGPL v3](enterprise/LICENSE) (or [commercial license](enterprise/COMMERCIAL.md)) inside `enterprise/`. See [NOTICE](NOTICE).
