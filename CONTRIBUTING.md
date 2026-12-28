# Contributing to Kaki

Thanks for checking out Kaki! Bug reports, pull requests, new integrations, and research ideas are all welcome.

## High-Impact Areas

If you want to contribute, here are great places to start:

- **Voice & STT backends:** Low-latency TTS/STT providers, voice-cloning adapters, or Indic/multilingual prosody improvements.
- **Android assistant (`android/`):** Wake-word accuracy, Accessibility action reliability, and Compose UI polish.
- **Tools & integrations:** New MCP servers, Home Assistant / MQTT / ROS 2 recipes, or browser automation helpers.
- **Memory & drives evaluation:** Benchmarks and ablation tests for emotion-gated `PlasticMemory` and homeostatic drives (see [`papers/`](papers/)).
- **Mission Control HUD (`ui/dashboard.*`):** Three.js visualization and telemetry UX.

## Lightweight Local Setup (No GPU Required)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install fastapi uvicorn pydantic requests numpy PyJWT gTTS av playwright pytest
cp .env.example .env            # add your keys locally; never commit .env
python server.py
```

## Running Tests

Run the unit test suite (GPU/PyTorch-only manual scripts in `scripts/` are excluded automatically):

```bash
pytest tests -q
```

## Pull Request Guidelines

- Fork the repo and branch from `main` (e.g., `feat/kokoro-tts`, `fix/android-vad`).
- Keep changes focused and include unit tests under `tests/` for new logic.
- **Never commit** `.env`, `kaki_settings.json`, API keys, `.apk` binaries, signing keystores, personal data, or copyrighted datasets.
- **Licensing note:** Everything outside `enterprise/` is **Apache-2.0**. The `enterprise/` directory is dual-licensed (**AGPL-3.0** or commercial); see [NOTICE](NOTICE) and [enterprise/COMMERCIAL.md](enterprise/COMMERCIAL.md). Keep core features strictly outside `enterprise/`.
- **Safety invariant:** New side-effectful tools must go through the approval gate and respect workspace/secret-file boundaries (`KAKI_ALLOW_SELF_EDIT=1` remains opt-in).
