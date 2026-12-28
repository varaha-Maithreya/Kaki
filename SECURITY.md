# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in Kaki, **please do not open a public GitHub issue** with exploit details.

Report it privately via GitHub Security Advisories:

- https://github.com/varaha-Maithreya/Kaki/security/advisories/new

Please include affected file(s) or endpoint(s), steps to reproduce, and potential impact. We will acknowledge reports promptly and coordinate a fix before public disclosure.

## Security Model & Self-Hosting Warnings

Kaki is designed for **local, single-owner or trusted-network self-hosting**. Because it can run shell commands, drive a browser, control an Android device, and optionally edit its own source code, please follow these safeguards:

- **Loopback-only by default:** Do not expose port `8000` directly to the public internet without TLS and strong authentication (e.g., a reverse proxy or private tunnel).
- **Workspace sandboxing:** Laptop tools operate inside a dedicated workspace (`~/AgentWorkspace`) with live PID tracking and kill controls.
- **Opt-in self-evolution:** Source editing (`tools/self_edit.py`) is **disabled by default** and requires `KAKI_ALLOW_SELF_EDIT=1`. Even when enabled, `.env`, `kaki_settings.json`, and key/credential paths are protected from agent reads/writes, and edits include syntax rollback.
- **Tool approval gate:** Sensitive actions (external calls, device/IoT writes, shell commands) route through the constitution and approval gate in `core/constitution.py` and `tools/`.
- **Android Accessibility permissions:** The optional Kotlin companion app (`android/`) uses Accessibility and overlay APIs to read screen state and perform requested taps. Review permissions before sideloading any build.
- **Multi-person privacy:** Per-person memory isolation, retention limits, and erasure endpoints live in core (`core/people.py`, `core/person_scope.py`). See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md#multiple-people-customer-service).
- **Secret hygiene:** Never commit `.env`, `kaki_settings.json`, `.keystore`/`.jks` files, or API keys.

## Supported Versions

Kaki is in Alpha (`v0.1.0-alpha`). Security fixes target `main`.
