# Paper 4: Kaki — an open, emotional, tool-using, multi-person voice agent (system / demo paper)

**Target:** ACL or EMNLP System Demonstrations track; IVA demo track. Short paper + video + public repo.

## What to demonstrate

- Real-time voice (CSM-1B streaming TTS, Whisper STT) with emotional delivery.
- Emotion engine: appraisal → body → emotions → relationship ledger → prompt.
- Memory: pyramid (summaries, beliefs, genetic dream engine) + emotion/urgency-gated plastic memory.
- Tools with approval: Home Assistant, MQTT, ROS 2, CalDAV calendar, reminders, MCP skills; code execution only in a sandbox.
- Constitution and drives; urges surfaced in words, internals hidden from the model.
- Multiple people: verified identity via an integrator, per-person isolation, CRM brain pass-through, delete-person.

## Prerequisites

- [ ] Open-source the repo (licence choice: AGPL core suggested; check secrets in history first).
- [ ] 2–3 minute video: conversation with emotion, a reminder/appointment concern, a light switched with approval, two callers isolated.
- [ ] One-command setup and a short evaluation (latency, a small memory benchmark, a few user ratings).
- [ ] Verify the CRM attributes claim name against a running CRM (`CRM_ATTRIBUTES_CLAIM`, see `enterprise/README.md`).
- [ ] Known gaps to state: console voice agent is owner-only; Docker sandbox tested only with mocks; POSIX fallback weaker; `audio/model.py` still has a hardcoded Gemini path worked around at startup.
