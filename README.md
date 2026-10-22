# Kaki

Kaki is a real-time voice companion: a FastAPI server (`server.py`) with a browser UI, a pluggable
brain (Ollama, LM Studio, Gemini, OpenAI, Claude, Groq, OpenRouter, any OpenAI-compatible server,
or the CRM agent), the CSM-1B voice, an emotional model, and a long-term memory pyramid.

```bash
pip install -r requirements.txt
python server.py              # then open http://127.0.0.1:8000 and finish setup in the browser
python -m core.voice_agent    # or: the console voice agent (microphone + speakers)
```

Configuration lives in Settings in the browser (saved to `kaki_settings.json`), or in `.env` for
headless setups. `.env.example` lists every option.

## Tools: how Kaki acts

Kaki acts through a small set of structured tools (`tools/`). Each tool has a name, a description,
JSON-schema parameters, a handler, and a `requires_approval` flag. The brain sees the tools through
the provider's native tool/function calling (OpenAI-compatible servers and Anthropic), so it picks
a tool in the **same pass** that would otherwise just write a reply: no separate "classify the
request" call, and no code generation for things a tool already does. Models without tool support
fall back to plain chat (web) or a one-pass JSON tool choice (console agent).

| Tool(s) | What it does | Needs approval |
| --- | --- | --- |
| `ha_list_entities`, `ha_get_state` | Read Home Assistant devices and states | no |
| `ha_call_service` | Control devices: `light.turn_on`, `switch.turn_off`, `climate.set_temperature`... | **yes** |
| `mqtt_read` | Listen on an MQTT topic for a few seconds | no |
| `mqtt_publish` | Publish to an MQTT topic | **yes** |
| `ros2_read_topic` | Read the next message on a ROS 2 topic | no |
| `ros2_publish`, `ros2_call_service` | Command a robot | **yes** |
| `calendar_list_events` | Read your calendar (CalDAV) | no |
| `calendar_create_event` | Add an event | **yes** |
| `reminder_add`, `reminder_list`, `reminder_cancel` | Reminders that fire on time (saved in `data/reminders.json`) | no |
| `mcp_<server>_<tool>` | Tools from MCP servers you install | **yes**, unless listed as read-only |
| `run_python_task` | Last resort: write and run a script (only with `KAKI_ENABLE_CODE_EXEC=1`) | **yes**, shows the exact code |

An integration is only offered to the model once it's configured. The optional libraries
(`paho-mqtt`, `caldav`, `mcp`, `sentence-transformers`) are imported lazily, so Kaki starts without
them and tells you what to install when you switch a feature on.

### Safety model

- Anything that changes the physical world, sends a message, or runs code requires approval. That
  is the default for every new tool, so forgetting the flag fails closed.
- In the **console voice agent** you approve by typing `yes`. In the **web app** the action is
  queued and shown as a card with Approve / Deny (`GET /api/tools/pending`,
  `POST /api/tools/pending/{id}/approve`). The approved action runs with exactly the arguments
  you saw, once. Unapproved requests expire after 15 minutes.
- **Voice never counts as approval**: a TV or a recording could say "yes".
- You can pre-approve tools you trust, by name or by name plus a pattern on what they act on:
  `KAKI_TOOLS_AUTO_APPROVE=ha_call_service:light.*` approves lights but still asks about locks.
- Tool arguments come from the model, which could be steered by prompt injection in something it
  read, so the registry checks them against each tool's schema and every handler validates its
  own inputs (entity ids, topic names, ROS type names, iCalendar text...). Tool results go back to
  the model labelled as data, not instructions.
- The API is local-only (loopback, Host-header and cross-origin checks), like the rest of Kaki.

### Home Assistant (lights and IoT)

Kaki controls devices through Home Assistant's REST API, so any device Home Assistant supports
works and there are no device-specific integrations in Kaki.

1. In Home Assistant: your profile > Security > **Long-lived access tokens** > Create token.
2. Set `HA_URL=http://homeassistant.local:8123` and `HA_TOKEN=...` (or `tools.homeassistant` in
   `kaki_settings.json`).
3. Ask "turn on the kitchen lights" or "what's the temperature in the bedroom?".

### MQTT

`pip install paho-mqtt`, then set `MQTT_HOST` (and `MQTT_PORT`, `MQTT_USERNAME`, `MQTT_PASSWORD`,
`MQTT_TLS=1` as needed). Publishing to wildcard topics is refused.

### ROS 2

The bridge uses `rclpy`, which comes from your ROS 2 installation, not from pip. Start Kaki from a
shell where ROS 2 (and your workspace) is sourced:

```bash
source /opt/ros/jazzy/setup.bash
source ~/robot_ws/install/setup.bash     # if your messages live in a workspace
KAKI_ENABLE_ROS2=1 python server.py
```

Types are written `package/msg/Type` / `package/srv/Type` (e.g. `geometry_msgs/msg/Twist`,
`std_srvs/srv/Trigger`) and message fields as JSON.

### Calendar and reminders

Calendar uses CalDAV (`pip install caldav`): set `CALDAV_URL`, `CALDAV_USERNAME`, `CALDAV_PASSWORD`
and optionally `CALDAV_CALENDAR`. Works with Nextcloud, iCloud (`https://caldav.icloud.com` with an
app-specific password), Fastmail, Radicale and other CalDAV servers.

Reminders need no setup. They're saved to `data/reminders.json` and checked every few seconds; a
due reminder waits until Kaki finishes her current sentence, then is spoken by the console agent or
shown (and spoken by the browser) in the web app. Reminders that came due while Kaki was off fire
when she starts.

### MCP servers: installing new skills

Kaki is an MCP client (`pip install mcp`). Register servers in `kaki_settings.json`:

```json
{
  "tools": {
    "mcp_servers": [
      {"name": "files", "command": "npx",
       "args": ["-y", "@modelcontextprotocol/server-filesystem", "/home/me/Documents"],
       "read_only_tools": ["read_file", "list_directory"]},
      {"name": "search", "url": "https://example.com/mcp",
       "headers": {"Authorization": "Bearer ..."}}
    ]
  }
}
```

or as JSON in `KAKI_MCP_SERVERS` (inline, or a path to a file). At startup Kaki connects to each
server in the background, discovers its tools, and registers them as `mcp_<server>_<tool>`.
`GET /api/tools` shows each server's status. Notes:

- A stdio server is a program running with your permissions: only add servers you trust. It gets
  the MCP SDK's minimal environment (PATH, HOME...) plus its own `env`, never Kaki's API keys.
- Every MCP tool needs approval unless it's in that server's `read_only_tools` (or you set
  `"trust_read_only_hints": true` to trust the server's own read-only annotations).
- Tool descriptions are shown to the model labelled with the server they came from.

### Writing a tool

```python
from tools.registry import Tool

Tool("garage_status", "Is the garage door open?", handler=lambda args: read_sensor(),
     parameters={"type": "object", "properties": {}}, requires_approval=False)
```

Register it in `tools/__init__.py:build_registry`. Raise `tools.registry.ToolError(message, hint)`
for failures a person can fix; the hint is shown alongside the message.

## Memory embeddings

The memory pyramid (`memory/memory_pyramid.py`) uses `memory/embeddings.py`:

- With `pip install sentence-transformers` it uses a multilingual model that handles Telugu and
  English (`KAKI_EMBED_MODEL`, default `intfloat/multilingual-e5-small`, ~470 MB downloaded once;
  `BAAI/bge-m3` is stronger but ~2.2 GB).
- Without it, Kaki logs a warning and uses a deterministic hashing embedding (word and character
  n-grams hashed with `hashlib`): the same text gives the same vector in every process, so recall
  is stable across restarts, but it matches wording rather than meaning.

Set `KAKI_EMBED_BACKEND=hash` to force the fallback (the tests do).

## Emotion-gated memory

Kaki's emotion system (`emotion/`) used to change only her tone. Now it also changes what she
learns and how firmly she holds on to it. `memory/plastic_memory.py` is a fast associative memory
in which affect is the learning signal, in the way dopamine and other neuromodulators are in brains.
It runs next to the memory pyramid and doesn't replace it. It needs only numpy.

**Sparse codes, from the fruit fly.** In a fly's mushroom body, a few dozen smell channels fan out
through random wiring to about 2,000 Kenyon cells, and only around 5% of them fire for any one smell.
Kaki does the same with text. The embedding of a message goes through a fixed random wiring into
4,096 cells, and the 5% most active stay on (k-winners-take-all). Related messages switch on
overlapping cells and unrelated ones barely overlap, so a new memory disturbs old ones very little.
The wiring comes from a fixed seed, so a given text gets the same code in every process and after
every restart.

**A three-factor learning rule.** Each memory trace has a weight on each of its active cells. A
weight changes by *learning rate × pre (cell active) × post (this trace) × modulator*, which is
the dopamine-gated rule the fly uses:
- Salience comes from valence and from prediction error. A strongly positive or negative moment
  is encoded strongly, and so is a surprising one, even if it's emotionally neutral, the way
  surprise makes people remember things. Prediction error has three sources, in this order: the
  appraisal (its surprise score, or a clash of positive and negative feelings, the same signals
  `EmotionalMind` uses to fire `SimulatedBody.trigger_prediction_error`); a body prediction-error
  spike since the previous turn; and a confirmed contradiction of something Kaki already knew
  (see below). A near-neutral, unsurprising moment is encoded weakly. It's still stored, but it
  fades and gets pushed out first.
- High arousal and high surprise make memory more plastic. They raise the learning rate and soften
  resistance to change for that moment. When there's no appraisal at all, novelty (how little the
  message overlaps with anything stored) raises the learning rate. Novelty never counts as
  salience, because something new isn't necessarily surprising.
- When Kaki is calm (low arousal), learning runs at the normal rate.

**Viscosity: memories harden, and a shock softens them.** Every trace has a *viscosity*, which is
its resistance to change. Viscosity goes up each time the trace is used (recalled into a reply, or
said again) and each night of "sleep" it survives, more for salient or useful traces. Hardened
traces decay far more slowly: the decay rate is divided by 1 + 2 × viscosity. They also resist
being overwritten.

**Contradictions go through the memory pyramid's resolver.** When a new moment overlaps a stored
one enough (sharing at least 40% of its cells, a cheap pre-filter), the pair is judged by
`judge_memory_conflict` in `memory/memory_pyramid.py`. That's the same LLM prompt
`AxiomReconciler` uses for axioms, now a shared helper, and it runs on the helper LLM.
- "Same" reinforces the old trace.
- "Contradiction / growth" (as in "my favourite colour is red now") melts the old trace's
  viscosity, weakens the cells the two share, and supersedes it. A superseded value is never
  recalled again, even if its replacement is later forgotten. The update is stored with
  prediction-error salience and the resolver's "User used to X, but now Y" history.
- "Unrelated" stores the new moment normally.

The check runs only when that similarity threshold is crossed. Answers are cached, and calls are
rate-limited (one per 15 s, 30 per hour by default) and made outside the memory's lock. Without a
helper LLM, or when the rate limit is hit, a no-LLM heuristic decides instead: the content
disagrees and there's real surprise (appraised, or for keyed facts the disagreement itself).

A confirmed contradiction is also sent back to the body as `trigger_prediction_error`, so Kaki's
affect reflects it: memory to emotion and back to memory. Only the part that `EmotionalMind`
hasn't already fired for the same appraisal is sent, so nothing fires twice, and memory's own
spikes don't count as surprise on the next turn. A mild contradiction leaves a hardened memory
alone, while a confirmed one moves it. This is stress-softening, like a shear-thinning fluid.

**The pyramid and the plastic memory stay consistent.** When the plastic memory supersedes a
trace, the pyramid event linked to it is marked "(since updated)" in the pyramid's prompt. When
`AxiomReconciler` merges contradicting axioms, its `on_merge` listener does the reverse: the
plastic memory stores the merged truth and supersedes the traces that match the old axiom more
than the new one. The console agent now runs the reconciler on each new axiom; before this, it
was never called.

**Forgetting.** Weights decay over time. A trace that hasn't hardened halves in about 35 hours,
and a hardened one can last months. Traces too weak to matter are dropped. When the store is full
(2,000 traces by default), the weakest, least viscous, least salient trace is removed first.

**Sleep.** While Kaki is idle, the engine's background tick runs `consolidate()`, which replays
everything written or used since the last sleep. It merges near-duplicates and hardens traces by
how salient and how useful they were. It weakens traces that a contradiction superseded. It also
marks the memory-pyramid events linked to hardened traces as recently used, which keeps them from
being archived by the pyramid's forgetting curve. Sleep happens at most once every 30 minutes, only
after 2 minutes with no conversation, and never while a reply is streaming.

**Where it's wired in.** In the console voice agent (`core/voice_agent.py`), each user turn is
learned right after appraisal, using the current valence, arousal and surprise. What the memory
recalls goes into the CRM brain's prompt as an `<EMOTIONAL_MEMORY>` block next to the pyramid
context, and Kaki's reply is attached to the memory. In the web app, `LLMBrain` recalls into the
system prompt before each reply and learns the user's message afterwards, off the event loop. The
web path has no appraisal by default, so it uses the simulated body's current affect (mostly near
its resting state) and novelty as surprise. Set `KAKI_PLASTIC_APPRAISE=1` to score every web turn
with the helper LLM. That costs one extra call per turn, made after the reply. The CRM brain in
the web app manages its own memory, so this feature leaves it alone.

**Settings** (`.env`, or `"memory"` in `kaki_settings.json`; saved values win):

| Setting | Default | |
|---|---|---|
| `KAKI_PLASTIC_MEMORY` / `memory.emotion_gated` | on | `0` turns the feature off (no recall, no learning) |
| `KAKI_PLASTIC_CONSOLIDATE_MINUTES` / `memory.consolidate_minutes` | 30 | sleep at most this often |
| `KAKI_PLASTIC_IDLE_SECONDS` | 120 | quiet time required before sleeping |
| `KAKI_PLASTIC_CAPACITY` | 2000 | maximum traces kept |
| `KAKI_PLASTIC_PATH` | `data/plastic_memory.npz` | where it's saved (atomic writes) |
| `KAKI_PLASTIC_APPRAISE` | off | appraise web turns with the helper LLM |
| `KAKI_PLASTIC_RESOLVER_INTERVAL_SECONDS` | 15 | minimum time between contradiction checks |
| `KAKI_PLASTIC_RESOLVER_PER_HOUR` | 30 | contradiction checks per hour (`0` = heuristic only) |

The feature is on by default for four reasons: it keeps only what was said to Kaki, it stays on
this machine (`data/` is git-ignored), it adds nothing heavier than numpy, and its size is bounded.
To wipe it, delete `data/plastic_memory.npz`. If you change the embedding model, the stored text is
embedded again on the next start.

**Benchmark.** `python scripts/benchmark_plastic_memory.py` runs in about 25 s on a CPU. It feeds
a synthetic stream of keyed facts into stores of the same capacity. Some facts are emotionally
salient, some are rewritten later with no affect or surprise label, and chit-chat distractors
are mixed in. The stores are:
- (a) this memory, with an *oracle* resolver that answers from the synthetic ground truth. It's an
  upper bound for the LLM path, not a measurement of any LLM.
- (a) this memory with only the no-LLM fallback.
- (b) the same memory with a flat learning rate and no hardening.
- (c) a FIFO recency store.

With the oracle, (a) keeps 100% of old salient facts and gets 100% of their rewrites right. With
the fallback, it keeps 38% and gets 76% right. (b) and (c) keep 16-18%, and no condition returns
stale values any more (before this change, 10% did). The cost is on neutral facts. Old neutral
facts are kept 5% of the time with the oracle and 13% with the fallback, against 14-16% for (b)
and (c). Rewrites of neutral facts are right 13-20% of the time, against 44-53%. Neutral facts
are encoded weakly and are mostly evicted before their rewrite arrives, so there's nothing left to
contradict, and the update is just another weak, neutral moment. The fallback's word-overlap
heuristic also flags different facts with similar keys as contradictions. The script prints the
full table, followed by the table from before this change.

**Limitations.** This simulates affect steering memory. It isn't real emotion, and it never
retrains the LLM. All it does is choose which past moments are put in front of the model and how
long they're kept. The hashing fallback embedding matches wording rather than meaning, so install
`sentence-transformers` for real semantic recall. With a helper LLM, contradictions are judged by
the pyramid's resolver, so they're only as good as that model. A turn that crosses the similarity
threshold adds one LLM call, made inside the console agent's turn (in the web app it happens after
the reply). Without a helper LLM, the heuristic decides by overlap plus surprise, not by
understanding, so two different facts that are worded alike can be mistaken for an update.

## Tests

```bash
pip install pytest
python -m pytest tests/
```

Tests that need the GPU stack (torch, soundfile, CSM-1B) are skipped automatically when those
packages aren't installed. The tool tests mock Home Assistant, MQTT, ROS 2, CalDAV and the MCP SDK;
one MCP test runs a real stdio server when the `mcp` package is installed.
