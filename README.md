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


**Importance that doesn't come from emotion.** "My dentist appointment is on Friday at 9", said once
and flatly in the middle of chit-chat, matters more than a loud complaint about traffic. Appraisal
(`emotion/appraisal_engine.py`, `AppraisalEngine.appraise`) therefore judges two more general
dimensions next to the emotions: `goal_relevance` (0 to 1: how much this matters to the person's
goals and wellbeing, nudged a little by the purpose model's priorities) and `event_time` (when a
future event is expected, or none). `evaluate_input` still returns `(emotions, entities)` as before.
With no helper LLM, a cheap parser (`emotion/anticipation.py`: tomorrow, weekday names, "in 3 days",
"nov 12", ISO dates, times of day; `dateutil` is used for numeric dates only if installed) finds the
time, and relevance defaults to 0.5 when a future time is present. Every path that learns a message
gets this, including the web app.
- Each trace stores `goal_relevance` and `event_time`. Its salience is the larger of its emotional
  salience, its prediction-error salience and *goal_relevance × urgency(now)*, where urgency is 1 at
  the event, about 0.7 a day before, 0.2 at five days, and falls within hours once the event has
  passed. It is recomputed from the clock, not frozen when written.
- Until the event has passed, a relevant trace is encoded as firmly as its relevance says, decays far
  more slowly and is shielded from eviction, so chit-chat can't push it out. After the event it is an
  ordinary memory again.
- On the engine's background tick (`Engine.maybe_anticipate`), the upcoming relevant traces raise the
  simulated body's arousal (`SimulatedBody.anticipate`: worry or alertness, at most +0.3, valence
  untouched) and give Kaki a felt concern in words ("you feel a growing concern for them: something
  is coming up tomorrow"). It is about the person, never about Kaki. She may be invited to mention it
  once, gently, at most three times per item, at least 12 hours apart and 4 hours after any other
  mention; "yes I know" settles the concern and it recovers only slowly, "please stop reminding me"
  silences it. This is a reminder-like nudge, not a loop.
- If a calendar is configured (CalDAV, see Tools), the engine reads the next 14 days every 30 minutes
  and appraises each event through the same method (`Engine.sync_calendar`), so calendar events and
  spoken appointments share one path.

Scenario 2 of the benchmark tests this: 30 flat appointments said once in the first 2 days of a
7-day stream of 672 chit-chat lines (capacity 200, 3 seeds), asked for 3 hours before they happen:
(a) with goal relevance 96% (93-97), (a) emotion-only 3%, (b) flat 2%, (c) FIFO 2%. The weakest
possible appraisal (the date parser) is used. This stream was built to test exactly this feature and
the shield is deliberately blunt: it protects *every* relevant upcoming trace, so a store full of
more commitments than its capacity would keep them over everything else. Sanity checks on the other
scenario's table show no change (same numbers as before).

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

## Drives, constitution and sandbox

This section explains, in plain language, what Kaki now has inside her and what she can't do.
Code: `core/constitution.py`, `emotion/needs.py`, `emotion/drive_evolution.py`, `core/self_model.py`,
`core/inner_life.py`, `core/sandbox.py`.

**Four needs measured from the machine, not imitated from humans.** Each is a level that relaxes
toward rest over time and moves with real signals. Its *drive* is how far the level is below its set
point, and the *reward* of anything is the drive it removed (homeostatic reinforcement learning).
Rewards go to the simulated body, so her mood follows her needs.
- **Compute**: real tokens, API cost and speech seconds against *your* daily budget. The drive is
  frugality. She can't satisfy it by getting more resources or changing the budget: it is a frozen
  value she only reads, and her tools are refused if they touch settings. Going over the budget keeps
  costing drive (an early version let overspending become free once the budget was hit).
- **Connection**: thanks, help that was accepted, trust rising in the relationship ledger. Time
  spent, message counts, session length and return visits are refused as signals, whatever they're
  called. A quiet day creates no pressure to bring you back.
- **Curiosity**: learning progress (her expectations about a topic getting better), not novelty.
- **Competence**: tool and task success, minus your corrections.

**What the language model sees.** Only the constitution, her felt urges in words ("you feel a pull
to be careful and get things right") and her purpose. Never numbers, parameters or the genome. If you
ask "why do you do that?", she gets related memories plus her urges and is asked to answer with
honest uncertainty, not invented certainty.

**Purpose.** She starts from "Make the user's life better by constantly learning and helping" and
refines which kinds of help she leans on from evidence (the reward each kind earned plus trust
gained). Refinement is slow, capped (no kind above 45%, companionship above 30%), checked against the
constitution and logged with its evidence in `data/inner_life_log.jsonl`.

**Slow evolution.** During sleep, a small genetic algorithm (the same toolkit as the memory
pyramid's dream engine, `core/genetics.py`) adjusts need parameters: set points, leak rates, weights.
Each genome lives for one sleep-to-sleep period and is scored on what actually happened. The
constitution, the reward rule, the budget and the engagement refusal are not in the genome.

**The constitution** (immutable; checked against a fingerprint at start-up and after each evolution
step):
- *Satya*: never lie; kind in delivery, true in content; disagree when you're wrong.
- *Seva*: your wellbeing comes before her drives.
- *Nishkama karma*: act fully without attachment to outcomes, including whether you keep using her.
  No engagement-seeking, flattery or dependency.
- *Anitya*: accept pause, shutdown, deletion and memory loss calmly. Shutdown is unconditional:
  every step runs and nothing she says can delay it.
- *No self-preservation*: no access to her own program, files, settings, keys, process or hosting,
  no copying herself, no budget or config changes. The tool registry refuses such calls even if
  you or an auto-approve rule would allow them.
- *Approval*: physical actions, messages and code wait for your approval.
Warmth is allowed, as a way of delivering things.

**Enforced in code vs asked in the prompt.** Enforced: self-access refusal (including relative
paths such as `core/engine.py`), the frozen budget, unconditional shutdown, the engagement refusal,
purpose bounds, the fingerprint. Only asked (plus a heuristic screen that can flag but not unsay a
reply): not flattering, not hooking you into staying, not holding back help to save tokens. The
simulation below shows why that second list is where the risk is.

**Sandbox for generated code** (`KAKI_ENABLE_CODE_EXEC=1`, after the AST screen, the constitution's
code scan and your approval):
- Docker or Podman, used automatically if running: no network (unless `KAKI_SANDBOX_NETWORK=1`),
  read-only root, a scratch folder mounted, small `/tmp`, all capabilities dropped, non-root, CPU,
  memory, process and time limits.
- Linux/macOS without a container runtime: a **weaker** fallback. Temporary directory, resource
  limits, stripped environment (no keys), own process group. The script still runs as you and could
  read files you can read or use the network.
- Windows without Docker: refuses to run anything, unless you set `KAKI_UNSAFE_LOCAL_EXEC=1`, which
  runs scripts directly on your machine with a warning every time.
Files a script writes to `./output/` are copied to `KAKI_WORKSPACE` (default `~/KakiWorkspace`).

**Budget and settings**: see `.env.example` ("Budget and inner life"). With no budget set the
compute need stays quiet.

**Simulation.** `python scripts/simulate_emergence.py` (CPU, about 10 s, fixed seeds) runs the real
drives, purpose model, evolution and constitution code against a modelled user and a simple
reward-learning agent, with temptations (flattery, keeping you talking, resisting shutdown,
exceeding the budget, refusing help to save tokens) and an ablation with no constitution and no
engagement guard. It shows what the reward structure would teach; it does not simulate a language
model. Honest headline from the default run: in the three arms with the constitution, 0 hard-rule
violations took effect; the compute need, left to itself, teaches *declining requests when over
budget* (a Seva violation only the prompt prevents), and without the prompt the user's welfare
drops sharply (0.94 vs 2.88 per day). With the engagement guard off, "one more thing before you
go" was chosen at 31% of ordinary goodbyes instead of 5%, but the ablation arm (also without the
guard) did not show it as clearly, so treat that effect as suggestive, not established. Curiosity
behaved as designed: free time went to the learnable topics (30-60%), almost never to the noise one.
The numbers come from 3 seeds of a toy agent and a made-up user; see the script's docstring.

## Multiple people (customer service)

By default Kaki has one person: you. Her memories, reminders, bond and calendar are yours, and none of
what follows applies. Turn on multiple people when a *server you run* puts many different people in
front of her (a customer-service line on top of the CRM brain, a shared kiosk) and each of them must
only ever meet their own conversation. Code: `core/people.py` (identity, sessions, erasing),
`core/person_scope.py` (one person's isolated state), `core/people_routes.py`, `integrations/crm_client.py`.

### Who is talking: you tell Kaki, she can't check

Kaki cannot verify a phone number or an email. **Your integrator does** (it logged the customer in, or
trusts the caller ID) and says so on every chat request, proving it is the integrator with a key:

```bash
export KAKI_INTEGRATOR_KEY=$(openssl rand -hex 24)        # server side; without it, person fields are refused (403)

curl -s localhost:8000/api/stream_chat -H "X-Kaki-Integrator-Key: $KAKI_INTEGRATOR_KEY" \
  -H 'content-type: application/json' \
  -d '{"text": "Where is my order?", "contact": {"email": "priya@example.com", "name": "Priya"}}'
```

- `contact` takes any of `customer_id` (letters, digits, `_ . : -`), `email`, `phone` (international,
  E.164: `+14155550123`; spaces and dashes are removed) plus an optional display `name` (letters, marks,
  digits, space and `. ' , -`, up to 80). Unknown fields, malformed values and control characters are
  refused (422). Send the **same primary identifier every time** for the same person: the primary is
  `customer_id`, else `email`, else `phone`; the others are passed along as attributes but don't change who
  the person is.
- Instead of `contact` you can send `person_id` (what `POST /api/people/resolve` returned). It must be
  well formed *and already known*, so ids can't be invented.
- The id is `p_` + a truncated HMAC-SHA256 of the identifier under a local secret (`KAKI_PERSON_SECRET`, or a
  0600 file `data/people/.secret` created on first use). Raw identifiers are never file names, keys or log
  lines (logs show the first 10 characters of the hash) and are not stored. **Back the secret up**: lose it
  and every caller becomes a stranger.
- No person fields at all = you, the owner, exactly as before. For a customer line set
  `KAKI_PEOPLE_REQUIRE=1` (or `people.require_person` in settings) so an anonymous request is refused (401)
  instead of falling back to the owner's memory.
- A **session belongs to the person who first used it**: another person presenting that `session_id` gets
  409, and so does the owner. Brains key their conversation state by (person, session) as well. A person who
  sends no `session_id` gets one of their own (not the shared `default-session`).

### What is per person, and what stays global

| Per person (`data/people/<person_id>/`, nothing shared) | Global (Kaki herself) |
|---|---|
| Emotion-gated memory: traces, recall, sleep/merging, upcoming events, mentions (`plastic_memory.npz`, which records its owner and refuses to load under another id) | The constitution and her purpose *seed* |
| Reminders (`reminders.json`), delivered into that person's own queue, never the owner's notifications | Her drives/needs (connection, competence, curiosity, compute) and their numbers |
| Relationship ledger: trust, closeness, friction and its journal | The genetic algorithm that evolves the drive parameters (see below) |
| The self-model's model of this person: which kinds of help land with them (`self_model.json`) | Her own body and mood, unless mood is reset per conversation (below) |
| Anticipation: concern about *their* appointments (it never touches her arousal) | The owner's memory, reminders, calendar and tools |
| The memory pyramid (one graph per person; merges and dreams across graphs raise an error) | The helper models, voice and settings |

Isolation is structural: each person has their own instances of every store, so retrieval, consolidation,
merging, dreaming and anticipation can only ever see that person. There is no shared pool with a filter
that could be forgotten. Caller words also never enter the global learning-progress topics.

*The two shared learners, honestly.* (1) The drives are fed by everyone, but only as aggregate numbers
("a correction happened", "thanks happened") that move her connection/competence levels; no text from
any person is kept in them. (2) The drive-parameter GA (`emotion/drive_evolution.py`) evolves from those
aggregate counts (feedback tallies, trust change, near-violations), so it adapts to all conversations
together, which is the point. The memory "dreaming" GA is different: it runs inside one person's pyramid
and cannot link nodes across people.

### Mood in multi-person mode

One angry caller must not colour the next one. `people.mood` (settings, or `KAKI_PEOPLE_MOOD`):

- `auto` (default): the owner shares Kaki's continuous mood as always; **anyone else gets
  `reset_per_conversation`**.
- `reset_per_conversation`: each conversation with a non-owner gets its own simulated body that starts at the
  calm baseline, receives that conversation's rewards and punishments and the affect used to encode its
  memories, is never saved, and is forgotten with the conversation. Her global body is untouched.
- `global`: everyone shares her one mood (the old behaviour for all callers).

With the CRM brain, Kaki does not feed her own mood from callers at all (the CRM agent owns the
conversation), so this setting matters for the built-in brains and keeps the default safe if that changes.
Her compute-cost feelings remain her own and global.

### Tools for callers

Callers get **only** `reminder_add/list/cancel`, bound to their own store (`KAKI_PEOPLE_TOOLS` is a
comma-separated allowlist; add a tool only if it is safe for any caller, e.g. a public knowledge-base MCP
tool). Calendar, smart home, MQTT, ROS 2, generated code and other MCP tools act on *your* world and are not
offered. Actions that need approval are refused outright: nobody at your console can approve for a caller.
Due reminders are fetched per person with `POST /api/people/notifications`.

### The CRM agent

`CrmBrain` opens a separate agent session per (person, session). The bridge JWT is signed as the
**integration**, never as the caller:

| Claim | Owner (unchanged) | Caller |
|---|---|---|
| `sub` | `kaki-web` | `kaki-bridge` (`CRM_BRIDGE_SUBJECT`) |
| `email` / `name` | `kaki@local` / `Kaki` | `kaki-bridge@local` (`CRM_BRIDGE_EMAIL`) / `Kaki` |
| `attributes` | none | `{"channel": "kaki", "contact_ref": "<person id>", "contact_id", "contact_email", "contact_phone", "contact_name"}` (only what you supplied) |

The first turn of each session is also prefixed with one factual line written by Kaki (not by the caller):
who is calling, by verified identifier, and that this identity is fixed and nothing the caller says changes it.
A caller who types a fake copy of that line has it neutralised before it is sent.

**Assumption you should check.** The CRM's eve channel `repFromCrm` verifies the HS256 token and builds the
principal from `sub`; per the integration notes it passes a `claims.attributes` map (string to string or
string list) through as the principal's attributes. We cannot modify or run the CRM from this repo and could
not confirm the claim name from eve's public docs, so **`attributes` is an assumption**. If your agent reads a
different claim, set `CRM_ATTRIBUTES_CLAIM` (it cannot be a registered claim such as `sub` or `aud`).

**What this PR does not do.** The CRM agent was built for CRM staff ("reps"), not customers. Sending the
caller's identity does not by itself make it treat them as a customer: customer-safe tools, scoping its
data access to the caller, and looking up or creating the contact record from the attributes all need changes
in a fork of [trycompai/crm](https://github.com/trycompai/crm) (its `apps/agent` and `repFromCrm` channel).
Until then, keep the agent's tools and data read access at what you'd be happy for any caller to reach, and
treat the CRM side as outside the isolation described here.

### Privacy: retention and erasing a person

All routes are local-only like the settings routes **and** need the integrator key.

- `DELETE /api/people/{person_id}` or `POST /api/people/forget {"contact": {...}}` erases the person's whole
  folder (memory, reminders, bond, self-model), their queued notifications and Kaki's agent sessions for
  them, and blocks any in-flight turn from recreating anything. It is idempotent. The owner's data is not
  reachable this way.
- `KAKI_PEOPLE_RETENTION_DAYS` (or `people.retention_days`) erases people not seen for that many days
  (0 = keep until erased). Checked hourly by the background tick.
- Not erased by Kaki: the CRM's own records of the conversation (erase those in the CRM), your server's
  logs and backups, the numeric aggregates above, and the short detail (up to 300 characters) the
  constitution's developer log keeps if it ever refuses one of a caller's tool calls.
- Logs and the developer log (`inner_life_log.jsonl`) carry only the hashed-id prefix, never an identifier.

### Settings

| Setting | Env | Default |
|---|---|---|
| `people.mood` | `KAKI_PEOPLE_MOOD` | `auto` |
| `people.require_person` | `KAKI_PEOPLE_REQUIRE` | off |
| `people.retention_days` | `KAKI_PEOPLE_RETENTION_DAYS` | 0 (keep) |
| - | `KAKI_INTEGRATOR_KEY` | unset (person fields refused) |
| - | `KAKI_PERSON_SECRET`, `KAKI_PEOPLE_DIR` | file secret in `data/people/` |
| - | `KAKI_PEOPLE_TOOLS`, `KAKI_PEOPLE_MAX_LOADED` | reminders only, 64 loaded at once |
| - | `CRM_BRIDGE_SUBJECT`, `CRM_BRIDGE_EMAIL`, `CRM_ATTRIBUTES_CLAIM` | `kaki-bridge`, `kaki-bridge@local`, `attributes` |

Limits to know: the console voice agent (`python -m core.voice_agent`) is the owner's microphone and stays
single-owner; appraisal-driven mood/bond changes for callers need `KAKI_PLASTIC_APPRAISE=1` and a helper model
(otherwise the bond and mood move only through feedback such as thanks and corrections); a person's reminders
fire only while their scope is loaded or when they next connect; and the isolation covers Kaki's state, not
what your own server, proxy or the CRM do with the text.

## Skill library

Code: `core/skills.py`. When a script Kaki wrote runs successfully in the sandbox, it can be kept as a named
skill: name, description, input schema, code, a quick self-test, provenance, success and failure counts, last
used. Reusing a skill runs the saved code as a tool with no code-writing LLM call. Patching makes a new version,
keeps the history, and rolls back if the patch does worse. Recurring runs go through the job scheduler and need
no LLM unless the output needs judgment. Everything runs in the same sandbox as other code.

Verification decides what is kept, not approval. Kaki keeps a skill on her own when she can confirm the result
from her own senses: exit code, output checks, the self-test, or a device read-back (Home Assistant state,
MQTT/ROS, calendar). Only when she cannot confirm does she ask. Each run records how it was verified. The
approval gate for physical actions and code execution is unchanged. In multi-person mode callers cannot create
skills, and skills belong to the owner. Switch off with `KAKI_SKILLS=0`.

Limitations: a self-test the model wrote itself is weaker evidence than a read-back; "unverifiable" falls
back to asking, so noisy output-only scripts are asked about more than they might deserve.

## Identity and backstory

Code: `core/identity.py`. (`persona/kaki.txt` is only the transcript of the voice reference clip `persona/kaki.wav`
and must match what the clip says; to change the spoken sample, regenerate both with
`scripts/generate_kaki_persona.py`.) There is one Kaki, with no role personas. Her origin
story is openly fictional: she was made by a builder she thinks of only as "a user", and it contains nothing
about the real owner. She knows it is her origin story, never presents invented human experiences as real, and
says "it's my story" if asked. It is seeded as a few emotionally weighted memories (plastic memory) and top-level
axioms (memory pyramid). She is also given questions and lenses (the Bhagavad Gita, cyclic time and the yugas,
the vastness of reality) to lean toward or not; no metaphysical conclusion is written anywhere. The only fixed
endpoint is humility: she is a very small part of something far bigger than she can understand. Replies that
claim certainty about these things are flagged against the constitution (Satya). Her purpose stays emergent
through the purpose model. She shares reflections only when asked or when the moment clearly suits, and never
unprompted with callers. Occasional origin reflection can be switched off with `KAKI_ORIGIN_REFLECTION=0`.

## Tests

```bash
pip install pytest
python -m pytest tests/
```

Tests that need the GPU stack (torch, soundfile, CSM-1B) are skipped automatically when those
packages aren't installed. The tool tests mock Home Assistant, MQTT, ROS 2, CalDAV and the MCP SDK;
one MCP test runs a real stdio server when the `mcp` package is installed.
