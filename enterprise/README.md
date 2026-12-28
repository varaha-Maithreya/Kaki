# Enterprise

Optional features for running Kaki as a service for other people. The personal agent does not need
anything in this folder: delete it and Kaki runs as before (Settings > Brain simply doesn't list the
CRM agent). Core talks to it only through `core/plugins.py`, and loads it lazily, so no CRM code is
imported unless the CRM brain is selected.

Per-person isolation (`core/people.py`, `core/person_scope.py`, `core/people_routes.py`) is *not* here.
It stays in the core because it is a safety requirement wherever memories live; see "Multiple people"
in [docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md#multiple-people-customer-service).

## What is in it

| Path | What |
|---|---|
| `enterprise/__init__.py` | The plug point core calls: provider list, brain factory, connectivity probe. Kept import-light. |
| `enterprise/crm/client.py` | `CrmAgentClient`: streaming client for the CRM's eve agent, HS256 bridge JWT. |
| `enterprise/crm/brain.py` | `CrmBrain`: hands the whole turn to the CRM eve agent, which owns persona, memory and tools. One agent session per (person, session). |
| `enterprise/crm/identity.py` | `caller_attributes()`: the caller as JWT attributes (caller identity pass-through). |
| `enterprise/crm/provider.py` | The "CRM agent" entry in Settings > Brain. |
| `enterprise/crm/agent/` | Where the [trycompai/crm](https://github.com/trycompai/crm) checkout belongs (git submodule path in `.gitmodules`, not populated by default). |

Tests are in `tests/enterprise/`.

## Multi-client use (with BotChat in mind)

One Kaki server can sit behind several clients (a web chat widget, a phone line, BotChat) that each
authenticate their users and tell Kaki who is talking, using the integrator key and `contact` fields
(see "Who is talking" in the main README). With the CRM brain every such person gets their own eve agent
session, and Kaki's own state for them stays isolated by the core.

## Caller identity pass-through

The bridge JWT is signed as the **integration**, never as the caller:

| Claim | Owner (unchanged) | Caller |
|---|---|---|
| `sub` | `kaki-web` | `kaki-bridge` (`CRM_BRIDGE_SUBJECT`) |
| `email` / `name` | `kaki@local` / `Kaki` | `kaki-bridge@local` (`CRM_BRIDGE_EMAIL`) / `Kaki` |
| `attributes` | none | `{"channel": "kaki", "contact_ref": "<person id>", "contact_id", "contact_email", "contact_phone", "contact_name"}` (only what the integrator supplied) |

The first turn of each session is also prefixed with one factual line written by Kaki (not by the caller):
who is calling, by verified identifier, and that this identity is fixed. A caller who types a fake copy of
that line has it neutralised before it is sent (`core/people.py`, `defang`).

### Unverified assumption: the attributes claim name

The CRM's eve channel `repFromCrm` verifies the HS256 token and builds the principal from `sub`; per the
integration notes it passes a `claims.attributes` map (string to string or string list) through as the
principal's attributes. We cannot modify or run the CRM from this repo and could not confirm the claim name
from eve's public docs, so **`attributes` is an assumption**. If your agent reads a different claim, set
`CRM_ATTRIBUTES_CLAIM` (it cannot be a registered claim such as `sub` or `aud`).

### What this does not do

The CRM agent was built for CRM staff ("reps"), not customers. Sending the caller's identity does not by
itself make it treat them as a customer: customer-safe tools, scoping its data access to the caller, and
looking up or creating the contact record from the attributes all need changes in a fork of
[trycompai/crm](https://github.com/trycompai/crm) (its `apps/agent` and `repFromCrm` channel). Until then,
keep the agent's tools and data read access at what you'd be happy for any caller to reach, and treat the
CRM side as outside the isolation Kaki provides. Kaki also cannot erase the CRM's own records of a
conversation; that is the CRM operator's job.

## How to enable

1. Run the CRM agent (the `apps/agent` of trycompai/crm, e.g. checked out at `enterprise/crm/agent`).
2. Set `AGENT_BRIDGE_SECRET` to the same value the agent uses (32+ bytes, e.g. `openssl rand -base64 32`),
   in `.env` or under Settings > Brain > CRM agent. With the secret in the environment, "crm" becomes the
   default brain, as before. Or set `KAKI_LLM_PROVIDER=crm`.
3. Optional: `CRM_AGENT_URL` (default `http://127.0.0.1:2000`), `CRM_APP_URL` (the CRM app a page may embed,
   default `http://127.0.0.1:3000`), `CRM_BRIDGE_SUBJECT`, `CRM_BRIDGE_EMAIL`, `CRM_ATTRIBUTES_CLAIM`.
   See the enterprise section of `.env.example`.
4. For callers, also configure the integrator key (`KAKI_INTEGRATOR_KEY`) as described in the main README.

If the folder is missing, selecting `crm` gives a friendly "optional enterprise package isn't installed"
message and everything else keeps working.

## Licence

This folder is licensed under the GNU AGPL v3 (see [LICENSE](LICENSE)), or alternatively under a commercial licence from the copyright holder (see [COMMERCIAL.md](COMMERCIAL.md)). The rest of the repository is Apache 2.0.
