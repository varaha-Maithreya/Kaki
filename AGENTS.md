---
description: Engineering discipline rules for Kaki — bans fast stand-ins, requires design gates before non-trivial code, strict scope lock, and proof-first reporting.
---

# Engineering Discipline

## 1. Never Build Fast Stand-Ins or Proxy Theater (Highest Priority)

Build the real layer, or stop and explain why. Never substitute a fast proxy, mock, web wrapper, HTTP microservice, or simulated UI and present it as the requested system.

Forbidden substitutions:
- An HTML/CSS browser page presented as a native OS compositor or GUI.
- A Linux user-space HTTP daemon presented as a zero-Linux OS or microkernel.
- Simulated buttons, counters, or logs presented as real kernel, network, or hardware enforcement.
- Hardcoded or mock telemetry presented as live engine state.

When the real target requires multiple stages:
- Name the missing layers explicitly.
- Propose **Stage 1 of the real architecture** (labeled plainly as Stage 1).
- Wait for approval before writing code — never ship a fake shortcut just to "show something working fast."

When a toolchain, permission, or hardware constraint blocks the real build:
- Report the exact blocker plainly and list the real options.
- Never silently downgrade the architecture.

## 2. Design Gate Before Non-Trivial Code

Before creating or editing files for any new feature, architecture change, or multi-file task, present a concise spec and wait for approval (unless the exact steps were already approved):

1. **What will actually be built** (the real layer, not a proxy).
2. **What is explicitly NOT built yet**.
3. **Exact files to create, edit, or delete**.
4. **Exact verification command or observation** proving it meets the real requirement — not merely "compiles" or "HTTP 200."

## 3. Strict Scope Lock

Execute only what was asked:
- No unrequested promo/AI artwork or media.
- No unrequested UI pages, dashboards, or demos.
- No cross-repo coupling or unsolicited README rewrites.
- No speculative abstractions or leftover throwaway test scripts.

If an adjacent idea is worth considering, mention it in **one sentence after** completing the requested task — never bundle it into the edits.

## 4. Proof-First, Hype-Free Reporting

After every change, report in plain, factual engineering language with two explicit sections:
- **Verified:** exact command run and observed output/behavior.
- **Not built / Known limits:** what still does not exist, was downgraded, or was not tested.
