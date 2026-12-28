(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const canvas = $("spatial-canvas");
  const ctx = canvas.getContext("2d");

  const KIND_COLORS = {
    memory: "#38f2ff",
    thought: "#a78bfa",
    surface: "#f7c948",
    intent: "#10f5a8",
    code: "#38bdf8",
    artifact: "#f472b6",
    tool_wasm: "#34d399",
  };

  const state = {
    camX: 0,
    camY: 0,
    zoom: 1,
    dragging: false,
    dragMoved: false,
    lastX: 0,
    lastY: 0,
    nodes: [],
    edges: [],
    highlightIds: new Set(),
    selectedId: null,
    health: null,
    events: [],
    pulses: [],
    stars: [],
    lastEventId: 0,
    toastTimer: null,
    sessionId: "canvas_" + Math.random().toString(16).slice(2, 10),
  };

  // Ambient void dust field
  for (let i = 0; i < 160; i++) {
    state.stars.push({
      x: (Math.random() - 0.5) * 2400,
      y: (Math.random() - 0.5) * 1600,
      r: 0.6 + Math.random() * 1.6,
      a: 0.14 + Math.random() * 0.42,
      z: 0.25 + Math.random() * 0.55,
    });
  }

  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.floor(window.innerWidth * dpr);
    canvas.height = Math.floor(window.innerHeight * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  window.addEventListener("resize", resize);
  resize();

  function toast(msg, ms = 3600) {
    const el = $("toast");
    if (state.toastTimer) clearTimeout(state.toastTimer);
    el.textContent = msg;
    el.classList.remove("hidden");
    if (ms > 0) {
      state.toastTimer = setTimeout(() => el.classList.add("hidden"), ms);
    }
  }

  function worldToScreen(wx, wy) {
    return [
      window.innerWidth / 2 + (wx + state.camX) * state.zoom,
      window.innerHeight / 2 + (wy + state.camY) * state.zoom,
    ];
  }

  function screenToWorld(sx, sy) {
    return [
      (sx - window.innerWidth / 2) / state.zoom - state.camX,
      (sy - window.innerHeight / 2) / state.zoom - state.camY,
    ];
  }

  function nodeRadius(n) {
    return n.ephemeral ? 34 : 30;
  }

  function spawnPulse(kind) {
    const angle = Math.random() * Math.PI * 2;
    state.pulses.push({
      kind,
      angle,
      t: 0,
      speed: kind === "horizon_drop" ? 0.024 : 0.016,
    });
  }

  function drawGrid(t) {
    const step = 90 * state.zoom;
    if (step < 14) return;
    const cx = window.innerWidth / 2 + state.camX * state.zoom;
    const cy = window.innerHeight / 2 + state.camY * state.zoom;
    const ox = ((cx % step) + step) % step;
    const oy = ((cy % step) + step) % step;

    ctx.strokeStyle = "rgba(56, 242, 255, 0.055)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let x = ox; x < window.innerWidth; x += step) {
      ctx.moveTo(x, 0);
      ctx.lineTo(x, window.innerHeight);
    }
    for (let y = oy; y < window.innerHeight; y += step) {
      ctx.moveTo(0, y);
      ctx.lineTo(window.innerWidth, y);
    }
    ctx.stroke();

    // Stars with subtle parallax
    for (const s of state.stars) {
      const px = window.innerWidth / 2 + (s.x + state.camX * s.z) * (0.6 + state.zoom * 0.4);
      const py = window.innerHeight / 2 + (s.y + state.camY * s.z) * (0.6 + state.zoom * 0.4);
      const tw = 0.7 + 0.3 * Math.sin(t * 0.001 + s.x);
      ctx.fillStyle = `rgba(190, 232, 255, ${(s.a * tw).toFixed(3)})`;
      ctx.beginPath();
      ctx.arc(px, py, s.r, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  function drawRealmGate(t) {
    const [cx, cy] = worldToScreen(0, 0);
    const outerR = 460 * state.zoom;
    const innerR = 395 * state.zoom;

    // Tier 1: Cryptographic Horizon (silent-drop geometric ring)
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(t * 0.00008);
    ctx.strokeStyle = "rgba(56, 242, 255, 0.24)";
    ctx.lineWidth = 1.5;
    ctx.setLineDash([12 * state.zoom, 10 * state.zoom]);
    ctx.beginPath();
    ctx.arc(0, 0, outerR, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);

    // Outer hex ticks
    ctx.strokeStyle = "rgba(56, 242, 255, 0.14)";
    for (let i = 0; i < 24; i++) {
      const a = (i / 24) * Math.PI * 2;
      ctx.beginPath();
      ctx.moveTo(Math.cos(a) * (outerR - 6 * state.zoom), Math.sin(a) * (outerR - 6 * state.zoom));
      ctx.lineTo(Math.cos(a) * (outerR + 8 * state.zoom), Math.sin(a) * (outerR + 8 * state.zoom));
      ctx.stroke();
    }
    ctx.restore();

    // Tier 2: Guardian Agent ring (golden halo)
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(-t * 0.00012);
    ctx.strokeStyle = "rgba(247, 201, 72, 0.22)";
    ctx.lineWidth = 1.25;
    ctx.setLineDash([4 * state.zoom, 14 * state.zoom]);
    ctx.beginPath();
    ctx.arc(0, 0, innerR, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();

    // Subtle perimeter labels
    if (state.zoom > 0.45) {
      ctx.fillStyle = "rgba(56, 242, 255, 0.45)";
      ctx.font = `${Math.max(9, Math.round(10 * state.zoom))}px ui-monospace, monospace`;
      ctx.textAlign = "center";
      ctx.fillText("CRYPTOGRAPHIC HORIZON · ML-KEM-768", cx, cy - outerR - 10 * state.zoom);
      ctx.fillStyle = "rgba(247, 201, 72, 0.5)";
      ctx.fillText("GUARDIAN AGENT · ML-DSA-65", cx, cy + innerR + 16 * state.zoom);
    }

    // Animated inbound packet pulses
    for (let i = state.pulses.length - 1; i >= 0; i--) {
      const p = state.pulses[i];
      p.t += p.speed;
      if (p.t >= 1) {
        state.pulses.splice(i, 1);
        continue;
      }
      const startR = outerR + 170 * state.zoom;
      let r;
      let col;
      let alpha = 1 - p.t;
      if (p.kind === "horizon_drop") {
        // Bounces/dissolves silently outside the Horizon ring
        const hit = outerR + 6 * state.zoom;
        r = p.t < 0.5 ? startR - (startR - hit) * (p.t * 2) : hit + (p.t - 0.5) * 90 * state.zoom;
        col = `rgba(148, 163, 184, ${alpha.toFixed(3)})`;
      } else if (p.kind === "guardian_quarantine") {
        const hit = innerR;
        r = p.t < 0.55 ? startR - (startR - hit) * (p.t / 0.55) : hit;
        col = `rgba(255, 71, 111, ${alpha.toFixed(3)})`;
      } else if (p.kind === "atomic_run") {
        r = innerR * (1 - p.t);
        col = `rgba(16, 245, 168, ${alpha.toFixed(3)})`;
      } else {
        r = startR * (1 - p.t);
        col = `rgba(247, 201, 72, ${alpha.toFixed(3)})`;
      }
      const px = cx + Math.cos(p.angle) * r;
      const py = cy + Math.sin(p.angle) * r;
      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.arc(px, py, (p.kind === "guardian_allow" ? 5 : 4) * Math.max(0.7, state.zoom), 0, Math.PI * 2);
      ctx.fill();
      if (p.t > 0.45 && p.kind !== "horizon_drop") {
        ctx.strokeStyle = col;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(px, py, (p.t - 0.45) * 34 * state.zoom, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
  }

  function drawEdges() {
    const byId = new Map(state.nodes.map((n) => [n.id, n]));
    for (const e of state.edges) {
      const a = byId.get(e.from);
      const b = byId.get(e.to);
      if (!a || !b) continue;
      const [ax, ay] = worldToScreen(a.pos[0], a.pos[1]);
      const [bx, by] = worldToScreen(b.pos[0], b.pos[1]);
      const active = state.selectedId === a.id || state.selectedId === b.id;
      ctx.strokeStyle =
        e.kind === "link"
          ? active
            ? "rgba(247, 201, 72, 0.85)"
            : "rgba(247, 201, 72, 0.36)"
          : active
          ? "rgba(56, 242, 255, 0.65)"
          : `rgba(56, 242, 255, ${(0.08 + (e.weight || 0.3) * 0.25).toFixed(3)})`;
      ctx.lineWidth = e.kind === "link" ? 1.8 : active ? 1.4 : 1;
      ctx.beginPath();
      const mx = (ax + bx) / 2;
      const my = (ay + by) / 2 - 22 * state.zoom;
      ctx.moveTo(ax, ay);
      ctx.quadraticCurveTo(mx, my, bx, by);
      ctx.stroke();
    }
  }

  function drawNodes(t) {
    const hasSearch = state.highlightIds.size > 0;
    for (const n of state.nodes) {
      const [sx, sy] = worldToScreen(n.pos[0], n.pos[1]);
      const r = nodeRadius(n) * state.zoom;
      const color = KIND_COLORS[n.kind] || "#38f2ff";
      const isSelected = n.id === state.selectedId;
      const dimmed = hasSearch && !state.highlightIds.has(n.id);
      const pulse = 1 + 0.045 * Math.sin(t * 0.002 + n.pos[0] * 0.02);

      ctx.save();
      ctx.globalAlpha = dimmed ? 0.22 : 1;

      // Ambient halo
      const grad = ctx.createRadialGradient(sx, sy, r * 0.1, sx, sy, r * 2.2 * pulse);
      grad.addColorStop(0, isSelected ? "rgba(255, 255, 255, 0.28)" : `${color}44`);
      grad.addColorStop(1, "rgba(0, 0, 0, 0)");
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(sx, sy, r * 2.2 * pulse, 0, Math.PI * 2);
      ctx.fill();

      // Core glass orb
      ctx.fillStyle = "rgba(6, 16, 34, 0.86)";
      ctx.strokeStyle = isSelected ? "#ffffff" : color;
      ctx.lineWidth = isSelected ? 2.4 : n.ephemeral ? 1.8 : 1.3;
      ctx.beginPath();
      ctx.arc(sx, sy, r * pulse, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      // Inner glyph ring
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(sx, sy, Math.max(3, r * 0.24), 0, Math.PI * 2);
      ctx.fill();

      // Labels
      if (state.zoom >= 0.48) {
        ctx.textAlign = "center";
        ctx.fillStyle = "#eaf7ff";
        ctx.font = `600 ${Math.max(10, Math.round(12 * state.zoom))}px system-ui, sans-serif`;
        const title = (n.title || "Node").length > 26 ? n.title.slice(0, 25) + "…" : n.title;
        ctx.fillText(title, sx, sy + r + 16 * state.zoom);

        ctx.fillStyle = color;
        ctx.font = `${Math.max(8, Math.round(9 * state.zoom))}px ui-monospace, monospace`;
        ctx.fillText((n.kind || "node").toUpperCase(), sx, sy + r + 29 * state.zoom);
      }
      ctx.restore();
    }
  }

  function render(t) {
    ctx.fillStyle = "#02050e";
    ctx.fillRect(0, 0, window.innerWidth, window.innerHeight);

    const bg = ctx.createRadialGradient(
      window.innerWidth / 2,
      window.innerHeight / 2,
      40,
      window.innerWidth / 2,
      window.innerHeight / 2,
      Math.max(window.innerWidth, window.innerHeight) * 0.72
    );
    bg.addColorStop(0, "rgba(10, 32, 62, 0.35)");
    bg.addColorStop(1, "rgba(2, 5, 14, 0)");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, window.innerWidth, window.innerHeight);

    drawGrid(t);
    drawRealmGate(t);
    drawEdges();
    drawNodes(t);
    requestAnimationFrame(render);
  }

  function renderInspector(node) {
    const panel = $("node-inspector");
    if (!node) {
      panel.classList.add("hidden");
      return;
    }
    $("ins-kind").textContent = `${(node.kind || "node").toUpperCase()}${node.ephemeral ? " · EPHEMERAL" : ""}`;
    $("ins-title").textContent = node.title || "Untitled";
    $("ins-id").textContent = (node.id || "").slice(0, 14);
    const body = $("ins-body");
    body.innerHTML = "";

    const p = document.createElement("p");
    p.className = "ins-text";
    p.textContent = node.content || node.content_preview || "";
    body.appendChild(p);

    const widgets = (node.ui_spec && Array.isArray(node.ui_spec.widgets)) ? node.ui_spec.widgets : [];
    for (const w of widgets) {
      const box = document.createElement("div");
      box.className = "widget";
      if (w.label) {
        const lbl = document.createElement("div");
        lbl.className = "widget-label";
        lbl.textContent = w.label;
        box.appendChild(lbl);
      }
      if (w.type === "list" || w.type === "checklist") {
        const ul = document.createElement("ul");
        ul.className = "widget-list";
        for (const it of w.items || []) {
          const li = document.createElement("li");
          li.textContent = w.type === "checklist" ? `✓ ${it}` : String(it);
          ul.appendChild(li);
        }
        box.appendChild(ul);
      } else if (w.type === "code") {
        const pre = document.createElement("pre");
        pre.className = "widget-code";
        pre.textContent = String(w.value || "");
        box.appendChild(pre);
      } else {
        const val = document.createElement("div");
        val.className = "widget-value";
        val.textContent = String(w.value || "");
        box.appendChild(val);
      }
      body.appendChild(box);
    }

    if (Array.isArray(node.tags) && node.tags.length) {
      const row = document.createElement("div");
      row.className = "tag-row";
      for (const tg of node.tags) {
        const s = document.createElement("span");
        s.className = "tag";
        s.textContent = `#${tg}`;
        row.appendChild(s);
      }
      body.appendChild(row);
    }
    panel.classList.remove("hidden");
  }

  function renderHealth(h) {
    state.health = h;
    const online = Boolean(h && h.ok);
    $("os-dot").classList.toggle("online", online);
    if (!online) {
      $("pqc-chip").textContent = "AgenOS · offline";
      return;
    }
    const pqc = h.pqc || {};
    $("pqc-chip").textContent = `PQC · ${(pqc.dsa_fp || "").slice(0, 8)}`;
    $("store-chip").textContent = `${(h.store && h.store.active_objects) || 0} objects`;
    const g = h.gate || {};
    $("k-drops").textContent = String(g.horizon_drops || 0);
    $("k-allows").textContent = String(g.guardian_allows || 0);
    $("k-quar").textContent = String(g.guardian_quarantines || 0);
    $("k-wasm").textContent = String(g.atomic_runs || 0);
    $("gate-meta").textContent =
      `Node: ${h.node_id}\nKEM: ${pqc.kem} (${pqc.kem_fp})\nDSA: ${pqc.dsa} (${pqc.dsa_fp})\nStore: ${pqc.store_cipher}`;
  }

  function renderEvents(events) {
    state.events = events || [];
    for (const ev of state.events) {
      if ((ev.id || 0) > state.lastEventId) {
        state.lastEventId = ev.id;
        if (["horizon_drop", "guardian_allow", "guardian_quarantine", "atomic_run"].includes(ev.kind)) {
          spawnPulse(ev.kind);
        }
      }
    }
    const log = $("gate-log");
    log.innerHTML = "";
    const recent = state.events.slice(-25).reverse();
    for (const ev of recent) {
      const div = document.createElement("div");
      div.className = `ev-item ${ev.kind || ""}`;
      const head = document.createElement("div");
      head.className = "ev-head";
      const s1 = document.createElement("span");
      s1.textContent = (ev.kind || "").toUpperCase();
      const s2 = document.createElement("span");
      s2.textContent = ev.source || "";
      head.append(s1, s2);
      const txt = document.createElement("div");
      txt.textContent = ev.detail || "";
      div.append(head, txt);
      log.appendChild(div);
    }
  }

  async function refreshAll() {
    try {
      const [hr, gr, er] = await Promise.all([
        fetch("/api/agenos/health"),
        fetch("/api/agenos/store/graph"),
        fetch("/api/agenos/events"),
      ]);
      if (hr.ok) renderHealth(await hr.json());
      else renderHealth(null);
      if (gr.ok) {
        const g = await gr.json();
        state.nodes = g.nodes || [];
        state.edges = g.edges || [];
      }
      if (er.ok) {
        const e = await er.json();
        renderEvents(e.events || []);
      }
    } catch (_) {
      renderHealth(null);
    }
  }

  async function selectNode(node) {
    state.selectedId = node ? node.id : null;
    if (!node) {
      renderInspector(null);
      return;
    }
    renderInspector(node);
    try {
      const r = await fetch(`/api/agenos/store/get/${encodeURIComponent(node.id)}`);
      if (r.ok) {
        const d = await r.json();
        if (d.object && state.selectedId === node.id) renderInspector(d.object);
      }
    } catch (_) {}
  }

  // Pan / Zoom / Hit-test
  canvas.addEventListener("pointerdown", (e) => {
    state.dragging = true;
    state.dragMoved = false;
    state.lastX = e.clientX;
    state.lastY = e.clientY;
    canvas.classList.add("dragging");
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!state.dragging) return;
    const dx = e.clientX - state.lastX;
    const dy = e.clientY - state.lastY;
    if (Math.abs(dx) + Math.abs(dy) > 3) state.dragMoved = true;
    state.camX += dx / state.zoom;
    state.camY += dy / state.zoom;
    state.lastX = e.clientX;
    state.lastY = e.clientY;
  });
  canvas.addEventListener("pointerup", (e) => {
    state.dragging = false;
    canvas.classList.remove("dragging");
    if (!state.dragMoved) {
      const [wx, wy] = screenToWorld(e.clientX, e.clientY);
      const hit = state.nodes.find((n) => Math.hypot(wx - n.pos[0], wy - n.pos[1]) <= nodeRadius(n) + 10);
      selectNode(hit || null);
    }
  });
  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.12 : 0.89;
      state.zoom = Math.max(0.32, Math.min(2.6, state.zoom * factor));
    },
    { passive: false }
  );

  $("btn-zoom-in").addEventListener("click", () => { state.zoom = Math.min(2.6, state.zoom * 1.18); });
  $("btn-zoom-out").addEventListener("click", () => { state.zoom = Math.max(0.32, state.zoom * 0.84); });
  $("btn-zoom-reset").addEventListener("click", () => { state.camX = 0; state.camY = 0; state.zoom = 1; });
  $("btn-ins-close").addEventListener("click", () => selectNode(null));
  $("btn-gate").addEventListener("click", () => $("gate-panel").classList.toggle("hidden"));
  $("btn-gate-close").addEventListener("click", () => $("gate-panel").classList.add("hidden"));

  $("btn-ins-dissolve").addEventListener("click", async () => {
    if (!state.selectedId) return;
    const id = state.selectedId;
    const r = await fetch(`/api/agenos/store/dissolve/${encodeURIComponent(id)}`, { method: "POST" });
    if (r.ok) {
      toast("Node dissolved from spatial canvas.");
      selectNode(null);
      await refreshAll();
    }
  });

  async function simulateGate(kind) {
    const srcMap = { bot: "scanner-45.82.x", peer: "trusted-peer.mesh", threat: "untrusted-payload" };
    const r = await fetch("/api/agenos/gate/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ kind, source: srcMap[kind] || "peer" }),
    });
    if (r.ok) {
      const d = await r.json();
      toast(d.detail || kind);
      await refreshAll();
    }
  }
  $("sim-bot").addEventListener("click", () => simulateGate("bot"));
  $("sim-peer").addEventListener("click", () => simulateGate("peer"));
  $("sim-threat").addEventListener("click", () => simulateGate("threat"));

  $("btn-snap").addEventListener("click", async () => {
    const r = await fetch("/api/agenos/snap/create", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ label: `canvas-${new Date().toLocaleTimeString()}` }),
    });
    if (r.ok) {
      const d = await r.json();
      toast(`Snapshot created: ${(d.snapshot && d.snapshot.id) || "ok"}`);
      await refreshAll();
    }
  });

  $("btn-wasm").addEventListener("click", async () => {
    const r = await fetch("/api/agenos/atomic/demo", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ a: 21, b: 21 }),
    });
    if (r.ok) {
      const d = await r.json();
      toast(`WASM Atomic add(21,21)=${(d.results || [])[0]} · fuel=${d.fuel_used} · ML-DSA-65 burned`);
      await refreshAll();
    }
  });

  let searchTimer = null;
  $("search-input").addEventListener("input", () => {
    if (searchTimer) clearTimeout(searchTimer);
    searchTimer = setTimeout(async () => {
      const q = $("search-input").value.trim();
      if (!q) {
        state.highlightIds.clear();
        return;
      }
      const r = await fetch("/api/agenos/store/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: q, top_k: 6 }),
      });
      if (r.ok) {
        const d = await r.json();
        state.highlightIds = new Set((d.results || []).filter((x) => x.score > 0.15).map((x) => x.id));
      }
    }, 180);
  });

  // Intent Bar -> materialize ephemeral node + optionally stream Kaki reply into it!
  $("intent-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const text = $("intent-input").value.trim();
    if (!text) return;
    $("intent-input").value = "";
    const askKaki = $("intent-ask-kaki").checked;
    toast("Materializing intent node…");

    const putRes = await fetch("/api/agenos/store/put", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        kind: "intent",
        title: text.slice(0, 48),
        content: askKaki ? `${text}\n\n(Kaki thinking…)` : text,
        tags: ["intent", "canvas"],
        ephemeral: true,
        ui_spec: {
          widgets: [{ type: "status", label: "Intent", value: askKaki ? "Routing to Kaki…" : "Pinned on canvas" }],
        },
      }),
    });
    if (!putRes.ok) {
      toast("AgenOS store unavailable.");
      return;
    }
    const putData = await putRes.json();
    const node = putData.object;
    await refreshAll();
    if (node) {
      state.selectedId = node.id;
      renderInspector(node);
    }

    if (!askKaki) return;
    let reply = "";
    try {
      const resp = await fetch("/api/stream_chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, session_id: state.sessionId }),
      });
      if (!resp.ok || !resp.body) {
        toast("Kaki stream unavailable.");
        return;
      }
      const reader = resp.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const parts = buf.split("\n\n");
        buf = parts.pop() || "";
        for (const chunk of parts) {
          for (const line of chunk.split("\n")) {
            if (!line.startsWith("data: ")) continue;
            try {
              const ev = JSON.parse(line.slice(6));
              if (ev.type === "text" && ev.text) {
                reply += (reply ? " " : "") + ev.text;
                if (node) {
                  renderInspector({
                    ...node,
                    content: `${text}\n\nKaki: ${reply}`,
                    ui_spec: { widgets: [{ type: "status", label: "Kaki Reply", value: reply.slice(0, 220) }] },
                  });
                }
              } else if (ev.type === "status" && ev.text) {
                toast(ev.text, 2200);
              }
            } catch (_) {}
          }
        }
      }
      if (reply && node) {
        await fetch("/api/agenos/store/put", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            kind: "intent",
            title: text.slice(0, 48),
            content: `${text}\n\nKaki: ${reply}`,
            tags: ["intent", "kaki"],
            ephemeral: true,
            ui_spec: { widgets: [{ type: "status", label: "Kaki Reply", value: reply.slice(0, 220) }] },
          }),
        });
      }
      await refreshAll();
    } catch (_) {
      toast("Kaki request interrupted.");
    }
  });

  refreshAll();
  setInterval(refreshAll, 3000);
  requestAnimationFrame(render);
})();
