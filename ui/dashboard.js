(() => {
  const $ = (id) => document.getElementById(id);

  const sessionId = `dash_${Math.random().toString(36).slice(2, 10)}${Date.now().toString(36).slice(-4)}`;

  const state = {
    agentName: "jasmine",
    sessionId,
    useWavFallback: false,
    terminals: new Map(),
    openPopups: new Set(),
    pinnedPopups: new Set(),
    popupTimers: new Map(),
    browserOpen: false,
    browserHiddenByUser: false,
    browserPollTimer: null,
    emotion: {
      affect: { valence: 0.1, arousal: -0.2, anticipation: 0 },
      emotions: {},
      inner: { levels: {} },
      urges: [],
      usage: {},
      memory_count: 0,
    },
    pulseEnergy: 0,
    micLevel: 0,
    isRecording: false,
    isTranscribing: false,
    audioCtx: null,
    activeSources: new Set(),
    nextPlayAt: 0,
    replyHideTimer: null,
  };

  function esc(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtTokens(n) {
    const v = Number(n || 0);
    if (v >= 1_000_000) return `${(v / 1_000_000).toFixed(2)}M`;
    if (v >= 1_000) return `${(v / 1_000).toFixed(1)}k`;
    return String(Math.round(v));
  }

  function dominantEmotionColor(em) {
    const emotions = (em && em.emotions) || {};
    const palette = {
      joy: 0x10b981,
      affection: 0xa78bfa,
      surprise: 0x00e5ff,
      sadness: 0x3b82f6,
      fear: 0xf59e0b,
      anger: 0xf43f5e,
    };
    let best = null;
    let bestVal = 0.04;
    for (const [k, v] of Object.entries(emotions)) {
      const n = Number(v || 0);
      if (n > bestVal && palette[k]) {
        bestVal = n;
        best = palette[k];
      }
    }
    if (best !== null) return best;
    const val = Number(((em && em.affect) || {}).valence || 0);
    if (val > 0.3) return 0x22d3ee;
    if (val < -0.2) return 0xf43f5e;
    return 0x00e5ff;
  }

  // ---- 3D Three.js JARVIS Core (with graceful 2D fallback) ----
  const holo = { triggerShockwave: () => {} };

  function init3D() {
    const canvas = $("jarvis-canvas");
    if (!window.THREE) {
      initFallback2D(canvas);
      return;
    }
    const THREE = window.THREE;
    let renderer;
    try {
      renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
    } catch (_) {
      initFallback2D(canvas);
      return;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setClearColor(0x03060c, 1);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(48, window.innerWidth / window.innerHeight, 0.1, 100);
    camera.position.z = 5.4;

    const root = new THREE.Group();
    scene.add(root);

    const baseColor = new THREE.Color(0x00e5ff);
    const targetColor = new THREE.Color(0x00e5ff);

    // Inner glowing energy sphere
    const innerGeo = new THREE.SphereGeometry(0.62, 32, 32);
    const innerMat = new THREE.MeshBasicMaterial({
      color: baseColor.clone(),
      transparent: true,
      opacity: 0.24,
      blending: THREE.AdditiveBlending,
    });
    const innerSphere = new THREE.Mesh(innerGeo, innerMat);
    root.add(innerSphere);

    // Primary wireframe icosahedron core
    const icoGeo = new THREE.IcosahedronGeometry(1.02, 1);
    const icoMat = new THREE.MeshBasicMaterial({
      color: baseColor.clone(),
      wireframe: true,
      transparent: true,
      opacity: 0.72,
      blending: THREE.AdditiveBlending,
    });
    const icoMesh = new THREE.Mesh(icoGeo, icoMat);
    root.add(icoMesh);

    // Outer crystalline wireframe shell
    const outerGeo = new THREE.IcosahedronGeometry(1.42, 0);
    const outerMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      wireframe: true,
      transparent: true,
      opacity: 0.18,
      blending: THREE.AdditiveBlending,
    });
    const outerShell = new THREE.Mesh(outerGeo, outerMat);
    root.add(outerShell);

    // 3 counter-rotating gyroscope rings
    const rings = [];
    const ringSpecs = [
      { r: 1.62, tube: 0.012, rx: Math.PI / 2.2, ry: 0.2, op: 0.55 },
      { r: 1.92, tube: 0.008, rx: 0.9, ry: Math.PI / 3, op: 0.36 },
      { r: 2.24, tube: 0.007, rx: -0.65, ry: 0.4, op: 0.24 },
    ];
    for (const s of ringSpecs) {
      const geo = new THREE.TorusGeometry(s.r, s.tube, 8, 128);
      const mat = new THREE.MeshBasicMaterial({
        color: baseColor.clone(),
        transparent: true,
        opacity: s.op,
        blending: THREE.AdditiveBlending,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.rotation.x = s.rx;
      mesh.rotation.y = s.ry;
      root.add(mesh);
      rings.push({ mesh, mat, baseOp: s.op });
    }

    // 4 real homeostatic drive orbital arc segments
    const driveNames = ["connection", "competence", "curiosity", "compute"];
    const driveColors = [0x10b981, 0x00e5ff, 0xa78bfa, 0xf59e0b];
    const driveArcs = [];
    for (let i = 0; i < 4; i++) {
      const segGeo = new THREE.TorusGeometry(1.32 + i * 0.14, 0.018, 6, 48, Math.PI * 0.65);
      const segMat = new THREE.MeshBasicMaterial({
        color: driveColors[i],
        transparent: true,
        opacity: 0.65,
        blending: THREE.AdditiveBlending,
      });
      const m = new THREE.Mesh(segGeo, segMat);
      m.rotation.z = (i * Math.PI) / 2;
      m.rotation.x = Math.PI / 2.6 + (i % 2 === 0 ? 0.25 : -0.25);
      root.add(m);
      driveArcs.push({ name: driveNames[i], mesh: m, mat: segMat });
    }

    // 600 orbiting neural particles
    const count = 600;
    const pPos = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      const r = 1.45 + Math.random() * 2.15;
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(2 * Math.random() - 1);
      pPos[i * 3] = r * Math.sin(phi) * Math.cos(theta);
      pPos[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta);
      pPos[i * 3 + 2] = r * Math.cos(phi);
    }
    const pGeo = new THREE.BufferGeometry();
    pGeo.setAttribute("position", new THREE.BufferAttribute(pPos, 3));
    const pMat = new THREE.PointsMaterial({
      color: baseColor.clone(),
      size: 0.028,
      transparent: true,
      opacity: 0.62,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const particles = new THREE.Points(pGeo, pMat);
    root.add(particles);

    // Expanding shockwave rings triggered by live SSE events
    const waves = [];
    holo.triggerShockwave = (hexColor) => {
      state.pulseEnergy = Math.min(1.5, state.pulseEnergy + 0.85);
      const wg = new THREE.RingGeometry(0.95, 1.03, 64);
      const wm = new THREE.MeshBasicMaterial({
        color: hexColor || targetColor.getHex(),
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.85,
        blending: THREE.AdditiveBlending,
      });
      const w = new THREE.Mesh(wg, wm);
      w.rotation.x = Math.random() * 0.4 - 0.2;
      w.rotation.y = Math.random() * 0.4 - 0.2;
      root.add(w);
      waves.push({ mesh: w, mat: wm, age: 0 });
    };

    // Mouse / touch drag parallax
    let dragX = 0, dragY = 0, dragging = false, lastX = 0, lastY = 0;
    let targetRotX = 0, targetRotY = 0;
    canvas.addEventListener("pointerdown", (e) => {
      dragging = true;
      lastX = e.clientX;
      lastY = e.clientY;
    });
    window.addEventListener("pointerup", () => { dragging = false; });
    window.addEventListener("pointermove", (e) => {
      if (dragging) {
        targetRotY += (e.clientX - lastX) * 0.008;
        targetRotX += (e.clientY - lastY) * 0.008;
        lastX = e.clientX;
        lastY = e.clientY;
      } else {
        dragX = (e.clientX / window.innerWidth - 0.5) * 0.35;
        dragY = (e.clientY / window.innerHeight - 0.5) * 0.25;
      }
    });

    window.addEventListener("resize", () => {
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    });

    const clock = new THREE.Clock();
    function animate() {
      requestAnimationFrame(animate);
      const dt = Math.min(0.05, clock.getDelta());
      const t = clock.elapsedTime;

      const aro = Number(((state.emotion && state.emotion.affect) || {}).arousal || 0);
      const voiceBoost = state.micLevel * 1.8 + (state.activeSources.size > 0 ? 0.25 : 0);
      const speed = 0.55 + Math.max(-0.3, aro) * 0.9 + state.pulseEnergy * 1.4 + voiceBoost * 0.9;
      state.pulseEnergy = Math.max(0, state.pulseEnergy - dt * 1.2);

      targetColor.setHex(dominantEmotionColor(state.emotion));
      baseColor.lerp(targetColor, 0.04);
      icoMat.color.copy(baseColor);
      innerMat.color.copy(baseColor);
      pMat.color.copy(baseColor);

      const pulse = 1 + Math.sin(t * (2.2 + Math.max(0, aro) * 2.5)) * 0.055 + state.pulseEnergy * 0.14 + voiceBoost * 0.18;
      innerSphere.scale.setScalar(pulse);
      innerMat.opacity = Math.min(0.85, 0.2 + state.pulseEnergy * 0.28 + voiceBoost * 0.22 + Math.sin(t * 2.4) * 0.04);
      icoMesh.scale.setScalar(1 + state.pulseEnergy * 0.07 + voiceBoost * 0.1);
      icoMesh.rotation.y += dt * 0.32 * speed;
      icoMesh.rotation.x += dt * 0.18 * speed;
      outerShell.rotation.y -= dt * 0.14 * speed;
      outerShell.rotation.z += dt * 0.1 * speed;

      rings[0].mesh.rotation.z += dt * 0.28 * speed;
      rings[1].mesh.rotation.y -= dt * 0.22 * speed;
      rings[2].mesh.rotation.x += dt * 0.16 * speed;
      for (const r of rings) {
        r.mat.color.copy(baseColor);
        r.mat.opacity = Math.min(0.95, r.baseOp + state.pulseEnergy * 0.25);
      }

      const driveLevels = ((state.emotion && state.emotion.inner) || {}).levels || {};
      driveArcs.forEach((arc, i) => {
        const raw = Number(driveLevels[arc.name] ?? 0.5);
        const norm = Math.max(0.15, Math.min(1, raw < 0 ? 0.15 : raw));
        arc.mesh.scale.setScalar(0.92 + norm * 0.18);
        arc.mesh.rotation.z += dt * (i % 2 === 0 ? 0.22 : -0.19) * speed;
        arc.mat.opacity = raw < 0 ? 0.85 : 0.3 + norm * 0.5;
        if (arc.name === "compute" && raw < 0) arc.mat.color.setHex(0xf43f5e);
        else if (arc.name === "compute") arc.mat.color.setHex(0xf59e0b);
      });

      particles.rotation.y += dt * 0.055 * speed;
      particles.rotation.x = Math.sin(t * 0.18) * 0.12;

      root.rotation.y += (targetRotY + dragX - root.rotation.y) * 0.06;
      root.rotation.x += (targetRotX + dragY - root.rotation.x) * 0.06;

      for (let i = waves.length - 1; i >= 0; i--) {
        const w = waves[i];
        w.age += dt;
        const s = 1 + w.age * 2.8;
        w.mesh.scale.setScalar(s);
        w.mat.opacity = Math.max(0, 0.85 - w.age * 0.9);
        if (w.age > 1.0) {
          root.remove(w.mesh);
          w.mesh.geometry.dispose();
          w.mat.dispose();
          waves.splice(i, 1);
        }
      }

      renderer.render(scene, camera);
    }
    animate();
  }

  function initFallback2D(canvas) {
    const ctx = canvas.getContext("2d");
    const resize = () => {
      canvas.width = window.innerWidth;
      canvas.height = window.innerHeight;
    };
    resize();
    window.addEventListener("resize", resize);
    let t = 0;
    function frame() {
      requestAnimationFrame(frame);
      t += 0.016;
      ctx.fillStyle = "#03060c";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      const cx = canvas.width / 2;
      const cy = canvas.height / 2;
      const r = Math.min(cx, cy) * 0.28 + Math.sin(t * 2) * 8;
      ctx.strokeStyle = "#00e5ff";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(cx, cy, r, t, t + Math.PI * 1.4);
      ctx.stroke();
      ctx.strokeStyle = "rgba(0,229,255,0.35)";
      ctx.beginPath();
      ctx.arc(cx, cy, r * 1.28, -t * 0.8, -t * 0.8 + Math.PI * 1.2);
      ctx.stroke();
    }
    frame();
  }

  // ---- HUD Updates ----
  function setLiveDot(online) {
    const dot = $("live-dot");
    dot.classList.toggle("offline", !online);
  }

  function setWhisper(text) {
    $("whisper-state").textContent = text;
  }

  function renderMetricsLine() {
    const em = state.emotion || {};
    const af = em.affect || {};
    const u = em.usage || {};
    const v = Number(af.valence || 0);
    const a = Number(af.arousal || 0);
    const mem = Number(em.memory_count || 0);
    const tok = fmtTokens(u.tokens_today || 0);
    const usd = Number(u.usd_today || 0).toFixed(2);
    const emotions = em.emotions || {};
    const top = Object.entries(emotions).sort((x, y) => y[1] - x[1])[0];
    const topStr = top && top[1] >= 0.05 ? `${top[0].toUpperCase()} ${(top[1] * 100).toFixed(0)}% · ` : "";
    $("whisper-metrics").textContent =
      `${topStr}VAL ${v >= 0 ? "+" : ""}${v.toFixed(2)} · ARO ${a >= 0 ? "+" : ""}${a.toFixed(2)} · ${mem} MEM · ${tok} TOK · $${usd}`;
  }

  function renderStatus(data) {
    if (data.agent_name) {
      state.agentName = data.agent_name;
      $("agent-name").textContent = data.agent_name;
      document.title = `${data.agent_name} — JARVIS Console`;
    }
    const st = data.status || {};
    const brain = st.brain || {};
    const voice = st.voice || {};
    $("chip-brain").textContent = `${brain.model || brain.state || "?"}`;
    $("chip-voice").textContent = `${voice.engine || voice.state || "?"}`;
    const phone = data.phone || {};
    $("chip-phone").textContent = phone.connected ? `${phone.device || "phone"}` : "phone offline";
    if (data.date) $("conv-date").textContent = `· ${data.date}`;
  }

  function renderBipolar(barId, valId, value) {
    const v = Math.max(-1, Math.min(1, Number(value || 0)));
    const bar = $(barId);
    const pct = Math.abs(v) * 50;
    if (v >= 0) {
      bar.style.left = "50%";
      bar.style.width = `${pct}%`;
      bar.classList.remove("neg");
    } else {
      bar.style.left = `${50 - pct}%`;
      bar.style.width = `${pct}%`;
      bar.classList.add("neg");
    }
    $(valId).textContent = (v >= 0 ? "+" : "") + v.toFixed(2);
  }

  function renderEmotion(em) {
    if (!em) return;
    state.emotion = em;
    renderMetricsLine();

    const af = em.affect || {};
    renderBipolar("bar-valence", "val-valence", af.valence);
    renderBipolar("bar-arousal", "val-arousal", af.arousal);
    const ant = Math.max(0, Math.min(1, Number(af.anticipation || 0)));
    $("bar-anticipation").style.width = `${(ant * 100).toFixed(1)}%`;
    $("val-anticipation").textContent = ant.toFixed(2);

    const emoColors = {
      joy: "#10b981",
      affection: "#a78bfa",
      surprise: "#00e5ff",
      sadness: "#3b82f6",
      fear: "#f59e0b",
      anger: "#f43f5e",
    };
    const emotions = em.emotions || {};
    const keys = Object.keys(emotions).length ? Object.keys(emotions) : Object.keys(emoColors);
    $("emotions-grid").innerHTML = keys
      .map((k) => {
        const v = Math.max(0, Math.min(1, Number(emotions[k] || 0)));
        return `<div class="meter-item">
          <div class="meter-head"><span>${esc(k)}</span><span>${(v * 100).toFixed(0)}%</span></div>
          <div class="meter-track"><div class="meter-fill" style="width:${(v * 100).toFixed(1)}%;background:${emoColors[k] || "#00e5ff"}"></div></div>
        </div>`;
      })
      .join("");

    const inner = em.inner || {};
    const levels = inner.levels || {};
    $("drives-grid").innerHTML = Object.keys(levels).length
      ? Object.entries(levels)
          .map(([k, raw]) => {
            const n = Number(raw || 0);
            const pct = Math.max(0, Math.min(100, (n < 0 ? 100 : n * 100)));
            const col = n < 0 ? "#f43f5e" : (n < 0.35 ? "#f59e0b" : "#00e5ff");
            return `<div class="meter-item">
              <div class="meter-head"><span>${esc(k)}</span><span>${n < 0 ? n.toFixed(1) : `${(n * 100).toFixed(0)}%`}</span></div>
              <div class="meter-track"><div class="meter-fill" style="width:${pct.toFixed(1)}%;background:${col}"></div></div>
            </div>`;
          })
          .join("")
      : `<div class="empty-inline">—</div>`;

    const urges = em.urges || [];
    $("urges-list").innerHTML = urges.length
      ? urges.map((u) => `<span class="tag">${esc(u)}</span>`).join("")
      : `<span class="tag muted">Balanced</span>`;

    $("purpose-text").textContent = inner.purpose || "—";

    const u = em.usage || {};
    const tokCap = u.tokens_per_day ? ` / ${fmtTokens(u.tokens_per_day)}` : "";
    const usdCap = u.usd_per_day ? ` / $${Number(u.usd_per_day).toFixed(2)}` : "";
    $("u-tok-today").textContent = `${fmtTokens(u.tokens_today || 0)}${tokCap}`;
    $("u-usd-today").textContent = `$${Number(u.usd_today || 0).toFixed(4)}${usdCap}`;
    $("u-inout").textContent = `${fmtTokens(u.tokens_in_today || 0)} / ${fmtTokens(u.tokens_out_today || 0)}`;
    $("u-calls").textContent = String(u.calls_today ?? 0);
    $("u-tok-7d").textContent = fmtTokens(u.tokens_7d || 0);
    $("u-usd-7d").textContent = `$${Number(u.usd_7d || 0).toFixed(4)}`;
    $("u-pressure").textContent = `${Number(u.pressure || 0).toFixed(2)}x`;
    $("u-mem").textContent = `${em.memory_count || 0}`;
  }

  // ---- Floating Browser Window (NEVER visible when idle!) ----
  function refreshBrowserFrame(force = false) {
    if (!state.browserOpen && !force) return;
    const url = `/api/mission/browser/frame?t=${Date.now()}${force ? "&refresh=1" : ""}`;
    const probe = new Image();
    probe.onload = () => {
      $("browser-frame").src = url;
      if (state.browserOpen && !state.browserHiddenByUser) {
        $("browser-float").classList.remove("hidden");
      }
    };
    probe.src = url;
  }

  function renderBrowserMeta(meta) {
    meta = meta || {};
    const wasOpen = state.browserOpen;
    state.browserOpen = Boolean(meta.open);
    const dockBtn = $("dock-browser");
    if (state.browserOpen) {
      dockBtn.classList.remove("hidden");
      $("browser-url").textContent = meta.url || "about:blank";
      $("browser-action").textContent = meta.last_action || "live";
      if (!wasOpen) state.browserHiddenByUser = false;
      if (!state.browserHiddenByUser) {
        $("browser-float").classList.remove("hidden");
      }
      refreshBrowserFrame(false);
    } else {
      dockBtn.classList.add("hidden");
      $("browser-float").classList.add("hidden");
      state.browserHiddenByUser = false;
    }
    if (state.browserOpen && !state.browserPollTimer) {
      state.browserPollTimer = setInterval(() => refreshBrowserFrame(false), 2500);
    } else if (!state.browserOpen && state.browserPollTimer) {
      clearInterval(state.browserPollTimer);
      state.browserPollTimer = null;
    }
  }

  // ---- Dynamic Popup Terminals (EMPTY when idle!) ----
  function updateDockTerms() {
    const list = Array.from(state.terminals.values());
    const btn = $("dock-terms");
    if (!list.length) {
      btn.classList.add("hidden");
      $("term-drawer-wrap").classList.add("hidden");
      return;
    }
    const running = list.filter((t) => t.status === "running").length;
    btn.classList.remove("hidden");
    btn.textContent = running ? `Terms (${running} live)` : `Terms (${list.length})`;
    btn.classList.toggle("active-glow", running > 0);
    $("term-drawer-wrap").classList.remove("hidden");
  }

  function renderTerminalsList() {
    updateDockTerms();
    const list = Array.from(state.terminals.values()).sort((a, b) => (b.started_at || 0) - (a.started_at || 0));
    $("terminals-list").innerHTML = list
      .map((t) => `
        <div class="term-item">
          <div class="term-cmd" title="${esc(t.command)}">$ ${esc(t.command)}</div>
          <div class="row-between">
            <span class="muted"><span class="led ${esc(t.status)}"></span> PID ${esc(t.pid || "—")} · ${esc(t.status)}</span>
            <div>
              <button class="tiny-btn" data-open-popup="${esc(t.id)}" type="button">Popup</button>
              ${t.status === "running" ? `<button class="tiny-btn danger" data-kill-proc="${esc(t.id)}" type="button">Kill</button>` : ""}
            </div>
          </div>
        </div>`)
      .join("");
  }

  function closePopup(procId, immediate = false) {
    const timer = state.popupTimers.get(procId);
    if (timer) {
      clearTimeout(timer);
      state.popupTimers.delete(procId);
    }
    state.openPopups.delete(procId);
    state.pinnedPopups.delete(procId);
    const win = document.getElementById(`popup-${procId}`);
    if (!win) return;
    if (immediate) {
      win.remove();
      return;
    }
    win.classList.add("fading");
    setTimeout(() => win.remove(), 360);
  }

  function scheduleAutoDismiss(procId) {
    if (state.pinnedPopups.has(procId)) return;
    const prev = state.popupTimers.get(procId);
    if (prev) clearTimeout(prev);
    const t = state.terminals.get(procId);
    if (!t || t.status !== "done") return;
    const timer = setTimeout(() => {
      state.popupTimers.delete(procId);
      if (!state.pinnedPopups.has(procId)) {
        const cur = state.terminals.get(procId);
        if (cur && cur.status === "done") closePopup(procId, false);
      }
    }, 5000);
    state.popupTimers.set(procId, timer);
  }

  function enforcePopupCap() {
    const MAX_AUTO_POPUPS = 2;
    const unpinned = Array.from(state.openPopups).filter((id) => !state.pinnedPopups.has(id));
    if (unpinned.length <= MAX_AUTO_POPUPS) return;
    // Prefer closing oldest finished ("done") popups first
    const byAge = (a, b) => {
      const ta = state.terminals.get(a) || {};
      const tb = state.terminals.get(b) || {};
      const aDone = ta.status === "done" ? 0 : 1;
      const bDone = tb.status === "done" ? 0 : 1;
      if (aDone !== bDone) return aDone - bDone;
      return (ta.started_at || 0) - (tb.started_at || 0);
    };
    unpinned.sort(byAge);
    while (unpinned.length > MAX_AUTO_POPUPS) {
      closePopup(unpinned.shift(), true);
    }
  }

  function ensurePopup(procId, pin = false) {
    const t = state.terminals.get(procId);
    if (!t) return;
    if (pin) {
      state.pinnedPopups.add(procId);
      const timer = state.popupTimers.get(procId);
      if (timer) {
        clearTimeout(timer);
        state.popupTimers.delete(procId);
      }
    }
    state.openPopups.add(procId);
    if (!pin) enforcePopupCap();
    let win = document.getElementById(`popup-${procId}`);
    if (!win) {
      win = document.createElement("div");
      win.className = "term-popup";
      win.id = `popup-${procId}`;
      win.innerHTML = `
        <div class="win-head">
          <div class="win-title">
            <span class="led ${esc(t.status)}" data-role="led"></span>
            <span class="win-url" title="${esc(t.command)}">$ ${esc(t.command)}</span>
          </div>
          <div class="win-actions">
            <span class="mini-badge" data-role="status"></span>
            <button class="tiny-btn" data-pin-popup="${esc(procId)}" data-role="pin" type="button">Pin</button>
            <button class="tiny-btn" data-copy-popup="${esc(procId)}" type="button">Copy</button>
            <button class="tiny-btn danger" data-kill-proc="${esc(procId)}" data-role="kill" type="button">Kill</button>
            <button class="tiny-btn" data-close-popup="${esc(procId)}" type="button">✕</button>
          </div>
        </div>
        <pre class="popup-body" data-role="body"></pre>`;
      $("popup-stack").appendChild(win);
    }
    updatePopup(procId);
  }

  function updatePopup(procId) {
    const win = document.getElementById(`popup-${procId}`);
    const t = state.terminals.get(procId);
    if (!win || !t) return;
    const isRunning = t.status === "running";
    const isDone = t.status === "done";
    const isFail = t.status === "failed" || t.status === "killed" || t.status === "timeout";
    win.classList.toggle("finished", isDone);
    win.classList.toggle("failed", isFail);
    win.querySelector('[data-role="led"]').className = `led ${t.status}`;
    const exitInfo = t.exit_code !== null && t.exit_code !== undefined ? ` · exit ${t.exit_code}` : "";
    win.querySelector('[data-role="status"]').textContent = `${t.status.toUpperCase()}${exitInfo} · PID ${t.pid || "—"}`;
    const pinBtn = win.querySelector('[data-role="pin"]');
    const isPinned = state.pinnedPopups.has(procId);
    pinBtn.classList.toggle("pinned", isPinned);
    pinBtn.textContent = isPinned ? "Pinned" : "Pin";
    const killBtn = win.querySelector('[data-role="kill"]');
    killBtn.classList.toggle("hidden", !isRunning);
    const body = win.querySelector('[data-role="body"]');
    const stick = body.scrollHeight - body.scrollTop - body.clientHeight < 30;
    body.textContent = t.tail || (isRunning ? "(running…)" : "(no output)");
    if (stick) body.scrollTop = body.scrollHeight;
  }

  async function killProcess(procId) {
    const r = await fetch(`/api/mission/terminals/${encodeURIComponent(procId)}/kill`, { method: "POST" });
    if (r.ok) {
      const res = await r.json();
      const t = state.terminals.get(procId);
      if (t) {
        t.status = res.status || "killed";
        renderTerminalsList();
        updatePopup(procId);
      }
      holo.triggerShockwave(0xf43f5e);
    }
  }

  // ---- Activity Feed & Conversations ----
  function formatEvent(ev) {
    const k = ev.kind || "";
    if (k === "tool_start") return { cls: "", title: `▶ ${ev.label || ev.tool}`, body: `${ev.tool} ${ev.args || ""}` };
    if (k === "tool_end") return { cls: ev.ok ? "ok" : "err", title: `${ev.ok ? "✓" : "✕"} ${ev.tool} (${ev.duration_ms ?? 0}ms)`, body: ev.summary || "" };
    if (k === "terminal_start") return { cls: "", title: `⌨ PID ${ev.pid} started`, body: ev.command || "" };
    if (k === "terminal_end") return { cls: ev.status === "done" ? "ok" : "err", title: `■ PID ${ev.pid} ${ev.status}`, body: `exit=${ev.exit_code ?? "?"}` };
    if (k === "terminal_killed") return { cls: "err", title: `✕ PID ${ev.pid} killed`, body: "" };
    if (k === "browser_frame") return { cls: "ok", title: `🌐 ${ev.action || "frame"}`, body: ev.url || "" };
    if (k === "browser_closed") return { cls: "warn", title: "🌐 Browser closed", body: "" };
    if (k === "emotion_update") return { cls: "ok", title: "♥ Emotion appraised", body: JSON.stringify(ev.emotions || {}) };
    if (k === "conversation") return { cls: "ok", title: "💬 Turn logged", body: (ev.entry && ev.entry.user) || "" };
    return null;
  }

  function addFeedItem(ev) {
    const item = formatEvent(ev);
    if (!item) return;
    const feed = $("activity-feed");
    const empty = feed.querySelector(".empty-inline");
    if (empty) empty.remove();
    const div = document.createElement("div");
    div.className = `feed-item ${item.cls}`;
    div.innerHTML = `<div class="row-between"><strong>${esc(item.title)}</strong><span class="muted">${esc(ev.iso || "")}</span></div>
      ${item.body ? `<div class="feed-body">${esc(String(item.body).slice(0, 200))}</div>` : ""}`;
    feed.prepend(div);
    while (feed.children.length > 80) feed.lastElementChild.remove();
  }

  function convHtml(c) {
    const tools = (c.tools || []).map((t) => `<span class="tool-pill">${esc(t)}</span>`).join("");
    return `<div class="conv-item">
      <div class="row-between"><span class="muted">${esc(c.time || "")}</span><span class="muted">${esc(c.session_id || "")}</span></div>
      <div class="conv-user"><strong>You:</strong> ${esc(c.user || "")}</div>
      <div class="conv-reply"><strong>${esc(state.agentName)}:</strong> ${esc(c.reply || "")}</div>
      ${tools ? `<div class="tools-wrap">${tools}</div>` : ""}
    </div>`;
  }

  function renderConversations(rows) {
    const el = $("conv-list");
    el.innerHTML = rows && rows.length ? rows.map(convHtml).join("") : `<div class="empty-inline">No conversations today yet.</div>`;
    el.scrollTop = el.scrollHeight;
  }

  // ---- Audio playback when unmuted ----
  function ensureAudioCtx() {
    if (!state.audioCtx) state.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    if (state.audioCtx.state === "suspended") state.audioCtx.resume().catch(() => {});
    return state.audioCtx;
  }

  function stopAudioPlayback() {
    for (const src of state.activeSources) {
      src.onended = null;
      try { src.stop(); } catch (_) {}
    }
    state.activeSources.clear();
    state.nextPlayAt = 0;
    const stopBtn = $("stop-audio-btn");
    if (stopBtn) stopBtn.classList.add("hidden");
  }

  function playPcm16(b64, sampleRate) {
    if ($("mute-audio").checked) return;
    const ctx = ensureAudioCtx();
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const i16 = new Int16Array(bytes.buffer);
    const f32 = new Float32Array(i16.length);
    for (let i = 0; i < i16.length; i++) f32[i] = i16[i] / 32768;
    const buf = ctx.createBuffer(1, f32.length, sampleRate || 24000);
    buf.getChannelData(0).set(f32);
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(ctx.destination);
    const startAt = Math.max(ctx.currentTime + 0.04, state.nextPlayAt);
    src.start(startAt);
    state.nextPlayAt = startAt + buf.duration;
    state.activeSources.add(src);
    $("stop-audio-btn").classList.remove("hidden");
    src.onended = () => {
      state.activeSources.delete(src);
      if (!state.activeSources.size) {
        $("stop-audio-btn").classList.add("hidden");
      }
    };
  }

  // ---- State & SSE ----
  async function loadState() {
    try {
      const r = await fetch("/api/mission/state");
      if (!r.ok) return;
      const d = await r.json();
      renderStatus(d);
      renderEmotion(d.emotion);
      renderBrowserMeta(d.browser);
      state.terminals.clear();
      for (const t of d.terminals || []) state.terminals.set(t.id, t);
      renderTerminalsList();
      for (const id of state.openPopups) updatePopup(id);
      const feed = $("activity-feed");
      feed.innerHTML = `<div class="empty-inline">Waiting for live events…</div>`;
      for (const ev of d.events || []) addFeedItem(ev);
      renderConversations(d.conversations || []);
    } catch (_) {}
  }

  function handleEvent(ev) {
    if (!ev || ev.kind === "hello") return;
    if (ev.kind === "tool_start") {
      setWhisper(`EXECUTING · ${ev.label || ev.tool}`);
      holo.triggerShockwave(0x00e5ff);
    } else if (ev.kind === "tool_end") {
      setWhisper("IDLE · STANDBY");
      holo.triggerShockwave(ev.ok ? 0x10b981 : 0xf43f5e);
    } else if (ev.kind === "terminal_start") {
      state.terminals.set(ev.id, {
        id: ev.id,
        pid: ev.pid,
        command: ev.command,
        background: ev.background,
        status: "running",
        started_at: ev.started_at || Date.now() / 1000,
        tail: "",
      });
      renderTerminalsList();
      ensurePopup(ev.id);
      holo.triggerShockwave(0x10b981);
    } else if (ev.kind === "terminal_output") {
      const t = state.terminals.get(ev.id);
      if (t) {
        t.tail = ((t.tail || "") + (ev.chunk || "")).slice(-6000);
        if (state.openPopups.has(ev.id)) updatePopup(ev.id);
      }
      return;
    } else if (ev.kind === "terminal_end" || ev.kind === "terminal_killed") {
      const t = state.terminals.get(ev.id);
      if (t) {
        t.status = ev.kind === "terminal_killed" ? "killed" : (ev.status || "done");
        t.exit_code = ev.exit_code ?? t.exit_code;
      }
      renderTerminalsList();
      if (state.openPopups.has(ev.id)) {
        updatePopup(ev.id);
        if (ev.kind === "terminal_end" && (ev.status || "done") === "done") {
          scheduleAutoDismiss(ev.id);
        }
      }
    } else if (ev.kind === "browser_frame") {
      renderBrowserMeta({ open: true, url: ev.url, title: ev.title, last_action: ev.action, updated_at: ev.updated_at });
      holo.triggerShockwave(0x38bdf8);
    } else if (ev.kind === "browser_closed") {
      renderBrowserMeta({ open: false });
    } else if (ev.kind === "emotion_update") {
      state.emotion = { ...state.emotion, emotions: ev.emotions || state.emotion.emotions, affect: ev.affect || state.emotion.affect };
      renderEmotion(state.emotion);
      holo.triggerShockwave(dominantEmotionColor(state.emotion));
    } else if (ev.kind === "conversation") {
      const el = $("conv-list");
      const empty = el.querySelector(".empty-inline");
      if (empty) empty.remove();
      el.insertAdjacentHTML("beforeend", convHtml(ev.entry));
      el.scrollTop = el.scrollHeight;
      fetch("/api/mission/state").then((r) => (r.ok ? r.json() : null)).then((d) => d && renderEmotion(d.emotion)).catch(() => {});
    }
    addFeedItem(ev);
  }

  function connectStream() {
    const es = new EventSource("/api/mission/stream");
    es.onopen = () => setLiveDot(true);
    es.onmessage = (m) => {
      try { handleEvent(JSON.parse(m.data)); } catch (_) {}
    };
    es.onerror = () => setLiveDot(false);
  }

  // ---- Drawers & Controls ----
  function toggleDrawer(id) {
    for (const el of document.querySelectorAll(".glass-drawer")) {
      if (el.id === id) el.classList.toggle("hidden");
      else el.classList.add("hidden");
    }
  }

  document.addEventListener("click", (e) => {
    const dr = e.target.closest("[data-drawer]");
    if (dr) { toggleDrawer(dr.getAttribute("data-drawer")); return; }
    const cdr = e.target.closest("[data-close-drawer]");
    if (cdr) { $(cdr.getAttribute("data-close-drawer")).classList.add("hidden"); return; }
    const op = e.target.closest("[data-open-popup]");
    if (op) { ensurePopup(op.getAttribute("data-open-popup"), true); return; }
    const pinBtn = e.target.closest("[data-pin-popup]");
    if (pinBtn) {
      const id = pinBtn.getAttribute("data-pin-popup");
      if (state.pinnedPopups.has(id)) {
        state.pinnedPopups.delete(id);
        scheduleAutoDismiss(id);
      } else {
        state.pinnedPopups.add(id);
        const timer = state.popupTimers.get(id);
        if (timer) {
          clearTimeout(timer);
          state.popupTimers.delete(id);
        }
      }
      updatePopup(id);
      return;
    }
    const cp = e.target.closest("[data-close-popup]");
    if (cp) { closePopup(cp.getAttribute("data-close-popup"), true); return; }
    const kp = e.target.closest("[data-kill-proc]");
    if (kp) { killProcess(kp.getAttribute("data-kill-proc")); return; }
    const copy = e.target.closest("[data-copy-popup]");
    if (copy) {
      const t = state.terminals.get(copy.getAttribute("data-copy-popup"));
      if (t && navigator.clipboard) {
        navigator.clipboard.writeText(t.tail || "").catch(() => {});
        copy.textContent = "Copied";
        setTimeout(() => (copy.textContent = "Copy"), 1000);
      }
    }
  });

  $("dock-browser").addEventListener("click", () => {
    state.browserHiddenByUser = false;
    $("browser-float").classList.toggle("hidden");
    refreshBrowserFrame(true);
  });
  $("dock-terms").addEventListener("click", () => toggleDrawer("drawer-log"));
  $("btn-browser-refresh").addEventListener("click", () => refreshBrowserFrame(true));
  $("btn-browser-min").addEventListener("click", () => {
    state.browserHiddenByUser = true;
    $("browser-float").classList.add("hidden");
  });
  $("btn-browser-close").addEventListener("click", async () => {
    await fetch("/api/mission/browser/close", { method: "POST" });
    renderBrowserMeta({ open: false });
  });
  $("btn-clear-feed").addEventListener("click", () => {
    $("activity-feed").innerHTML = `<div class="empty-inline">Waiting for live events…</div>`;
  });

  // ---- Command Sender (shared by typing & voice mic) ----
  function showReplyBanner(msg, autoHideMs = 0) {
    const replyEl = $("cmd-reply");
    if (state.replyHideTimer) clearTimeout(state.replyHideTimer);
    replyEl.textContent = msg;
    replyEl.classList.remove("hidden");
    if (autoHideMs > 0) {
      state.replyHideTimer = setTimeout(() => replyEl.classList.add("hidden"), autoHideMs);
    }
  }

  async function sendCommand(text) {
    const clean = (text || "").trim();
    if (!clean) return;
    const btn = $("cmd-send");
    const replyEl = $("cmd-reply");
    btn.disabled = true;
    if (state.replyHideTimer) clearTimeout(state.replyHideTimer);
    setWhisper("THINKING…");
    holo.triggerShockwave(0xa78bfa);
    replyEl.classList.add("hidden");
    let reply = "";
    try {
      const resp = await fetch("/api/stream_chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: clean, session_id: state.sessionId }),
      });
      if (!resp.ok) {
        setWhisper("ERROR");
        showReplyBanner(`Request failed (HTTP ${resp.status})`, 6000);
        return;
      }
      const reader = resp.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const lines = buf.split("\n");
        buf = lines.pop() || "";
        for (const raw of lines) {
          if (!raw.startsWith("data:")) continue;
          try {
            const ev = JSON.parse(raw.slice(5).trim());
            if (ev.type === "status") setWhisper(ev.text || "WORKING…");
            else if (ev.type === "text") {
              reply += ev.text || "";
              replyEl.textContent = reply;
              replyEl.classList.remove("hidden");
            } else if (ev.type === "audio" && ev.pcm) {
              playPcm16(ev.pcm, ev.sample_rate);
            }
          } catch (_) {}
        }
      }
      setWhisper("IDLE · STANDBY");
      state.replyHideTimer = setTimeout(() => replyEl.classList.add("hidden"), 9000);
    } catch (err) {
      setWhisper("ERROR");
      showReplyBanner(String(err), 7000);
    } finally {
      btn.disabled = false;
    }
  }

  $("cmd-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const input = $("cmd-input");
    const text = input.value.trim();
    if (!text) return;
    input.value = "";
    stopAudioPlayback();
    ensureAudioCtx();
    await sendCommand(text);
  });

  $("stop-audio-btn").addEventListener("click", () => {
    stopAudioPlayback();
    setWhisper("IDLE · STANDBY");
  });

  // ---- Laptop & Mobile Voice Mic (Web Speech primary + 16kHz PCM WAV fallback) ----
  let recStream = null;
  let recCtx = null;
  let recNode = null;
  let recZeroGain = null;
  let recPcmChunks = [];
  let recSampleRate = 48000;
  let recPeakRms = 0;
  let recSpeechMs = 0;
  let recStartedAt = 0;
  let recLastSpeechAt = 0;
  let recMaxTimer = null;
  let recVadRaf = null;
  let recStopping = false;
  let activeSpeechRec = null;
  let micUserAutoUnmuted = false;

  function encodeWav16k(floatChunks, srcRate) {
    let totalLen = 0;
    for (const c of floatChunks) totalLen += c.length;
    const merged = new Float32Array(totalLen);
    let offset = 0;
    for (const c of floatChunks) {
      merged.set(c, offset);
      offset += c.length;
    }
    const targetRate = 16000;
    const ratio = srcRate / targetRate;
    const outLen = Math.max(1, Math.floor(merged.length / ratio));
    const pcm = new Int16Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const start = Math.floor(i * ratio);
      const end = Math.min(merged.length, Math.floor((i + 1) * ratio));
      let sum = 0;
      let count = 0;
      for (let j = start; j < end; j++) {
        sum += merged[j];
        count++;
      }
      const s = Math.max(-1, Math.min(1, count ? sum / count : merged[start] || 0));
      pcm[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    const buffer = new ArrayBuffer(44 + pcm.length * 2);
    const view = new DataView(buffer);
    const writeStr = (off, str) => {
      for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i));
    };
    writeStr(0, "RIFF");
    view.setUint32(4, 36 + pcm.length * 2, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, targetRate, true);
    view.setUint32(28, targetRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, "data");
    view.setUint32(40, pcm.length * 2, true);
    let pos = 44;
    for (let i = 0; i < pcm.length; i++, pos += 2) {
      view.setInt16(pos, pcm[i], true);
    }
    return new Blob([buffer], { type: "audio/wav" });
  }

  function cleanupMic() {
    if (recVadRaf) { cancelAnimationFrame(recVadRaf); recVadRaf = null; }
    if (recMaxTimer) { clearTimeout(recMaxTimer); recMaxTimer = null; }
    if (activeSpeechRec) {
      try { activeSpeechRec.onresult = null; activeSpeechRec.onerror = null; activeSpeechRec.onend = null; activeSpeechRec.stop(); } catch (_) {}
      activeSpeechRec = null;
    }
    if (recNode) {
      try { recNode.onaudioprocess = null; recNode.disconnect(); } catch (_) {}
      recNode = null;
    }
    if (recZeroGain) {
      try { recZeroGain.disconnect(); } catch (_) {}
      recZeroGain = null;
    }
    if (recStream) {
      for (const track of recStream.getTracks()) {
        try { track.stop(); } catch (_) {}
      }
      recStream = null;
    }
    if (recCtx) {
      try { recCtx.close(); } catch (_) {}
      recCtx = null;
    }
    state.micLevel = 0;
    state.isRecording = false;
    recStopping = false;
  }

  function setMicUi(mode) {
    const btn = $("mic-btn");
    btn.classList.toggle("recording", mode === "recording");
    btn.classList.toggle("transcribing", mode === "transcribing");
    btn.disabled = mode === "transcribing";
  }

  function blobToBase64(blob) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onloadend = () => {
        const res = String(reader.result || "");
        const idx = res.indexOf(",");
        resolve(idx >= 0 ? res.slice(idx + 1) : res);
      };
      reader.onerror = reject;
      reader.readAsDataURL(blob);
    });
  }

  async function finishWavRecording() {
    if (recStopping) return;
    recStopping = true;
    const chunks = recPcmChunks.slice();
    const rate = recSampleRate;
    const peak = recPeakRms;
    const speechMs = recSpeechMs;
    recPcmChunks = [];
    cleanupMic();

    if (!chunks.length || peak < 0.015 || speechMs < 200) {
      setMicUi("idle");
      setWhisper("MIC HEARD SILENCE");
      showReplyBanner("Mic heard silence — check your laptop input device/volume.", 5000);
      setTimeout(() => {
        if (!state.isRecording && !state.isTranscribing) setWhisper("IDLE · STANDBY");
      }, 2200);
      return;
    }

    state.isTranscribing = true;
    setMicUi("transcribing");
    setWhisper("TRANSCRIBING…");
    try {
      const wavBlob = encodeWav16k(chunks, rate);
      const b64 = await blobToBase64(wavBlob);
      const resp = await fetch("/api/transcribe", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ audio_b64: b64, mime_type: "audio/wav" }),
      });
      if (!resp.ok) {
        setWhisper("IDLE · STANDBY");
        showReplyBanner(`Transcription failed (HTTP ${resp.status})`, 6000);
        return;
      }
      const data = await resp.json();
      const transcript = (data.text || "").trim();
      if (!transcript) {
        setWhisper("NO SPEECH DETECTED");
        setTimeout(() => {
          if (!state.isRecording && !state.isTranscribing) setWhisper("IDLE · STANDBY");
        }, 1800);
        return;
      }
      showReplyBanner(`You: ${transcript}`, 4000);
      await sendCommand(transcript);
    } catch (err) {
      setWhisper("ERROR");
      showReplyBanner(`Mic error: ${err}`, 6000);
    } finally {
      state.isTranscribing = false;
      setMicUi("idle");
    }
  }

  async function stopMicRecording() {
    if (activeSpeechRec) {
      try { activeSpeechRec.stop(); } catch (_) { cleanupMic(); setMicUi("idle"); }
      return;
    }
    await finishWavRecording();
  }

  async function startWavRecording() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showReplyBanner("Microphone unavailable here — open over http://127.0.0.1:8000 or HTTPS.", 8000);
      return;
    }
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
        video: false,
      });
    } catch (err) {
      showReplyBanner(`Microphone access denied or missing: ${err.message || err}`, 8000);
      return;
    }

    recStream = stream;
    recPcmChunks = [];
    recPeakRms = 0;
    recSpeechMs = 0;
    recStartedAt = performance.now();
    recLastSpeechAt = 0;
    recStopping = false;

    recCtx = new (window.AudioContext || window.webkitAudioContext)();
    if (recCtx.state === "suspended") {
      try { await recCtx.resume(); } catch (_) {}
    }
    recSampleRate = recCtx.sampleRate || 48000;
    const src = recCtx.createMediaStreamSource(stream);
    recNode = recCtx.createScriptProcessor(4096, 1, 1);
    recZeroGain = recCtx.createGain();
    recZeroGain.gain.value = 0;

    let hearingSpeech = false;
    recNode.onaudioprocess = (ev) => {
      if (!state.isRecording || recStopping) return;
      const input = ev.inputBuffer.getChannelData(0);
      const copy = new Float32Array(input.length);
      copy.set(input);
      recPcmChunks.push(copy);

      let sum = 0;
      for (let i = 0; i < input.length; i++) sum += input[i] * input[i];
      const rms = Math.sqrt(sum / input.length);
      if (rms > recPeakRms) recPeakRms = rms;
      state.micLevel = Math.min(1, rms * 10);

      const frameMs = (input.length / recSampleRate) * 1000;
      const now = performance.now();
      if (rms > 0.02) {
        recSpeechMs += frameMs;
        recLastSpeechAt = now;
        if (!hearingSpeech) {
          hearingSpeech = true;
          setWhisper("HEARING VOICE…");
        }
      } else if (recSpeechMs >= 350 && recLastSpeechAt && (now - recLastSpeechAt) >= 1400) {
        finishWavRecording();
      } else if (!recLastSpeechAt && (now - recStartedAt) >= 10000) {
        finishWavRecording();
      }
    };

    src.connect(recNode);
    recNode.connect(recZeroGain);
    recZeroGain.connect(recCtx.destination);

    state.isRecording = true;
    setMicUi("recording");
    setWhisper("LISTENING · SPEAK NOW");
    holo.triggerShockwave(0x00e5ff);
    recMaxTimer = setTimeout(() => finishWavRecording(), 18000);
  }

  function startWebSpeechPulse() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) return;
    navigator.mediaDevices.getUserMedia({ audio: true, video: false })
      .then((stream) => {
        if (!state.isRecording || !activeSpeechRec) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        recStream = stream;
        recCtx = new (window.AudioContext || window.webkitAudioContext)();
        const src = recCtx.createMediaStreamSource(stream);
        const analyser = recCtx.createAnalyser();
        analyser.fftSize = 256;
        src.connect(analyser);
        const buf = new Uint8Array(analyser.frequencyBinCount);
        const tick = () => {
          if (!state.isRecording || !activeSpeechRec) return;
          analyser.getByteTimeDomainData(buf);
          let sum = 0;
          for (let i = 0; i < buf.length; i++) {
            const n = (buf[i] - 128) / 128;
            sum += n * n;
          }
          state.micLevel = Math.min(1, Math.sqrt(sum / buf.length) * 8);
          recVadRaf = requestAnimationFrame(tick);
        };
        recVadRaf = requestAnimationFrame(tick);
      })
      .catch(() => {});
  }

  function startSpeechRecognition() {
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRec || state.useWavFallback) {
      startWavRecording();
      return;
    }
    const sr = new SpeechRec();
    sr.lang = navigator.language || "en-US";
    sr.interimResults = true;
    sr.continuous = false;
    sr.maxAlternatives = 1;
    let finalText = "";
    let interimText = "";
    let fellBack = false;

    sr.onstart = () => {
      state.isRecording = true;
      setMicUi("recording");
      setWhisper("LISTENING · SPEAK NOW");
      holo.triggerShockwave(0x00e5ff);
      startWebSpeechPulse();
    };
    sr.onresult = (ev) => {
      interimText = "";
      for (let i = ev.resultIndex; i < ev.results.length; i++) {
        const res = ev.results[i];
        const t = (res[0] && res[0].transcript) || "";
        if (res.isFinal) finalText += (finalText ? " " : "") + t.trim();
        else interimText += t;
      }
      const preview = (finalText + " " + interimText).trim();
      if (preview) {
        setWhisper("HEARING VOICE…");
        showReplyBanner(`You: ${preview}`, 0);
      }
    };
    sr.onerror = (ev) => {
      const code = (ev && ev.error) || "";
      if (code === "network" || code === "service-not-allowed" || code === "language-not-supported") {
        fellBack = true;
        state.useWavFallback = true;
        cleanupMic();
        setMicUi("idle");
        startWavRecording();
        return;
      }
      if (code === "not-allowed" || code === "audio-capture") {
        showReplyBanner(`Microphone error: ${code}`, 6000);
      }
    };
    sr.onend = async () => {
      if (fellBack) return;
      const said = (finalText || interimText).trim();
      cleanupMic();
      setMicUi("idle");
      if (!said) {
        setWhisper("NO SPEECH DETECTED");
        setTimeout(() => {
          if (!state.isRecording && !state.isTranscribing) setWhisper("IDLE · STANDBY");
        }, 1600);
        return;
      }
      showReplyBanner(`You: ${said}`, 4000);
      await sendCommand(said);
    };

    activeSpeechRec = sr;
    try {
      sr.start();
    } catch (_) {
      state.useWavFallback = true;
      cleanupMic();
      startWavRecording();
    }
  }

  async function startMicRecording() {
    if (!micUserAutoUnmuted) {
      $("mute-audio").checked = false;
      micUserAutoUnmuted = true;
    }
    stopAudioPlayback();
    ensureAudioCtx();
    startSpeechRecognition();
  }

  $("mic-btn").addEventListener("click", () => {
    if (state.isTranscribing) return;
    if (state.isRecording) stopMicRecording();
    else startMicRecording();
  });

  setInterval(async () => {
    try {
      const r = await fetch("/api/mission/state");
      if (!r.ok) return;
      const d = await r.json();
      renderStatus(d);
      renderEmotion(d.emotion);
      for (const t of d.terminals || []) state.terminals.set(t.id, t);
      renderTerminalsList();
      for (const id of state.openPopups) updatePopup(id);
    } catch (_) {}
  }, 5000);

  init3D();
  loadState().then(connectStream);
})();
