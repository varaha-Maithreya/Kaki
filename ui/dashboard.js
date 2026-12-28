(() => {
  const $ = (id) => document.getElementById(id);

  const sessionId = `dash_${Math.random().toString(36).slice(2, 10)}${Date.now().toString(36).slice(-4)}`;

  const state = {
    agentName: "jasmine",
    sessionId,
    useWavFallback: false,
    mode: "idle", // idle | listening | thinking | working | speaking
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

  function dominantEmotionInfo(em) {
    const emotions = (em && em.emotions) || {};
    const palette = {
      joy: { hex: 0x10f5a8, css: "#10f5a8" },
      affection: { hex: 0xb694ff, css: "#b694ff" },
      surprise: { hex: 0x38f2ff, css: "#38f2ff" },
      sadness: { hex: 0x4f8cff, css: "#4f8cff" },
      fear: { hex: 0xffb020, css: "#ffb020" },
      anger: { hex: 0xff476f, css: "#ff476f" },
    };
    let bestKey = null;
    let bestVal = 0.04;
    for (const [k, v] of Object.entries(emotions)) {
      const n = Number(v || 0);
      if (n > bestVal && palette[k]) {
        bestVal = n;
        bestKey = k;
      }
    }
    if (bestKey) return { name: bestKey, pct: bestVal, ...palette[bestKey] };
    const val = Number(((em && em.affect) || {}).valence || 0);
    if (val > 0.3) return { name: "warm", pct: val, hex: 0x22e8ff, css: "#22e8ff" };
    if (val < -0.2) return { name: "tense", pct: Math.abs(val), hex: 0xff476f, css: "#ff476f" };
    return { name: "balanced", pct: 0, hex: 0x38f2ff, css: "#38f2ff" };
  }

  // ---- Procedural soft-glow CanvasTexture (round luminous particles & halo) ----
  function makeGlowSpriteTexture(THREE) {
    const size = 128;
    const c = document.createElement("canvas");
    c.width = size;
    c.height = size;
    const g = c.getContext("2d");
    const grad = g.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
    grad.addColorStop(0, "rgba(255,255,255,1)");
    grad.addColorStop(0.22, "rgba(220,250,255,0.85)");
    grad.addColorStop(0.5, "rgba(56,242,255,0.28)");
    grad.addColorStop(1, "rgba(0,0,0,0)");
    g.fillStyle = grad;
    g.fillRect(0, 0, size, size);
    const tex = new THREE.CanvasTexture(c);
    tex.needsUpdate = true;
    return tex;
  }

  // ---- Cinematic 3D Three.js JARVIS Holographic Core ----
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
      renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false, powerPreference: "high-performance" });
    } catch (_) {
      initFallback2D(canvas);
      return;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setClearColor(0x030712, 1);

    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x030712, 0.055);
    const camera = new THREE.PerspectiveCamera(46, window.innerWidth / window.innerHeight, 0.1, 100);
    camera.position.set(0, 0.35, 6.1);
    camera.lookAt(0, -0.1, 0);

    const glowTex = makeGlowSpriteTexture(THREE);
    const root = new THREE.Group();
    root.position.y = 0.08;
    scene.add(root);

    const baseColor = new THREE.Color(0x38f2ff);
    const targetColor = new THREE.Color(0x38f2ff);
    const accentColor = new THREE.Color(0x7dd3fc);

    // 1. Volumetric core aura sprites (bright high-visibility glow center)
    const innerHaloMat = new THREE.SpriteMaterial({
      map: glowTex,
      color: baseColor.clone(),
      transparent: true,
      opacity: 0.72,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const innerHalo = new THREE.Sprite(innerHaloMat);
    innerHalo.scale.set(2.35, 2.35, 1);
    root.add(innerHalo);

    const outerHaloMat = new THREE.SpriteMaterial({
      map: glowTex,
      color: baseColor.clone(),
      transparent: true,
      opacity: 0.24,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const outerHalo = new THREE.Sprite(outerHaloMat);
    outerHalo.scale.set(4.8, 4.8, 1);
    root.add(outerHalo);

    // 2. Animated rippling plasma core (organic vertex undulation)
    const plasmaGeo = new THREE.IcosahedronGeometry(0.74, 3);
    const pAttr = plasmaGeo.attributes.position;
    const baseVerts = new Float32Array(pAttr.array.length);
    baseVerts.set(pAttr.array);
    const plasmaMat = new THREE.MeshBasicMaterial({
      color: baseColor.clone(),
      wireframe: true,
      transparent: true,
      opacity: 0.42,
      blending: THREE.AdditiveBlending,
    });
    const plasmaCore = new THREE.Mesh(plasmaGeo, plasmaMat);
    root.add(plasmaCore);

    // Solid luminous heart
    const heartMat = new THREE.MeshBasicMaterial({
      color: 0xe6fbff,
      transparent: true,
      opacity: 0.28,
      blending: THREE.AdditiveBlending,
    });
    const heart = new THREE.Mesh(new THREE.SphereGeometry(0.42, 24, 24), heartMat);
    root.add(heart);

    // 3. Crisp geodesic neural lattice + glowing vertex nodes + dynamic synapse filaments
    const latticeGeo = new THREE.IcosahedronGeometry(1.18, 1);
    const latticeMat = new THREE.MeshBasicMaterial({
      color: baseColor.clone(),
      wireframe: true,
      transparent: true,
      opacity: 0.78,
      blending: THREE.AdditiveBlending,
    });
    const latticeMesh = new THREE.Mesh(latticeGeo, latticeMat);
    root.add(latticeMesh);

    const vMap = new Map();
    const uniqueVerts = [];
    const lPos = latticeGeo.attributes.position;
    for (let i = 0; i < lPos.count; i++) {
      const vx = lPos.getX(i), vy = lPos.getY(i), vz = lPos.getZ(i);
      const key = `${vx.toFixed(2)},${vy.toFixed(2)},${vz.toFixed(2)}`;
      if (!vMap.has(key)) {
        vMap.set(key, true);
        uniqueVerts.push(new THREE.Vector3(vx, vy, vz));
      }
    }
    const nodePos = new Float32Array(uniqueVerts.length * 3);
    uniqueVerts.forEach((v, i) => {
      nodePos[i * 3] = v.x;
      nodePos[i * 3 + 1] = v.y;
      nodePos[i * 3 + 2] = v.z;
    });
    const nodeGeo = new THREE.BufferGeometry();
    nodeGeo.setAttribute("position", new THREE.BufferAttribute(nodePos, 3));
    const nodeMat = new THREE.PointsMaterial({
      map: glowTex,
      color: 0xffffff,
      size: 0.16,
      transparent: true,
      opacity: 0.92,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const nodePoints = new THREE.Points(nodeGeo, nodeMat);
    latticeMesh.add(nodePoints);

    // Dynamic synapse lines inside lattice
    const synPairs = 14;
    const synArr = new Float32Array(synPairs * 6);
    const synGeo = new THREE.BufferGeometry();
    synGeo.setAttribute("position", new THREE.BufferAttribute(synArr, 3));
    const synMat = new THREE.LineBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.45,
      blending: THREE.AdditiveBlending,
    });
    const synLines = new THREE.LineSegments(synGeo, synMat);
    latticeMesh.add(synLines);
    function randomizeSynapses() {
      for (let i = 0; i < synPairs; i++) {
        const a = uniqueVerts[Math.floor(Math.random() * uniqueVerts.length)];
        const b = uniqueVerts[Math.floor(Math.random() * uniqueVerts.length)];
        synArr[i * 6 + 0] = a.x; synArr[i * 6 + 1] = a.y; synArr[i * 6 + 2] = a.z;
        synArr[i * 6 + 3] = b.x; synArr[i * 6 + 4] = b.y; synArr[i * 6 + 5] = b.z;
      }
      synGeo.attributes.position.needsUpdate = true;
    }
    randomizeSynapses();

    // 4. Precision 72-tick azimuth compass ring
    const ticks = 72;
    const tickArr = new Float32Array(ticks * 6);
    for (let i = 0; i < ticks; i++) {
      const a = (i / ticks) * Math.PI * 2;
      const major = i % 6 === 0;
      const rIn = 1.88;
      const rOut = major ? 2.08 : 1.97;
      tickArr[i * 6 + 0] = Math.cos(a) * rIn; tickArr[i * 6 + 1] = Math.sin(a) * rIn; tickArr[i * 6 + 2] = 0;
      tickArr[i * 6 + 3] = Math.cos(a) * rOut; tickArr[i * 6 + 4] = Math.sin(a) * rOut; tickArr[i * 6 + 5] = 0;
    }
    const compassGeo = new THREE.BufferGeometry();
    compassGeo.setAttribute("position", new THREE.BufferAttribute(tickArr, 3));
    const compassMat = new THREE.LineBasicMaterial({
      color: baseColor.clone(),
      transparent: true,
      opacity: 0.65,
      blending: THREE.AdditiveBlending,
    });
    const compassRing = new THREE.LineSegments(compassGeo, compassMat);
    compassRing.rotation.x = Math.PI / 2.25;
    root.add(compassRing);

    // 5. Three counter-rotating segmented Stark arc-reactor rings
    const ringGroups = [];
    const ringDefs = [
      { r: 1.56, tube: 0.019, segs: 3, arc: Math.PI * 0.46, rx: Math.PI / 2.1, ry: 0.15, spd: 0.42, op: 0.85 },
      { r: 1.98, tube: 0.016, segs: 4, arc: Math.PI * 0.3, rx: 0.72, ry: Math.PI / 3.2, spd: -0.31, op: 0.68 },
      { r: 2.34, tube: 0.013, segs: 2, arc: Math.PI * 0.68, rx: -0.58, ry: 0.35, spd: 0.22, op: 0.46 },
    ];
    for (const d of ringDefs) {
      const grp = new THREE.Group();
      grp.rotation.x = d.rx;
      grp.rotation.y = d.ry;
      const mat = new THREE.MeshBasicMaterial({
        color: baseColor.clone(),
        transparent: true,
        opacity: d.op,
        blending: THREE.AdditiveBlending,
      });
      for (let s = 0; s < d.segs; s++) {
        const m = new THREE.Mesh(new THREE.TorusGeometry(d.r, d.tube, 8, 56, d.arc), mat);
        m.rotation.z = (s * Math.PI * 2) / d.segs;
        grp.add(m);
      }
      root.add(grp);
      ringGroups.push({ grp, mat, baseOp: d.op, spd: d.spd });
    }

    // 6. 4 live Homeostatic Drive orbital arcs
    const driveNames = ["connection", "competence", "curiosity", "compute"];
    const driveColors = [0x10f5a8, 0x38f2ff, 0xb694ff, 0xffb020];
    const driveArcs = [];
    for (let i = 0; i < 4; i++) {
      const mat = new THREE.MeshBasicMaterial({
        color: driveColors[i],
        transparent: true,
        opacity: 0.78,
        blending: THREE.AdditiveBlending,
      });
      const mesh = new THREE.Mesh(new THREE.TorusGeometry(1.36 + i * 0.13, 0.022, 8, 48, Math.PI * 0.58), mat);
      mesh.rotation.z = (i * Math.PI) / 2;
      mesh.rotation.x = Math.PI / 2.55 + (i % 2 === 0 ? 0.28 : -0.28);
      root.add(mesh);
      driveArcs.push({ name: driveNames[i], mesh, mat });
    }

    // 7. Dual-depth soft circular glowing particle field (900 particles)
    function makeParticleCloud(count, rMin, rMax, size, op) {
      const pos = new Float32Array(count * 3);
      for (let i = 0; i < count; i++) {
        const r = rMin + Math.random() * (rMax - rMin);
        const theta = Math.random() * Math.PI * 2;
        const phi = Math.acos(2 * Math.random() - 1);
        pos[i * 3] = r * Math.sin(phi) * Math.cos(theta);
        pos[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta);
        pos[i * 3 + 2] = r * Math.cos(phi);
      }
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
      const mat = new THREE.PointsMaterial({
        map: glowTex,
        color: baseColor.clone(),
        size,
        transparent: true,
        opacity: op,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      return { pts: new THREE.Points(geo, mat), mat };
    }
    const innerCloud = makeParticleCloud(450, 1.35, 2.55, 0.09, 0.75);
    const outerCloud = makeParticleCloud(450, 2.8, 5.4, 0.075, 0.42);
    root.add(innerCloud.pts);
    root.add(outerCloud.pts);

    // 8. Subtle holographic floor radar plane for unmistakable 3D spatial depth
    const floorGroup = new THREE.Group();
    floorGroup.position.y = -2.25;
    scene.add(floorGroup);
    const radarMat = new THREE.LineBasicMaterial({
      color: baseColor.clone(),
      transparent: true,
      opacity: 0.16,
      blending: THREE.AdditiveBlending,
    });
    for (const rr of [1.2, 2.2, 3.3, 4.5]) {
      const pts = [];
      for (let i = 0; i <= 64; i++) {
        const a = (i / 64) * Math.PI * 2;
        pts.push(new THREE.Vector3(Math.cos(a) * rr, 0, Math.sin(a) * rr));
      }
      floorGroup.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), radarMat));
    }
    const spokeArr = new Float32Array(8 * 6);
    for (let i = 0; i < 8; i++) {
      const a = (i / 8) * Math.PI * 2;
      spokeArr[i * 6 + 0] = Math.cos(a) * 1.2; spokeArr[i * 6 + 1] = 0; spokeArr[i * 6 + 2] = Math.sin(a) * 1.2;
      spokeArr[i * 6 + 3] = Math.cos(a) * 4.5; spokeArr[i * 6 + 4] = 0; spokeArr[i * 6 + 5] = Math.sin(a) * 4.5;
    }
    floorGroup.add(new THREE.LineSegments(new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(spokeArr, 3)), radarMat));
    const sweepGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 0.01, 0), new THREE.Vector3(4.5, 0.01, 0)]);
    const sweepMat = new THREE.LineBasicMaterial({ color: 0x38f2ff, transparent: true, opacity: 0.52, blending: THREE.AdditiveBlending });
    const sweepLine = new THREE.Line(sweepGeo, sweepMat);
    floorGroup.add(sweepLine);

    // 9. Double expanding holographic shockwaves on live events
    const waves = [];
    holo.triggerShockwave = (hexColor) => {
      state.pulseEnergy = Math.min(1.6, state.pulseEnergy + 0.9);
      randomizeSynapses();
      const col = hexColor || targetColor.getHex();
      for (const delay of [0, 0.14]) {
        const wg = new THREE.RingGeometry(0.95, 1.07, 72);
        const wm = new THREE.MeshBasicMaterial({
          color: col,
          side: THREE.DoubleSide,
          transparent: true,
          opacity: 0,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        });
        const w = new THREE.Mesh(wg, wm);
        w.rotation.x = Math.random() * 0.5 - 0.25;
        w.rotation.y = Math.random() * 0.5 - 0.25;
        root.add(w);
        waves.push({ mesh: w, mat: wm, age: -delay });
      }
    };

    // Momentum / inertia orbit drag + mouse parallax
    let dragging = false, lastX = 0, lastY = 0;
    let rotX = 0, rotY = 0, velX = 0, velY = 0;
    let hoverX = 0, hoverY = 0;
    canvas.addEventListener("pointerdown", (e) => {
      dragging = true;
      lastX = e.clientX;
      lastY = e.clientY;
    });
    window.addEventListener("pointerup", () => { dragging = false; });
    window.addEventListener("pointermove", (e) => {
      if (dragging) {
        const dx = e.clientX - lastX;
        const dy = e.clientY - lastY;
        velY = dx * 0.008;
        velX = dy * 0.008;
        rotY += velY;
        rotX = Math.max(-0.85, Math.min(0.85, rotX + velX));
        lastX = e.clientX;
        lastY = e.clientY;
      } else {
        hoverX = (e.clientX / window.innerWidth - 0.5) * 0.38;
        hoverY = (e.clientY / window.innerHeight - 0.5) * 0.26;
      }
    });

    window.addEventListener("resize", () => {
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    });

    const clock = new THREE.Clock();
    let synTimer = 0;
    function animate() {
      requestAnimationFrame(animate);
      const dt = Math.min(0.05, clock.getDelta());
      const t = clock.elapsedTime;

      const aro = Number(((state.emotion && state.emotion.affect) || {}).arousal || 0);
      const isActive = state.mode === "thinking" || state.mode === "working";
      const isListening = state.mode === "listening";
      const isSpeaking = state.activeSources.size > 0 || state.mode === "speaking";
      const voiceBoost = state.micLevel * 2.0 + (isSpeaking ? 0.32 + Math.sin(t * 14) * 0.12 : 0);
      const speed = 0.65 + Math.max(-0.25, aro) * 0.8 + state.pulseEnergy * 1.45 + (isActive ? 0.85 : 0) + voiceBoost * 0.7;
      state.pulseEnergy = Math.max(0, state.pulseEnergy - dt * 1.15);

      const info = dominantEmotionInfo(state.emotion);
      if (isListening) targetColor.setHex(0x38f2ff);
      else if (isActive) targetColor.setHex(0xffc857);
      else targetColor.setHex(info.hex);
      baseColor.lerp(targetColor, 0.05);
      accentColor.copy(baseColor).offsetHSL(0.03, 0, 0.18);

      // Update plasma vertex undulation
      const amp = 0.035 + (isActive ? 0.045 : 0) + voiceBoost * 0.08 + state.pulseEnergy * 0.05;
      const arr = pAttr.array;
      for (let i = 0; i < arr.length; i += 3) {
        const bx = baseVerts[i], by = baseVerts[i + 1], bz = baseVerts[i + 2];
        const wave = Math.sin(bx * 4.2 + t * 2.6 * speed) * Math.cos(by * 3.8 - t * 2.1) * Math.sin(bz * 4.0 + t * 1.9);
        const s = 1 + wave * amp;
        arr[i] = bx * s;
        arr[i + 1] = by * s;
        arr[i + 2] = bz * s;
      }
      pAttr.needsUpdate = true;

      plasmaMat.color.copy(baseColor);
      plasmaMat.opacity = Math.min(0.85, 0.38 + state.pulseEnergy * 0.25 + voiceBoost * 0.18);
      plasmaCore.rotation.y -= dt * 0.24 * speed;
      plasmaCore.rotation.x += dt * 0.15 * speed;

      const coreScale = 1 + Math.sin(t * (2.4 + Math.max(0, aro) * 2.2)) * 0.05 + state.pulseEnergy * 0.14 + voiceBoost * 0.16;
      heart.scale.setScalar(coreScale);
      heartMat.opacity = Math.min(0.75, 0.24 + state.pulseEnergy * 0.25 + voiceBoost * 0.2);

      innerHaloMat.color.copy(baseColor);
      innerHalo.scale.setScalar(2.3 + coreScale * 0.35 + voiceBoost * 0.9);
      innerHaloMat.opacity = Math.min(0.95, 0.58 + state.pulseEnergy * 0.25 + voiceBoost * 0.2);
      outerHaloMat.color.copy(baseColor);
      outerHalo.scale.setScalar(4.6 + Math.sin(t * 1.4) * 0.25 + state.pulseEnergy * 0.8);
      outerHaloMat.opacity = Math.min(0.45, 0.2 + state.pulseEnergy * 0.14 + voiceBoost * 0.08);

      latticeMat.color.copy(accentColor);
      latticeMesh.scale.setScalar(1 + state.pulseEnergy * 0.07 + voiceBoost * 0.09);
      latticeMesh.rotation.y += dt * 0.28 * speed;
      latticeMesh.rotation.x += dt * 0.14 * speed;
      nodeMat.color.copy(accentColor);

      synTimer += dt * (isActive ? 5.5 : 1.0 + voiceBoost * 3);
      if (synTimer > 0.7) {
        synTimer = 0;
        randomizeSynapses();
      }
      synMat.opacity = Math.min(0.9, (isActive ? 0.65 : 0.28) + state.pulseEnergy * 0.3 + voiceBoost * 0.25);

      compassMat.color.copy(baseColor);
      compassRing.rotation.z += dt * 0.12 * speed;

      for (const rg of ringGroups) {
        rg.grp.rotation.z += dt * rg.spd * speed;
        rg.mat.color.copy(baseColor);
        rg.mat.opacity = Math.min(0.98, rg.baseOp + state.pulseEnergy * 0.18 + (isActive ? 0.12 : 0));
      }

      const driveLevels = ((state.emotion && state.emotion.inner) || {}).levels || {};
      driveArcs.forEach((arc, i) => {
        const raw = Number(driveLevels[arc.name] ?? 0.5);
        const norm = Math.max(0.18, Math.min(1, raw < 0 ? 0.18 : raw));
        arc.mesh.scale.setScalar(0.94 + norm * 0.18);
        arc.mesh.rotation.z += dt * (i % 2 === 0 ? 0.26 : -0.22) * speed;
        arc.mat.opacity = raw < 0 ? 0.9 : 0.42 + norm * 0.48;
        if (arc.name === "compute") arc.mat.color.setHex(raw < 0 ? 0xff476f : 0xffb020);
      });

      innerCloud.mat.color.copy(baseColor);
      outerCloud.mat.color.copy(accentColor);
      innerCloud.pts.rotation.y += dt * 0.08 * speed;
      innerCloud.pts.rotation.x = Math.sin(t * 0.22) * 0.14;
      outerCloud.pts.rotation.y -= dt * 0.03 * speed;

      radarMat.color.copy(baseColor);
      sweepMat.color.copy(accentColor);
      sweepLine.rotation.y -= dt * (isActive ? 2.2 : 0.85);

      // Momentum damping & subtle idle drift
      if (!dragging) {
        rotY += velY;
        rotX = Math.max(-0.85, Math.min(0.85, rotX + velX));
        velX *= 0.92;
        velY *= 0.92;
        rotX *= 0.992;
      }
      root.rotation.y += (rotY + hoverX - root.rotation.y) * 0.08;
      root.rotation.x += (rotX + hoverY - root.rotation.x) * 0.08;

      for (let i = waves.length - 1; i >= 0; i--) {
        const w = waves[i];
        w.age += dt;
        if (w.age < 0) continue;
        const s = 1 + w.age * 3.1;
        w.mesh.scale.setScalar(s);
        w.mat.opacity = Math.max(0, 0.88 - w.age * 0.82);
        if (w.age > 1.1) {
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
      t += 0.02;
      ctx.fillStyle = "#030712";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      const cx = canvas.width / 2;
      const cy = canvas.height / 2;
      const r = Math.min(cx, cy) * 0.28 + Math.sin(t * 2) * 8 + state.micLevel * 35;
      const grad = ctx.createRadialGradient(cx, cy, 4, cx, cy, r * 1.6);
      grad.addColorStop(0, "rgba(56,242,255,0.4)");
      grad.addColorStop(1, "rgba(3,7,18,0)");
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.strokeStyle = "#38f2ff";
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.arc(cx, cy, r, t, t + Math.PI * 1.45);
      ctx.stroke();
      ctx.strokeStyle = "rgba(56,242,255,0.45)";
      ctx.beginPath();
      ctx.arc(cx, cy, r * 1.32, -t * 0.8, -t * 0.8 + Math.PI * 1.25);
      ctx.stroke();
    }
    frame();
  }

  // ---- Draggable floating windows (desktop) ----
  function makeDraggable(winEl) {
    if (!winEl) return;
    const handle = winEl.querySelector("[data-drag-target]");
    if (!handle) return;
    let drag = false, sx = 0, sy = 0, ox = 0, oy = 0;
    handle.addEventListener("pointerdown", (e) => {
      if (e.target.closest("button")) return;
      if (window.innerWidth <= 720) return;
      drag = true;
      const rect = winEl.getBoundingClientRect();
      sx = e.clientX;
      sy = e.clientY;
      ox = rect.left;
      oy = rect.top;
      handle.setPointerCapture(e.pointerId);
    });
    handle.addEventListener("pointermove", (e) => {
      if (!drag) return;
      const nx = Math.max(8, Math.min(window.innerWidth - 160, ox + (e.clientX - sx)));
      const ny = Math.max(8, Math.min(window.innerHeight - 100, oy + (e.clientY - sy)));
      winEl.style.left = `${nx}px`;
      winEl.style.top = `${ny}px`;
      winEl.style.right = "auto";
    });
    handle.addEventListener("pointerup", () => { drag = false; });
  }

  // ---- HUD Updates ----
  function setLiveDot(online) {
    $("live-dot").classList.toggle("offline", !online);
  }

  function setWhisper(text, mode = null) {
    $("whisper-state").textContent = text;
    if (mode !== null) state.mode = mode;
    const active = state.mode === "thinking" || state.mode === "working" || state.mode === "listening";
    $("whisper-scan").classList.toggle("active", active);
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
    const info = dominantEmotionInfo(em);
    const topStr = info.pct >= 0.05 ? `${info.name.toUpperCase()} ${(info.pct * 100).toFixed(0)}% · ` : "";
    $("whisper-metrics").textContent =
      `${topStr}VAL ${v >= 0 ? "+" : ""}${v.toFixed(2)} · ARO ${a >= 0 ? "+" : ""}${a.toFixed(2)} · ${mem} MEM · ${tok} TOK · $${usd}`;

    // Bottom-left Stark micro-telemetry
    $("mini-emo-dot").style.background = info.css;
    $("mini-emo-dot").style.boxShadow = `0 0 8px ${info.css}`;
    $("mini-emo-text").textContent = info.pct >= 0.05 ? `${info.name.toUpperCase()} ${(info.pct * 100).toFixed(0)}%` : "BALANCED";
    $("mini-usage-text").textContent = `${tok} TOK · $${usd} · ${mem} MEM`;
    const levels = ((em.inner || {}).levels) || {};
    const dCols = { connection: "#10f5a8", competence: "#38f2ff", curiosity: "#b694ff", compute: "#ffb020" };
    $("mini-drives").innerHTML = ["connection", "competence", "curiosity", "compute"]
      .map((k) => {
        const raw = Number(levels[k] ?? 0);
        const pct = raw < 0 ? 100 : Math.max(4, Math.min(100, raw * 100));
        const col = k === "compute" && raw < 0 ? "#ff476f" : dCols[k];
        return `<div class="mini-drive-bar" title="${k}: ${raw.toFixed(2)}"><div class="mini-drive-fill" style="width:${pct.toFixed(0)}%;background:${col}"></div></div>`;
      })
      .join("");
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
      joy: "#10f5a8",
      affection: "#b694ff",
      surprise: "#38f2ff",
      sadness: "#4f8cff",
      fear: "#ffb020",
      anger: "#ff476f",
    };
    const emotions = em.emotions || {};
    const keys = Object.keys(emotions).length ? Object.keys(emotions) : Object.keys(emoColors);
    $("emotions-grid").innerHTML = keys
      .map((k) => {
        const v = Math.max(0, Math.min(1, Number(emotions[k] || 0)));
        return `<div class="meter-item">
          <div class="meter-head"><span>${esc(k)}</span><span>${(v * 100).toFixed(0)}%</span></div>
          <div class="meter-track"><div class="meter-fill" style="width:${(v * 100).toFixed(1)}%;background:${emoColors[k] || "#38f2ff"}"></div></div>
        </div>`;
      })
      .join("");

    const inner = em.inner || {};
    const levels = inner.levels || {};
    $("drives-grid").innerHTML = Object.keys(levels).length
      ? Object.entries(levels)
          .map(([k, raw]) => {
            const n = Number(raw || 0);
            const pct = Math.max(0, Math.min(100, n < 0 ? 100 : n * 100));
            const col = n < 0 ? "#ff476f" : (n < 0.35 ? "#ffb020" : "#38f2ff");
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

  // ---- Dynamic Popup Terminals (capped, auto-dismissing, pinnable!) ----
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
      holo.triggerShockwave(0xff476f);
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
    if (k === "conversation") return { cls: "ok", title: `💬 ${(ev.entry && ev.entry.source) || "Chat"} turn`, body: (ev.entry && ev.entry.user) || "" };
    if (k === "chat_reset") return { cls: "warn", title: "↺ Shared chat context reset", body: "" };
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

  function sourceLabel(c) {
    if (c && c.source) return c.source;
    const sid = String((c && c.session_id) || "");
    if (sid === "dashboard" || sid.startsWith("dash_")) return "Laptop";
    if (/^[0-9a-f]{32}$/i.test(sid)) return "Phone";
    return "Web";
  }

  function convHtml(c) {
    const tools = (c.tools || []).map((t) => `<span class="tool-pill">${esc(t)}</span>`).join("");
    const src = sourceLabel(c);
    return `<div class="conv-item">
      <div class="row-between"><span class="muted">${esc(c.time || "")}</span><span class="tool-pill">${esc(src)}</span></div>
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
    if (state.mode === "speaking") setWhisper("IDLE · STANDBY", "idle");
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
    setWhisper("SPEAKING…", "speaking");
    src.onended = () => {
      state.activeSources.delete(src);
      if (!state.activeSources.size) {
        $("stop-audio-btn").classList.add("hidden");
        if (state.mode === "speaking") setWhisper("IDLE · STANDBY", "idle");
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
      setWhisper(`EXECUTING · ${ev.label || ev.tool}`, "working");
      holo.triggerShockwave(0x38f2ff);
    } else if (ev.kind === "tool_end") {
      setWhisper("IDLE · STANDBY", "idle");
      holo.triggerShockwave(ev.ok ? 0x10f5a8 : 0xff476f);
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
      holo.triggerShockwave(0x10f5a8);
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
      holo.triggerShockwave(dominantEmotionInfo(state.emotion).hex);
    } else if (ev.kind === "conversation") {
      const entry = ev.entry || {};
      const src = sourceLabel(entry);
      const el = $("conv-list");
      const empty = el.querySelector(".empty-inline");
      if (empty) empty.remove();
      el.insertAdjacentHTML("beforeend", convHtml(entry));
      el.scrollTop = el.scrollHeight;
      if (src === "Phone" && !$("cmd-send").disabled && !state.isRecording && entry.reply) {
        showReplyBanner(`[Phone] ${entry.reply}`, 7000);
      }
      fetch("/api/mission/state").then((r) => (r.ok ? r.json() : null)).then((d) => d && renderEmotion(d.emotion)).catch(() => {});
    } else if (ev.kind === "chat_reset") {
      setWhisper("CONTEXT CLEARED", "idle");
      showReplyBanner("Shared Phone + Laptop chat context cleared.", 4000);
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

  $("hud-mini").addEventListener("click", () => toggleDrawer("drawer-engine"));
  $("cmd-reply-close").addEventListener("click", () => $("cmd-reply").classList.add("hidden"));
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

  // Human-in-the-loop click & type controls on live browser viewport
  $("browser-frame").addEventListener("click", async (ev) => {
    const img = $("browser-frame");
    const rect = img.getBoundingClientRect();
    const natW = img.naturalWidth || 1280;
    const natH = img.naturalHeight || 800;
    if (!rect.width || !rect.height) return;

    // Account for object-fit: contain letterboxing
    const scale = Math.min(rect.width / natW, rect.height / natH);
    const drawW = natW * scale;
    const drawH = natH * scale;
    const offX = (rect.width - drawW) / 2;
    const offY = (rect.height - drawH) / 2;
    const relX = ev.clientX - rect.left - offX;
    const relY = ev.clientY - rect.top - offY;
    if (relX < 0 || relY < 0 || relX > drawW || relY > drawH) return;

    const x = Math.round((relX / drawW) * 1280);
    const y = Math.round((relY / drawH) * 800);

    const stage = $("browser-stage");
    if (stage) {
      const sRect = stage.getBoundingClientRect();
      const ripple = document.createElement("div");
      ripple.className = "click-ripple";
      ripple.style.left = `${ev.clientX - sRect.left}px`;
      ripple.style.top = `${ev.clientY - sRect.top}px`;
      stage.appendChild(ripple);
      setTimeout(() => ripple.remove(), 600);
    }

    try {
      const r = await fetch("/api/mission/browser/click", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ x, y }),
      });
      if (r.ok) {
        const d = await r.json();
        if (d.browser) {
          $("browser-url").textContent = d.browser.url || $("browser-url").textContent;
          $("browser-action").textContent = d.browser.last_action || `click (${x},${y})`;
        }
        refreshBrowserFrame(true);
      }
    } catch (_) {}
  });

  async function sendBrowserType(payload) {
    try {
      const r = await fetch("/api/mission/browser/type", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (r.ok) {
        const d = await r.json();
        if (d.browser) {
          $("browser-url").textContent = d.browser.url || $("browser-url").textContent;
          $("browser-action").textContent = d.browser.last_action || "human input";
        }
        refreshBrowserFrame(true);
        return true;
      }
    } catch (_) {}
    return false;
  }

  $("browser-type-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const inp = $("browser-type-input");
    const text = inp.value;
    if (!text) return;
    const ok = await sendBrowserType({ text, submit: false });
    if (ok) inp.value = "";
  });
  $("btn-browser-enter").addEventListener("click", () => sendBrowserType({ text: "", key: "Enter" }));
  $("btn-browser-bs").addEventListener("click", () => sendBrowserType({ text: "", key: "Backspace" }));
  $("btn-clear-feed").addEventListener("click", () => {
    $("activity-feed").innerHTML = `<div class="empty-inline">Waiting for live events…</div>`;
  });
  $("btn-reset-chat").addEventListener("click", async () => {
    const r = await fetch("/api/mission/chat/reset", { method: "POST" });
    if (r.ok) {
      setWhisper("CONTEXT CLEARED", "idle");
      showReplyBanner("Shared Phone + Laptop context reset.", 4000);
    }
  });

  // ---- Command Sender (shared by typing & voice mic) ----
  function showReplyBanner(msg, autoHideMs = 0) {
    const replyEl = $("cmd-reply");
    if (state.replyHideTimer) clearTimeout(state.replyHideTimer);
    $("cmd-reply-text").textContent = msg;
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
    setWhisper("THINKING…", "thinking");
    holo.triggerShockwave(0xb694ff);
    replyEl.classList.add("hidden");
    let reply = "";
    try {
      const resp = await fetch("/api/stream_chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: clean, session_id: state.sessionId }),
      });
      if (!resp.ok) {
        setWhisper("ERROR", "idle");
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
            if (ev.type === "status") setWhisper(ev.text || "WORKING…", "working");
            else if (ev.type === "text") {
              reply += ev.text || "";
              $("cmd-reply-text").textContent = reply;
              replyEl.classList.remove("hidden");
            } else if (ev.type === "audio" && ev.pcm) {
              playPcm16(ev.pcm, ev.sample_rate);
            }
          } catch (_) {}
        }
      }
      if (!state.activeSources.size) setWhisper("IDLE · STANDBY", "idle");
      state.replyHideTimer = setTimeout(() => replyEl.classList.add("hidden"), 9000);
    } catch (err) {
      setWhisper("ERROR", "idle");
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
      setWhisper("MIC HEARD SILENCE", "idle");
      showReplyBanner("Mic heard silence — check your laptop input device/volume.", 5000);
      setTimeout(() => {
        if (!state.isRecording && !state.isTranscribing) setWhisper("IDLE · STANDBY", "idle");
      }, 2200);
      return;
    }

    state.isTranscribing = true;
    setMicUi("transcribing");
    setWhisper("TRANSCRIBING…", "thinking");
    try {
      const wavBlob = encodeWav16k(chunks, rate);
      const b64 = await blobToBase64(wavBlob);
      const resp = await fetch("/api/transcribe", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ audio_b64: b64, mime_type: "audio/wav" }),
      });
      if (!resp.ok) {
        setWhisper("IDLE · STANDBY", "idle");
        showReplyBanner(`Transcription failed (HTTP ${resp.status})`, 6000);
        return;
      }
      const data = await resp.json();
      const transcript = (data.text || "").trim();
      if (!transcript) {
        setWhisper("NO SPEECH DETECTED", "idle");
        setTimeout(() => {
          if (!state.isRecording && !state.isTranscribing) setWhisper("IDLE · STANDBY", "idle");
        }, 1800);
        return;
      }
      showReplyBanner(`You: ${transcript}`, 4000);
      await sendCommand(transcript);
    } catch (err) {
      setWhisper("ERROR", "idle");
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
          setWhisper("HEARING VOICE…", "listening");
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
    setWhisper("LISTENING · SPEAK NOW", "listening");
    holo.triggerShockwave(0x38f2ff);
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
      setWhisper("LISTENING · SPEAK NOW", "listening");
      holo.triggerShockwave(0x38f2ff);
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
        setWhisper("HEARING VOICE…", "listening");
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
        setWhisper("NO SPEECH DETECTED", "idle");
        setTimeout(() => {
          if (!state.isRecording && !state.isTranscribing) setWhisper("IDLE · STANDBY", "idle");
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
      renderBrowserMeta(d.browser);
      for (const t of d.terminals || []) state.terminals.set(t.id, t);
      renderTerminalsList();
      for (const id of state.openPopups) updatePopup(id);
    } catch (_) {}
  }, 5000);

  makeDraggable($("browser-float"));
  init3D();
  loadState().then(connectStream);
})();
