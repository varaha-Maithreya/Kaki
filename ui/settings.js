/*
 * Kaki: settings drawer, first-run setup wizard, animated guides and live status chips.
 *
 * Self-contained: add settings.css + settings.js to any page. Every class is namespaced `jz-`.
 *
 *   window.KakiSettings.open('brain' | 'voice' | 'guides')
 *   window.KakiSettings.openGuide(id)          window.KakiSettings.openWizard()
 *   window.KakiSettings.status                 latest /api/status (also fired as a `kaki:status` event)
 *   window.KakiVoice.speak(text) / .cancel() / .speaking   browser voice, for when no GPU voice runs
 *
 * If the page has an element #kaki-settings-slot, the chips and buttons mount inside it; otherwise
 * they float in the top-right corner.
 */
(() => {
    'use strict';

    const REPO = 'https://github.com/varaha-Maithreya/Kaki';
    const WORKER_CMD = `git clone ${REPO} && bash Kaki/scripts/start_worker.sh`;
    const WORKER_CMD_WIN = `git clone ${REPO} && Kaki\\start_worker.bat`;
    const REDUCE_MOTION = !!(window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches);
    const EMOJI = {
        ollama: '🦙', lmstudio: '🖥️', gemini: '✨', openai: '🌀', anthropic: '✳️',
        groq: '⚡', openrouter: '🔀', custom: '🔧', crm: '🏢',
    };
    const FEATURED = ['gemini', 'ollama', 'groq'];

    // ------------------------------------------------------------------ DOM helpers
    function el(tag, opts, ...kids) {
        const node = document.createElement(tag);
        if (opts) {
            for (const [k, v] of Object.entries(opts)) {
                if (v == null || v === false) continue;
                if (k === 'class') node.className = v;
                else if (k === 'text') node.textContent = v;
                else if (k === 'style') for (const [p, val] of Object.entries(v)) node.style.setProperty(p, val);
                else if (k === 'dataset') Object.assign(node.dataset, v);
                else if (k.startsWith('on') && typeof v === 'function') node.addEventListener(k.slice(2), v);
                else if (v === true) node.setAttribute(k, '');
                else node.setAttribute(k, v);
            }
        }
        for (const kid of kids.flat(Infinity)) {
            if (kid == null || kid === false) continue;
            node.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
        }
        return node;
    }

    const ICONS = {
        gear: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06A1.65 1.65 0 0 0 4.68 15a1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06A1.65 1.65 0 0 0 9 4.68a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06A1.65 1.65 0 0 0 19.4 9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>',
        help: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="10"/><path d="M9.1 9a3 3 0 0 1 5.8 1c0 2-3 3-3 3"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
        close: '<svg viewBox="0 0 24 24"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>',
        check: '<svg viewBox="0 0 24 24"><polyline points="20 6 9 17 4 12"/></svg>',
        alert: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>',
        eye: '<svg viewBox="0 0 24 24"><path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/></svg>',
        eyeOff: '<svg viewBox="0 0 24 24"><path d="M17.94 17.94A10.07 10.07 0 0 1 12 20c-7 0-11-8-11-8a18.45 18.45 0 0 1 5.06-5.94M9.9 4.24A9.12 9.12 0 0 1 12 4c7 0 11 8 11 8a18.5 18.5 0 0 1-2.16 3.19m-6.72-1.07a3 3 0 1 1-4.24-4.24"/><line x1="1" y1="1" x2="23" y2="23"/></svg>',
        copy: '<svg viewBox="0 0 24 24"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>',
        play: '<svg viewBox="0 0 24 24"><polygon points="6 4 20 12 6 20 6 4"/></svg>',
        pause: '<svg viewBox="0 0 24 24"><rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/></svg>',
        prev: '<svg viewBox="0 0 24 24"><polyline points="15 18 9 12 15 6"/></svg>',
        next: '<svg viewBox="0 0 24 24"><polyline points="9 18 15 12 9 6"/></svg>',
        external: '<svg viewBox="0 0 24 24"><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/><polyline points="15 3 21 3 21 9"/><line x1="10" y1="14" x2="21" y2="3"/></svg>',
        mic: '<svg viewBox="0 0 24 24"><path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" y1="19" x2="12" y2="23"/></svg>',
        lock: '<svg viewBox="0 0 24 24"><rect x="3" y="11" width="18" height="11" rx="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/></svg>',
        cursor: '<svg viewBox="0 0 24 24"><path d="M4 2l16 9.5-7 1.5-3.5 7z"/></svg>',
        refresh: '<svg viewBox="0 0 24 24"><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/></svg>',
        book: '<svg viewBox="0 0 24 24"><path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/></svg>',
    };

    function icon(name, cls = 'jz-ic') {
        const t = document.createElement('template');
        t.innerHTML = ICONS[name];          // trusted constants only
        const s = t.content.firstElementChild;
        s.setAttribute('class', cls);
        s.setAttribute('aria-hidden', 'true');
        return s;
    }

    const fmtMs = (ms) => (ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`);

    function store(key, value) {
        try {
            if (value === undefined) return sessionStorage.getItem(key);
            sessionStorage.setItem(key, value);
        } catch (e) { /* storage blocked: fine */ }
        return null;
    }

    async function copyText(text, btn) {
        try {
            await navigator.clipboard.writeText(text);
        } catch (e) {
            const ta = el('textarea', { class: 'jz-offscreen' });
            ta.value = text;
            document.body.append(ta);
            ta.select();
            try { document.execCommand('copy'); } catch (e2) { /* ignore */ }
            ta.remove();
        }
        if (btn) {
            btn.classList.add('is-copied');
            setTimeout(() => btn.classList.remove('is-copied'), 1400);
        }
        toast('Copied to clipboard');
    }

    // ------------------------------------------------------------------ API + state
    async function api(path, body) {
        const opts = body === undefined ? {} : {
            method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
        };
        const r = await fetch(path, opts);
        let data = null;
        try { data = await r.json(); } catch (e) { /* not JSON */ }
        if (!r.ok) {
            const d = data && data.detail;
            throw new Error((typeof d === 'string' ? d : d ? JSON.stringify(d) : '') || `Request failed (${r.status})`);
        }
        return data;
    }

    const S = { settings: null, providers: [], byId: {}, gpus: [], status: null, offline: false, loaded: {} };
    const statusListeners = new Set();

    function onStatus(fn) {
        statusListeners.add(fn);
        return () => statusListeners.delete(fn);
    }

    function setStatus(st) {
        S.status = st;
        S.offline = false;
        renderChips();
        for (const fn of [...statusListeners]) fn(st);
        window.dispatchEvent(new CustomEvent('kaki:status', { detail: st }));
        schedulePoll();
    }

    async function loadAll() {
        const d = await api('/api/settings');
        S.settings = d.settings;
        S.providers = d.providers;
        S.byId = Object.fromEntries(d.providers.map((p) => [p.id, p]));
        S.gpus = d.gpus || [];
        setStatus(d.status);
    }

    let pollTimer = null;
    function schedulePoll() {
        clearTimeout(pollTimer);
        const loading = S.status && S.status.voice && S.status.voice.state === 'loading';
        const fast = loading || S.offline || document.querySelector('.jz-drawer.is-open, .jz-wiz');
        pollTimer = setTimeout(async () => {
            try {
                if (!S.settings) await loadAll();
                else setStatus(await api('/api/status'));
            } catch (e) {
                S.offline = true;
                renderChips();
                schedulePoll();
            }
        }, fast ? 2000 : 10000);
    }

    async function saveSettings(patch) {
        const res = await api('/api/settings', patch);
        S.settings = res.settings;
        setStatus(res.status);
        return res;
    }

    // ------------------------------------------------------------------ browser voice
    const KakiVoice = (() => {
        const supported = 'speechSynthesis' in window;
        let voice = null;
        let pending = 0;
        const PREFERRED = /(aria|jenny|samantha|zira|ava|allison|google us english|female)/i;
        function pick() {
            if (!supported) return;
            const voices = speechSynthesis.getVoices().filter((v) => /^en/i.test(v.lang));
            voice = voices.find((v) => PREFERRED.test(v.name)) || voices[0] || null;
        }
        if (supported) {
            pick();
            speechSynthesis.addEventListener('voiceschanged', pick);
        }
        return {
            supported,
            speak(text, { onstart, onend } = {}) {
                if (!supported || !text) return;
                const u = new SpeechSynthesisUtterance(text);
                if (voice) u.voice = voice;
                u.rate = 1.03;
                u.pitch = 1.08;
                pending++;
                u.onstart = () => onstart && onstart();
                u.onend = u.onerror = () => {
                    pending = Math.max(0, pending - 1);
                    if (onend) onend();
                };
                speechSynthesis.speak(u);
            },
            cancel() {
                if (!supported) return;
                pending = 0;
                speechSynthesis.cancel();
            },
            get speaking() { return supported && (pending > 0 || speechSynthesis.speaking); },
        };
    })();

    // ------------------------------------------------------------------ status chips
    let chipBrain, chipVoice, launcher;

    function shortModel(m) {
        const s = String(m || '').split('/').pop();
        return s.length > 22 ? s.slice(0, 21) + '…' : s;
    }

    function brainChip(st) {
        if (S.offline) return ['offline', 'Server offline'];
        if (!st) return ['loading', 'Connecting…'];
        const b = st.brain;
        if (b.state === 'unconfigured') return ['warn', 'Choose a brain'];
        if (b.state === 'error') return ['error', `${b.name || 'Brain'}: needs attention`];
        return ['ready', b.model ? `${b.name} · ${shortModel(b.model)}` : b.name];
    }

    function voiceChip(st) {
        if (S.offline) return ['offline', 'Voice offline'];
        if (!st) return ['loading', 'Connecting…'];
        const v = st.voice;
        if (v.state === 'browser') return ['ready', 'Browser voice'];
        if (v.state === 'loading') return ['loading', v.mode === 'remote' ? 'Cloud voice starting…' : v.mode === 'google' ? 'Google TTS starting…' : 'Voice loading…'];
        if (v.state === 'error') return ['error', 'Voice: needs attention'];
        if (v.state === 'waiting' || v.state === 'off') return ['warn', 'Choose a voice'];
        if (v.mode === 'google') return ['ready', `Google TTS${v.engine ? ' · ' + v.engine : ''}`];
        const gpu = v.gpu ? shortModel(String(v.gpu).replace(/NVIDIA |GeForce /g, '')) : '';
        return ['ready', v.mode === 'remote' ? `Cloud GPU${gpu ? ' · ' + gpu : ''}` : `This PC${gpu ? ' · ' + gpu : ''}`];
    }

    function chip(kind, onclick) {
        const dot = el('span', { class: 'jz-chip-dot' });
        const label = el('span', { class: 'jz-chip-label' });
        const b = el('button', { class: 'jz-chip', type: 'button', onclick },
            el('span', { class: 'jz-chip-emoji', text: kind === 'brain' ? '🧠' : '🔊' }), dot, label);
        b._label = label;
        return b;
    }

    function renderChips() {
        if (!chipBrain) return;
        const [bs, bt] = brainChip(S.status);
        const [vs, vt] = voiceChip(S.status);
        chipBrain.dataset.state = bs;
        chipBrain._label.textContent = bt;
        chipBrain.title = `Brain: ${bt}. Click to change.`;
        chipVoice.dataset.state = vs;
        chipVoice._label.textContent = vt;
        const v = S.status && S.status.voice;
        chipVoice.title = v && v.detail ? `${vt}: ${v.detail}` : `Voice: ${vt}. Click to change.`;
    }

    function mountLauncher() {
        chipBrain = chip('brain', () => openDrawer('brain'));
        chipVoice = chip('voice', () => openDrawer('voice'));
        const studio = el('a', { class: 'jz-iconbtn jz-studio', href: 'studio.html', title: 'Voice Studio', hidden: true },
            el('span', { text: '🎭' }));
        launcher = el('div', { class: 'jz-launcher' },
            chipBrain, chipVoice,
            studio,
            el('button', { class: 'jz-iconbtn', type: 'button', title: 'Guides & tutorials', 'aria-label': 'Guides and tutorials', onclick: () => openDrawer('guides') }, icon('help')),
            el('button', { class: 'jz-iconbtn', type: 'button', title: 'Settings', 'aria-label': 'Settings', onclick: () => openDrawer('brain') }, icon('gear')));
        const slot = document.getElementById('kaki-settings-slot');
        if (slot) {
            launcher.classList.add('is-slotted');
            slot.append(launcher);
        } else {
            document.body.append(launcher);
        }
        renderChips();
        fetch('studio.html', { method: 'HEAD' }).then((r) => { if (r.ok) studio.hidden = false; }).catch(() => {});
    }

    // ------------------------------------------------------------------ toasts
    function toast(msg, kind = 'ok') {
        let host = document.querySelector('.jz-toasts');
        if (!host) host = document.body.appendChild(el('div', { class: 'jz-toasts', 'aria-live': 'polite' }));
        const t = el('div', { class: `jz-toast ${kind}` }, icon(kind === 'err' ? 'alert' : 'check'), el('span', { text: msg }));
        host.append(t);
        setTimeout(() => t.classList.add('is-out'), 3400);
        setTimeout(() => t.remove(), 3900);
    }

    // ------------------------------------------------------------------ shared form pieces
    function callout(kind, title, ...rest) {
        return el('div', { class: `jz-callout ${kind}` },
            icon(kind === 'ok' ? 'check' : kind === 'info' ? 'book' : 'alert'),
            el('div', null, el('strong', { text: title }), ...rest));
    }

    function resultBox() {
        const box = el('div', { class: 'jz-result', 'aria-live': 'polite' });
        box.show = (kind, msg, hint) => {
            box.className = `jz-result is-in ${kind}`;
            box.replaceChildren(
                kind === 'busy' ? el('span', { class: 'jz-spinner' }) : icon(kind === 'ok' ? 'check' : 'alert'),
                el('div', null, el('div', { class: 'jz-result-msg', text: msg }), hint && el('div', { class: 'jz-result-hint', text: hint })));
        };
        box.clear = () => { box.className = 'jz-result'; box.replaceChildren(); };
        return box;
    }

    function secretField({ label, saved, placeholder, onInput, links, onClear }) {
        const input = el('input', {
            class: 'jz-input', type: 'password', autocomplete: 'off', spellcheck: 'false',
            placeholder: saved && saved.set ? `Saved (${saved.hint}). Leave blank to keep it.` : placeholder,
            oninput: (e) => onInput(e.target.value.trim()),
        });
        const eye = el('button', {
            class: 'jz-eye', type: 'button', 'aria-label': 'Show or hide',
            onclick: () => {
                const show = input.type === 'password';
                input.type = show ? 'text' : 'password';
                eye.replaceChildren(icon(show ? 'eyeOff' : 'eye'));
            },
        }, icon('eye'));
        return el('div', { class: 'jz-field' },
            el('span', { class: 'jz-label', text: label }),
            el('span', { class: 'jz-inputwrap' }, input, eye),
            (links || (saved && saved.set && onClear)) && el('span', { class: 'jz-links' },
                links,
                saved && saved.set && onClear && el('button', { class: 'jz-linkbtn danger', type: 'button', onclick: onClear, text: 'Remove saved' })));
    }

    function textField({ label, value, placeholder, onInput, help, type = 'text' }) {
        return el('label', { class: 'jz-field' },
            el('span', { class: 'jz-label', text: label }),
            el('input', { class: 'jz-input', type, value: value || '', placeholder, spellcheck: 'false', autocomplete: 'off', oninput: (e) => onInput(e.target.value.trim()) }),
            help && el('span', { class: 'jz-help', text: help }));
    }

    function extLink(href, text) {
        return el('a', { class: 'jz-link', href, target: '_blank', rel: 'noopener noreferrer' }, text, icon('external', 'jz-ic xs'));
    }

    function guideLink(id, text = 'Show me how') {
        return el('button', { class: 'jz-linkbtn guide', type: 'button', onclick: () => openGuide(id) }, icon('play', 'jz-ic xs'), text);
    }

    function tagTone(t) {
        if (/free|private|offline|instant|no gpu/i.test(t)) return 'green';
        if (/fast|best/i.test(t)) return 'cyan';
        if (/paid|pay/i.test(t)) return 'amber';
        return 'violet';
    }

    function cmdBox(cmd, label) {
        const btn = el('button', { class: 'jz-copy', type: 'button', 'aria-label': 'Copy command', onclick: () => copyText(cmd, btn) }, icon('copy'), el('span', { text: 'Copy' }));
        return el('div', { class: 'jz-cmd' }, label && el('div', { class: 'jz-cmd-label', text: label }),
            el('div', { class: 'jz-cmd-row' }, el('code', { text: cmd }), btn));
    }

    // ------------------------------------------------------------------ brain panel
    function brainPanel({ compact = false, preselect, onSaved } = {}) {
        const saved = S.settings;
        const draft = {
            provider: preselect || saved.brain.provider || 'gemini',
            helper: saved.brain.helper || '',
            temperature: saved.brain.temperature ?? 0.8,
            p: {},
        };
        for (const p of S.providers) {
            const s = saved.providers[p.id] || {};
            draft.p[p.id] = { model: s.model || '', base_url: s.base_url || '', api_key: null };
        }
        let filter = 'all';
        let showAll = !compact || !FEATURED.includes(draft.provider);

        const grid = el('div', { class: 'jz-grid' });
        const detail = el('div', { class: 'jz-card jz-detail' });
        const result = resultBox();

        const filters = compact ? null : el('div', { class: 'jz-seg', role: 'tablist', 'aria-label': 'Filter providers' },
            [['all', 'All'], ['local', 'Free & private'], ['cloud', 'Cloud']].map(([id, label]) =>
                el('button', {
                    type: 'button', class: 'jz-seg-btn' + (id === filter ? ' is-on' : ''), text: label,
                    onclick: (e) => {
                        filter = id;
                        [...e.target.parentNode.children].forEach((b) => b.classList.toggle('is-on', b === e.target));
                        renderGrid();
                    },
                })));

        function hasKey(p) {
            return p.local || (saved.providers[p.id] && saved.providers[p.id].api_key.set);
        }

        function renderGrid() {
            const list = S.providers.filter((p) => filter === 'all' || (filter === 'local' ? p.local : !p.local));
            const shown = showAll ? list : list.filter((p) => FEATURED.includes(p.id));
            grid.replaceChildren(...shown.map((p) => {
                const sel = p.id === draft.provider;
                return el('button', {
                    class: 'jz-pcard' + (sel ? ' is-selected' : ''), type: 'button', 'aria-pressed': String(sel),
                    onclick: () => { draft.provider = p.id; result.clear(); renderGrid(); renderDetail(); },
                },
                el('span', { class: 'jz-pcard-emoji', text: EMOJI[p.id] || '🤖' }),
                el('span', { class: 'jz-pcard-name', text: p.name }),
                el('span', { class: 'jz-tags' }, p.tags.slice(0, 2).map((t) => el('span', { class: 'jz-tag', dataset: { tone: tagTone(t) }, text: t }))),
                hasKey(p) && !p.local && el('span', { class: 'jz-pcard-check', title: 'Key saved' }, icon('check', 'jz-ic xs')));
            }));
            if (!showAll) {
                grid.append(el('button', {
                    class: 'jz-pcard jz-pcard-more', type: 'button',
                    onclick: () => { showAll = true; renderGrid(); },
                }, el('span', { class: 'jz-pcard-emoji', text: '➕' }), el('span', { class: 'jz-pcard-name', text: 'More options' }),
                el('span', { class: 'jz-tags' }, el('span', { class: 'jz-tag', text: 'OpenAI, Claude, LM Studio…' }))));
            }
        }

        function probeBody() {
            const d = draft.p[draft.provider];
            return { provider: draft.provider, model: d.model || null, base_url: d.base_url || null, api_key: d.api_key || null };
        }

        function modelField(p) {
            const d = draft.p[p.id];
            const listId = `jz-models-${p.id}-${compact ? 'w' : 'd'}`;
            const input = el('input', {
                class: 'jz-input', list: listId, value: d.model, spellcheck: 'false', autocomplete: 'off',
                placeholder: p.default_model || (p.id === 'lmstudio' ? 'Whatever model is loaded' : 'model name'),
                oninput: (e) => { d.model = e.target.value.trim(); paint(S.loaded[p.id] || p.models); },
            });
            const datalist = el('datalist', { id: listId });
            const chips = el('div', { class: 'jz-mchips' });
            function paint(models) {
                datalist.replaceChildren(...models.map((m) => el('option', { value: m })));
                const current = d.model || p.default_model;
                chips.replaceChildren(...models.slice(0, 8).map((m) => el('button', {
                    type: 'button', class: 'jz-mchip' + (m === current ? ' is-on' : ''), text: m,
                    onclick: () => { d.model = m; input.value = m; paint(models); },
                })));
            }
            paint(S.loaded[p.id] || p.models);
            const loadBtn = el('button', {
                class: 'jz-btn small ghost', type: 'button',
                onclick: async () => {
                    loadBtn.disabled = true;
                    loadBtn.replaceChildren(el('span', { class: 'jz-spinner sm' }), 'Loading…');
                    try {
                        const r = await api('/api/llm/models', probeBody());
                        if (r.ok) {
                            S.loaded[p.id] = r.models;
                            paint(r.models);
                            if (r.models.length) result.show('ok', `Found ${r.models.length} model${r.models.length === 1 ? '' : 's'}. Pick one below.`);
                            else result.show('warn', 'No models found.', p.id === 'ollama' ? 'Open a terminal and run: ollama pull llama3.2' : 'Load a model in the app first.');
                        } else result.show('err', r.error, r.hint);
                    } catch (e) {
                        result.show('err', e.message);
                    } finally {
                        loadBtn.disabled = false;
                        loadBtn.replaceChildren(icon('refresh', 'jz-ic xs'), 'Load models');
                    }
                },
            }, icon('refresh', 'jz-ic xs'), 'Load models');
            return el('div', { class: 'jz-field' },
                el('span', { class: 'jz-label', text: 'Model' }),
                el('div', { class: 'jz-row' }, input, loadBtn), datalist, chips);
        }

        function creativity() {
            const label = el('span', { class: 'jz-range-val' });
            const paint = (v) => { label.textContent = v < 0.4 ? 'Focused' : v < 1 ? 'Balanced' : 'Playful'; };
            paint(draft.temperature);
            return el('label', { class: 'jz-field' },
                el('span', { class: 'jz-label' }, 'Creativity ', label),
                el('input', {
                    class: 'jz-range', type: 'range', min: '0', max: '1.5', step: '0.1', value: String(draft.temperature),
                    oninput: (e) => { draft.temperature = parseFloat(e.target.value); paint(draft.temperature); },
                }));
        }

        function renderDetail() {
            const p = S.byId[draft.provider];
            if (!p) { detail.replaceChildren(); return; }
            const d = draft.p[p.id];
            const keySaved = (saved.providers[p.id] || {}).api_key;
            const isCrm = p.protocol === 'crm';
            const urlField = (asAdvanced) => textField({
                label: isCrm ? 'Agent address' : 'Server address', value: d.base_url,
                placeholder: p.base_url || 'http://127.0.0.1:8080/v1',
                help: asAdvanced ? 'Only change this if your server runs somewhere unusual.' : null,
                onInput: (v) => { d.base_url = v; },
            });
            const keyField = (p.needs_key || p.id === 'custom' || isCrm) && secretField({
                label: isCrm ? 'Bridge secret (AGENT_BRIDGE_SECRET)' : p.needs_key ? 'API key' : 'API key (optional)',
                saved: keySaved,
                placeholder: isCrm ? 'The secret the CRM agent was started with' : 'Paste your key here',
                onInput: (v) => { d.api_key = v || null; },
                onClear: async () => {
                    await saveSettings({ providers: { [p.id]: { api_key: '' } } });
                    toast(`Removed the saved ${p.name} key`);
                    renderDetail();
                },
                links: p.key_url && !p.local && [extLink(p.key_url, 'Get a key'),
                    p.id === 'gemini' ? guideLink('gemini') : !isCrm && p.id !== 'custom' ? guideLink('apikeys') : null],
            });
            const helperField = isCrm && el('label', { class: 'jz-field' },
                el('span', { class: 'jz-label', text: 'Helper model (emotion scoring & skills)' }),
                el('select', {
                    class: 'jz-input', onchange: (e) => { draft.helper = e.target.value; },
                }, el('option', { value: '', text: 'None' }), S.providers.filter((q) => q.protocol !== 'crm').map((q) =>
                    el('option', { value: q.id, text: q.name + (q.needs_key && !hasKey(q) ? ' (add its key first)' : ''), selected: q.id === draft.helper }))),
                el('span', { class: 'jz-help', text: 'The CRM agent does the talking. This model scores emotions and writes skills in the local voice agent (it replaces Gemini there).' }));

            const testBtn = el('button', {
                class: 'jz-btn ghost', type: 'button',
                onclick: async () => {
                    testBtn.disabled = true;
                    result.show('busy', isCrm ? 'Checking the CRM agent…' : `Asking ${p.name} to say hello…`);
                    try {
                        const r = await api('/api/llm/test', probeBody());
                        if (r.ok) result.show('ok', isCrm ? r.reply : `“${r.reply}”`, isCrm ? '' : `${p.name} started answering in ${fmtMs(r.first_token_ms)} (${fmtMs(r.total_ms)} total).`);
                        else result.show('err', r.error, r.hint);
                    } catch (e) {
                        result.show('err', e.message);
                    } finally {
                        testBtn.disabled = false;
                    }
                },
            }, icon('play', 'jz-ic xs'), 'Test');

            const saveBtn = el('button', {
                class: 'jz-btn primary', type: 'button',
                onclick: async () => {
                    saveBtn.disabled = true;
                    const brain = { provider: p.id, temperature: draft.temperature };
                    if (isCrm) brain.helper = draft.helper;
                    const slot = { model: d.model, base_url: d.base_url };
                    if (d.api_key) slot.api_key = d.api_key;
                    try {
                        const res = await saveSettings({ brain, providers: { [p.id]: slot } });
                        d.api_key = null;
                        Object.assign(saved, S.settings);
                        const b = res.status.brain;
                        if (b.state === 'error') result.show('err', b.detail, b.hint);
                        else toast(`Saved. Kaki now thinks with ${p.name}.`);
                        renderGrid();
                        renderDetail();
                        if (b.state !== 'error' && onSaved) onSaved(res);
                    } catch (e) {
                        result.show('err', e.message);
                    } finally {
                        saveBtn.disabled = false;
                    }
                },
            }, compact ? 'Save & continue' : 'Save & use');

            detail.replaceChildren(
                el('div', { class: 'jz-detail-head' },
                    el('span', { class: 'jz-detail-emoji', text: EMOJI[p.id] || '🤖' }),
                    el('div', null, el('div', { class: 'jz-detail-name', text: p.name }), el('div', { class: 'jz-sub', text: p.blurb }))),
                p.local && callout('info', `${p.name} needs to be running on this computer.`,
                    el('div', { class: 'jz-links' }, extLink(p.key_url, `Download ${p.name}`), p.id === 'ollama' && guideLink('ollama'))),
                (p.id === 'custom' || isCrm) && urlField(false),
                keyField,
                !isCrm && modelField(p),
                helperField,
                !compact && !isCrm && el('details', { class: 'jz-details' },
                    el('summary', { text: 'Advanced' }),
                    p.id !== 'custom' && urlField(true),
                    creativity()),
                el('div', { class: 'jz-actions' }, testBtn, saveBtn),
                result);
        }

        renderGrid();
        renderDetail();
        return el('div', { class: 'jz-panel' },
            !compact && el('div', { class: 'jz-panel-head' },
                el('h3', { class: 'jz-h3', text: 'Who does Kaki think with?' }),
                el('p', { class: 'jz-sub', text: 'Pick the AI model that writes her words. Switch any time; her voice stays the same.' })),
            filters, grid, detail);
    }

    // ------------------------------------------------------------------ voice panel
    const MODES = [
        { id: 'google', emoji: '🗣️', name: 'Google TTS', blurb: 'Natural speech with no GPU. Free with gTTS, or upgrade to Google Cloud / Gemini TTS.', tags: ['No GPU', 'Free option'] },
        { id: 'local', emoji: '💻', name: 'This computer', blurb: 'Best quality and lowest delay. Needs an NVIDIA or Apple Silicon GPU.', tags: ['Best quality', 'GPU'] },
        { id: 'remote', emoji: '☁️', name: 'Cloud GPU', blurb: 'Rent a GPU by the hour, or use a gaming PC. Works from any laptop.', tags: ['Any laptop', 'Pay per hour'] },
        { id: 'browser', emoji: '🌐', name: 'Browser voice', blurb: 'Your browser’s built-in voice. Robotic, but instant and free.', tags: ['No GPU', 'Instant'] },
    ];

    function voicePanel({ compact = false, preselect, onSaved } = {}) {
        const saved = S.settings.voice;
        const draft = {
            mode: preselect || saved.mode, device: saved.device || 'cuda', worker_url: saved.worker_url || '',
            worker_token: null, hf_token: null,
            google_engine: saved.google_engine || 'auto',
            google_voice: saved.google_voice || '',
            google_lang: saved.google_lang || 'en',
            google_model: saved.google_model || 'gemini-3.8-flash-lite-tts',
            google_api_key: null,
        };
        const gpu = S.gpus[0];
        const recommended = gpu && gpu.vram_gb >= 6 ? 'local' : 'google';
        const cards = el('div', { class: 'jz-modes' });
        const detail = el('div', { class: 'jz-card jz-detail' });
        const result = resultBox();
        const live = el('div', { class: 'jz-live' });

        function renderCards() {
            cards.replaceChildren(...MODES.map((m) => {
                const sel = m.id === draft.mode;
                return el('button', {
                    class: 'jz-mode' + (sel ? ' is-selected' : ''), type: 'button', 'aria-pressed': String(sel),
                    onclick: () => { draft.mode = m.id; result.clear(); renderCards(); renderDetail(); },
                },
                m.id === recommended && el('span', { class: 'jz-ribbon', text: gpu ? 'Recommended' : 'Start here' }),
                el('span', { class: 'jz-mode-emoji', text: m.emoji }),
                el('span', { class: 'jz-pcard-name', text: m.name }),
                el('span', { class: 'jz-mode-blurb', text: m.blurb }),
                el('span', { class: 'jz-tags' }, m.tags.map((t) => el('span', { class: 'jz-tag', dataset: { tone: tagTone(t) }, text: t }))));
            }));
        }

        function gpuBanner() {
            if (!gpu) {
                return callout('info', 'No supported GPU found on this computer.',
                    el('p', { text: 'Use Google TTS (no GPU needed) or the browser voice to start talking right now, or connect a Cloud GPU.' }));
            }
            const mem = typeof gpu.vram_gb === 'number' ? ` (${gpu.vram_gb} GB${gpu.unified_memory ? ' unified memory' : ''})` : '';
            const small = typeof gpu.vram_gb === 'number' && gpu.vram_gb < 6;
            return callout(small ? 'warn' : 'ok', `Found ${gpu.name}${mem} on this computer.`,
                small && el('p', { text: 'That may be too little memory for the voice model. Google TTS or a Cloud GPU is the safe choice.' }));
        }

        function renderDetail() {
            let body;
            if (draft.mode === 'google') {
                const voicePlaceholder = draft.google_engine === 'cloud'
                    ? 'en-US-Neural2-F (default)'
                    : draft.google_engine === 'gemini'
                        ? 'Kore (default)'
                        : 'Unused for gTTS';
                const engineSelect = el('label', { class: 'jz-field' },
                    el('span', { class: 'jz-label', text: 'Engine' }),
                    el('select', {
                        class: 'jz-input',
                        onchange: (e) => { draft.google_engine = e.target.value; renderDetail(); },
                    }, [
                        ['auto', 'Auto (Cloud TTS if key set, else free gTTS)'],
                        ['gtts', 'gTTS (free, no key, 0 API tokens)'],
                        ['cloud', 'Google Cloud Text-to-Speech (API key)'],
                        ['gemini', 'Gemini streaming TTS (uses Gemini / Google key)'],
                    ].map(([val, label]) => el('option', { value: val, text: label, selected: val === draft.google_engine }))),
                    el('span', { class: 'jz-help', text: 'gTTS runs free with zero API tokens. Cloud TTS and Gemini TTS offer higher quality voices.' }));
                body = [
                    engineSelect,
                    textField({ label: 'Language', value: draft.google_lang, placeholder: 'en', help: 'BCP-47 or short code, e.g. en, hi, te, es, en-US.', onInput: (v) => { draft.google_lang = v || 'en'; } }),
                    textField({ label: 'Voice name', value: draft.google_voice, placeholder: voicePlaceholder, help: draft.google_engine === 'gtts' ? 'Optional (only used by Cloud TTS or Gemini TTS).' : 'Leave blank for the default voice.', onInput: (v) => { draft.google_voice = v; } }),
                    draft.google_engine === 'gemini' && textField({ label: 'Gemini TTS model', value: draft.google_model, placeholder: 'gemini-3.8-flash-lite-tts', onInput: (v) => { draft.google_model = v || 'gemini-3.8-flash-lite-tts'; } }),
                    draft.google_engine !== 'gtts' && secretField({
                        label: draft.google_engine === 'gemini' ? 'Google TTS API key (optional; falls back to Gemini key)' : 'Google Cloud TTS API key',
                        saved: saved.google_api_key,
                        placeholder: 'AIza…',
                        onInput: (v) => { draft.google_api_key = v || null; },
                        onClear: async () => {
                            await saveSettings({ voice: { google_api_key: '' } });
                            Object.assign(saved, S.settings.voice);
                            toast('Removed saved Google TTS API key');
                            renderDetail();
                        },
                    }),
                ];
            } else if (draft.mode === 'local') {
                body = [
                    secretField({
                        label: 'Hugging Face token', saved: saved.hf_token, placeholder: 'hf_… (needed once, to download the voice model)',
                        onInput: (v) => { draft.hf_token = v || null; },
                        links: [extLink('https://huggingface.co/sesame/csm-1b', '1. Accept the model terms'),
                            extLink('https://huggingface.co/settings/tokens', '2. Create a Read token'), guideLink('huggingface')],
                    }),
                    el('p', { class: 'jz-help', text: 'The first start downloads the voice model (a few GB). After that she loads in about a minute, fully offline.' }),
                    !compact && el('details', { class: 'jz-details' }, el('summary', { text: 'Advanced' }),
                        textField({ label: 'GPU device', value: draft.device, placeholder: 'cuda', help: 'cuda, cuda:1 for a second GPU, mps for Apple Silicon, or cpu (very slow).', onInput: (v) => { draft.device = v || draft.device; } })),
                ];
            } else if (draft.mode === 'remote') {
                const testBtn = el('button', {
                    class: 'jz-btn ghost', type: 'button',
                    onclick: async () => {
                        testBtn.disabled = true;
                        result.show('busy', 'Knocking on your GPU worker…');
                        try {
                            const r = await api('/api/worker/test', { url: draft.worker_url, token: draft.worker_token });
                            if (r.ok) {
                                const bits = [r.gpu, r.vram_gb && `${r.vram_gb} GB`, `${r.latency_ms} ms away`].filter(Boolean).join(' · ');
                                result.show('ok', r.ready ? `Connected. ${bits}` : `Connected, and it’s still loading the voice model. ${bits}`, r.ready ? 'Voice model ready. Press Save & use.' : r.detail);
                            } else result.show('err', r.error, r.hint);
                        } catch (e) {
                            result.show('err', e.message);
                        } finally {
                            testBtn.disabled = false;
                        }
                    },
                }, icon('play', 'jz-ic xs'), 'Test connection');
                body = [
                    textField({ label: 'Worker address', value: draft.worker_url, placeholder: 'https://abc123-8001.proxy.runpod.net', onInput: (v) => { draft.worker_url = v; } }),
                    secretField({ label: 'Worker token', saved: saved.worker_token, placeholder: 'jw_… (printed by the worker)', onInput: (v) => { draft.worker_token = v || null; } }),
                    el('div', { class: 'jz-actions start' }, testBtn),
                    cmdBox(WORKER_CMD, 'No worker yet? Run this one command on the GPU machine (Linux / cloud):'),
                    !compact && cmdBox(WORKER_CMD_WIN, 'On a Windows gaming PC:'),
                    el('div', { class: 'jz-links' }, guideLink('runpod', 'Rent a cloud GPU (5 min)'), guideLink('gamingpc', 'Use my gaming PC')),
                ];
            } else {
                body = [
                    el('p', { class: 'jz-help', text: 'Great for trying Kaki right now on any computer. Switch to a GPU voice later for her real, expressive voice.' }),
                    el('div', { class: 'jz-actions start' }, el('button', {
                        class: 'jz-btn ghost', type: 'button',
                        onclick: () => KakiVoice.speak('Hi! I’m Kaki. This is my basic browser voice. Give me a GPU and I sound a lot more like myself.'),
                        disabled: !KakiVoice.supported,
                    }, icon('play', 'jz-ic xs'), KakiVoice.supported ? 'Preview voice' : 'Not supported in this browser')),
                ];
            }
            const saveBtn = el('button', {
                class: 'jz-btn primary', type: 'button',
                onclick: async () => {
                    saveBtn.disabled = true;
                    const voice = { mode: draft.mode };
                    if (draft.mode === 'google') {
                        voice.google_engine = draft.google_engine;
                        voice.google_voice = draft.google_voice;
                        voice.google_lang = draft.google_lang;
                        voice.google_model = draft.google_model;
                        if (draft.google_api_key) voice.google_api_key = draft.google_api_key;
                    }
                    if (draft.mode === 'local') {
                        voice.device = draft.device;
                        if (draft.hf_token) voice.hf_token = draft.hf_token;
                    }
                    if (draft.mode === 'remote') {
                        voice.worker_url = draft.worker_url;
                        if (draft.worker_token) voice.worker_token = draft.worker_token;
                    }
                    try {
                        await saveSettings({ voice });
                        Object.assign(saved, S.settings.voice);
                        draft.worker_token = draft.hf_token = draft.google_api_key = null;
                        toast(draft.mode === 'browser' ? 'Using the browser voice.' : 'Saved. Starting her voice…');
                        renderDetail();
                        if (onSaved) onSaved();
                    } catch (e) {
                        result.show('err', e.message);
                    } finally {
                        saveBtn.disabled = false;
                    }
                },
            }, compact ? 'Save & continue' : 'Save & use');
            detail.replaceChildren(...body.filter(Boolean), el('div', { class: 'jz-actions' }, saveBtn), result);
        }

        function renderLive(st) {
            if (!st || !live.isConnected && live.dataset.mounted) return;
            const v = st.voice;
            live.dataset.mounted = '1';
            if (v.state === 'loading') {
                live.replaceChildren(el('div', { class: 'jz-live-row loading' }, el('span', { class: 'jz-spinner' }),
                    el('div', null, el('strong', { text: 'Starting her voice' }), el('div', { class: 'jz-help', text: v.detail })),
                    el('div', { class: 'jz-bar' }, el('span'))));
            } else if (v.state === 'error') {
                live.replaceChildren(callout('err', v.detail, v.hint && el('p', { text: v.hint }),
                    el('button', { class: 'jz-btn small ghost', type: 'button', onclick: async () => setStatus(await api('/api/voice/retry', {})) }, icon('refresh', 'jz-ic xs'), 'Try again')));
            } else if (v.state === 'ready') {
                if (v.mode === 'google') {
                    live.replaceChildren(callout('ok', `Using Google TTS (${v.engine || 'gtts'}${v.voice ? ` · ${v.voice}` : ''}).`));
                } else {
                    const where = v.mode === 'remote' ? 'Cloud GPU' : 'this computer';
                    live.replaceChildren(callout('ok', `Her voice is running on ${where}${v.gpu ? ` (${v.gpu})` : ''}.`));
                }
            } else if (v.state === 'browser') {
                live.replaceChildren(callout('ok', 'Using the browser voice.'));
            } else {
                live.replaceChildren();
            }
        }

        renderCards();
        renderDetail();
        renderLive(S.status);
        const off = onStatus((st) => { if (!live.isConnected) off(); else renderLive(st); });
        return el('div', { class: 'jz-panel' },
            !compact && el('div', { class: 'jz-panel-head' },
                el('h3', { class: 'jz-h3', text: 'Where does her voice run?' }),
                el('p', { class: 'jz-sub', text: 'Use Google TTS with no GPU, run CSM-1B on an NVIDIA GPU (yours or rented), or use your browser’s voice.' })),
            gpuBanner(), live, cards, detail);
    }

    // ------------------------------------------------------------------ drawer
    let drawer = null;
    let drawerBody = null;
    let lastFocus = null;

    function buildDrawer() {
        const tabs = el('div', { class: 'jz-tabs', role: 'tablist' },
            [['brain', '🧠', 'Brain'], ['voice', '🔊', 'Voice'], ['guides', '🎓', 'Guides']].map(([id, emoji, label]) =>
                el('button', { class: 'jz-tab', type: 'button', role: 'tab', dataset: { tab: id }, onclick: () => showTab(id) },
                    el('span', { text: emoji }), label)),
            el('span', { class: 'jz-tab-ink' }));
        drawerBody = el('div', { class: 'jz-drawer-body' });
        drawer = el('aside', { class: 'jz-drawer', role: 'dialog', 'aria-modal': 'true', 'aria-label': 'Kaki settings', tabindex: '-1' },
            el('div', { class: 'jz-drawer-head' },
                el('div', { class: 'jz-brand' }, el('span', { class: 'jz-brand-orb' }), 'Settings'),
                el('button', { class: 'jz-iconbtn', type: 'button', 'aria-label': 'Close settings', onclick: closeDrawer }, icon('close'))),
            tabs, drawerBody);
        const overlay = el('div', { class: 'jz-overlay', onclick: closeDrawer });
        document.body.append(overlay, drawer);
        drawer._overlay = overlay;
        drawer._tabs = tabs;
    }

    function showTab(id, opts = {}) {
        if (!S.settings) {
            drawerBody.replaceChildren(callout('err', 'Can’t reach the Kaki server.', el('p', { text: 'Is server.py still running? This page reconnects on its own.' })));
            return;
        }
        drawer.dataset.tab = id;
        [...drawer._tabs.querySelectorAll('.jz-tab')].forEach((b, k) => {
            const on = b.dataset.tab === id;
            b.classList.toggle('is-on', on);
            b.setAttribute('aria-selected', String(on));
            if (on) drawer._tabs.style.setProperty('--jz-ink-x', `${k * 100}%`);
        });
        const pane = id === 'brain' ? brainPanel({ preselect: opts.provider })
            : id === 'voice' ? voicePanel({ preselect: opts.mode }) : guidesPanel();
        pane.classList.add('jz-pane-in');
        drawerBody.replaceChildren(pane);
        drawerBody.scrollTop = 0;
    }

    async function openDrawer(tab = 'brain', opts = {}) {
        if (!drawer) buildDrawer();
        lastFocus = document.activeElement;
        if (!S.settings) {
            try { await loadAll(); } catch (e) { /* shown by showTab */ }
        }
        showTab(tab, opts);
        drawer._overlay.classList.add('is-open');
        drawer.classList.add('is-open');
        drawer.focus();
        schedulePoll();
    }

    function closeDrawer() {
        if (!drawer || !drawer.classList.contains('is-open')) return;
        drawer.classList.remove('is-open');
        drawer._overlay.classList.remove('is-open');
        if (lastFocus && lastFocus.focus) lastFocus.focus();
    }

    // ------------------------------------------------------------------ guides
    const TUTORIALS = [
        {
            id: 'talk', icon: '🎙️', title: 'Talk to Kaki', mins: 1,
            blurb: 'Tap, talk, interrupt. The basics in one minute.',
            steps: [
                { title: 'Tap the mic', text: 'Press the microphone button once. Your browser asks for microphone access: click Allow.', visual: { type: 'orb', mic: true, states: [['idle', 'Tap to start'], ['listening', 'Listening…']] } },
                { title: 'Just talk', text: 'Speak naturally. When you pause for about a second and a half, Kaki starts to answer.', visual: { type: 'orb', caption: 'Hey Kaki, guess what happened today!', states: [['listening', 'Listening…']] } },
                { title: 'She thinks, then speaks', text: 'Her voice starts as soon as her first sentence exists, not after the whole reply, so it feels like a real conversation.', visual: { type: 'orb', states: [['thinking', 'Thinking…'], ['speaking', 'Speaking…']], caption: 'Oh? [laugh] Tell me everything!' } },
                { title: 'Interrupt her any time', text: 'Just start talking while she speaks. She stops mid-sentence and listens, like a person would.', visual: { type: 'orb', states: [['speaking', 'Speaking…'], ['listening', 'Listening…']], caption: 'Wait, actually…' } },
                { title: 'Rather type?', text: 'Use the message box instead. It works in every browser, even ones that can’t transcribe speech.', visual: { type: 'celebrate', emoji: '⌨️' } },
            ],
        },
        {
            id: 'ollama', icon: '🦙', title: 'A free, private brain with Ollama', mins: 3,
            blurb: 'Run the AI on your own computer. No account, no key, works offline.',
            cta: { label: 'Choose Ollama', tab: 'brain', provider: 'ollama' },
            steps: [
                { title: 'Install Ollama', text: 'Go to ollama.com/download and install it like any other app. It runs quietly in the background.', visual: { type: 'browser', url: 'ollama.com/download', heading: 'Download Ollama', button: 'Download' } },
                { title: 'Download a model', text: 'Open a terminal (on Windows: press Start, type “cmd”, press Enter), paste this and press Enter. It fetches a small, fast model (about 2 GB).', visual: { type: 'terminal', lines: [['$', 'ollama pull llama3.2'], ['>', 'pulling manifest'], ['>', 'pulling dde5aa3fc5ff… 100% ▕██████████████▏ 2.0 GB'], ['!', 'success']] } },
                { title: 'Pick Ollama in Kaki', text: 'Open Settings, then Brain. Choose Ollama and press Test. No key needed.', visual: { type: 'app', tab: 'Brain', cards: ['Gemini', 'Ollama', 'Groq'], pick: 'Ollama', fields: [['Model', 'llama3.2']], button: 'Test', result: '✓ “Hi there! Lovely to meet you.”' } },
                { title: 'Everything stays on your computer', text: 'Nothing you say leaves your machine. Bigger models (like llama3.1:8b) are smarter but need more memory.', visual: { type: 'celebrate', emoji: '🦙' } },
            ],
        },
        {
            id: 'gemini', icon: '✨', title: 'Get a free Gemini key', mins: 2,
            blurb: 'Google’s fast models, with a generous free tier.',
            cta: { label: 'Choose Gemini', tab: 'brain', provider: 'gemini' },
            steps: [
                { title: 'Open Google AI Studio', text: 'Go to aistudio.google.com/apikey and sign in with any Google account.', visual: { type: 'browser', url: 'aistudio.google.com/apikey', heading: 'API keys', button: 'Create API key' } },
                { title: 'Create and copy a key', text: 'Click “Create API key”, then copy the key it shows you. It starts with AIza.', visual: { type: 'browser', url: 'aistudio.google.com/apikey', heading: 'Your new API key', button: 'Copy', reveal: 'AIzaSy••••••••••••••••••••••••', revealNote: 'Copied!' } },
                { title: 'Paste it into Kaki', text: 'Open Settings, then Brain. Choose Google Gemini, paste the key and press Test.', visual: { type: 'app', tab: 'Brain', cards: ['Gemini', 'Ollama', 'Groq'], pick: 'Gemini', fields: [['API key', 'AIzaSy••••••••••••']], button: 'Test', result: '✓ “Hello! So happy to meet you.”' } },
                { title: 'Keep it secret', text: 'Your key is saved only on this computer, in kaki_settings.json. Never share it or commit it to GitHub.', visual: { type: 'celebrate', emoji: '🔐' } },
            ],
        },
        {
            id: 'apikeys', icon: '🔑', title: 'OpenAI, Claude, Groq or OpenRouter', mins: 2,
            blurb: 'Any big-name model, in three clicks.',
            cta: { label: 'Open Brain settings', tab: 'brain' },
            steps: [
                { title: 'Get a key from the provider', text: 'Each provider has a keys page. Create a key there and copy it. Paid providers need a little credit first.', visual: { type: 'keys', rows: [['🌀', 'OpenAI', 'platform.openai.com/api-keys'], ['✳️', 'Anthropic Claude', 'console.anthropic.com'], ['⚡', 'Groq (free tier)', 'console.groq.com/keys'], ['🔀', 'OpenRouter', 'openrouter.ai/keys']] } },
                { title: 'Paste it and load the models', text: 'In Settings > Brain, pick the provider, paste the key and press “Load models” to see everything your key can use.', visual: { type: 'app', tab: 'Brain', cards: ['OpenAI', 'Claude', 'Groq'], pick: 'Groq', fields: [['API key', 'gsk_••••••••••••'], ['Model', 'llama-3.3-70b-versatile']], button: 'Test', result: '✓ Answered in 180 ms' } },
                { title: 'Fast beats huge', text: 'For conversation, a quick model feels better than a giant slow one: she can only start talking once the first sentence arrives.', visual: { type: 'celebrate', emoji: '⚡' } },
            ],
        },
        {
            id: 'runpod', icon: '☁️', title: 'Run her voice on a cloud GPU', mins: 5,
            blurb: 'No GPU? Rent one by the hour and keep the app on your laptop.',
            cta: { label: 'Set up Cloud GPU', tab: 'voice', mode: 'remote' },
            steps: [
                { title: 'How the split works', text: 'Your computer runs the app and the brain. A rented GPU runs only her voice and streams the audio back. You pay only while it’s switched on.', visual: { type: 'flow', nodes: [['💻', 'Your laptop', 'app + brain'], ['☁️', 'Cloud GPU', 'voice model']], links: ['sentences →'], back: true, note: 'Audio streams back in 0.3-second pieces, so she starts talking right away.' } },
                { title: 'Rent a GPU', text: 'Create a RunPod account and add a few dollars of credit. Go to Pods > Deploy and pick any NVIDIA GPU with 8 GB or more.', visual: { type: 'browser', url: 'runpod.io/console/pods', heading: 'Deploy a Pod', fields: ['GPU: RTX A4000 · 16 GB', 'Template: RunPod PyTorch'], button: 'Deploy' } },
                { title: 'Open port 8001', text: 'Before deploying, click “Edit Template” and add 8001 to “Expose HTTP Ports”. That’s the door Kaki knocks on.', visual: { type: 'browser', url: 'runpod.io/console/pods', heading: 'Edit Template', fields: ['Expose HTTP Ports: 8888, 8001'], button: 'Set Overrides' } },
                { title: 'Paste one command', text: 'Open the pod’s web terminal (Connect > Start Web Terminal), paste this command, and paste your Hugging Face token when it asks.', visual: { type: 'terminal', title: 'root@runpod', lines: [['$', WORKER_CMD], ['>', 'Installing the voice engine…'], ['>', 'Paste your Hugging Face token (hf_…): ••••••••'], ['!', 'RunPod   https://abc123-8001.proxy.runpod.net'], ['!', 'Worker token:  jw_Xk29…']] } },
                { title: 'Connect Kaki', text: 'Copy the RunPod address and the worker token into Settings > Voice > Cloud GPU, then press Test connection.', visual: { type: 'app', tab: 'Voice', cards: ['This PC', 'Cloud GPU', 'Browser'], pick: 'Cloud GPU', fields: [['Worker address', 'https://abc123-8001.proxy.runpod.net'], ['Worker token', 'jw_Xk29••••••']], button: 'Test connection', result: '✓ Connected · RTX A4000 · 16 GB · 84 ms away' } },
                { title: 'Remember to stop the pod', text: 'When you’re done, stop the pod in RunPod so it stops billing. Next time: start it, run the same command, done.', visual: { type: 'celebrate', emoji: '☁️' } },
            ],
        },
        {
            id: 'gamingpc', icon: '🖥️', title: 'Use your gaming PC as the voice server', mins: 3,
            blurb: 'Talk from your laptop or phone while the voice runs on your desktop.',
            cta: { label: 'Set up Cloud GPU', tab: 'voice', mode: 'remote' },
            steps: [
                { title: 'Two computers, one Kaki', text: 'Your gaming PC’s graphics card runs her voice. Any other device on the same Wi-Fi can run the app.', visual: { type: 'flow', nodes: [['💻', 'Laptop', 'app + brain'], ['🖥️', 'Gaming PC', 'voice model']], links: ['same Wi-Fi'], back: true } },
                { title: 'Start the worker on the PC', text: 'On the gaming PC, download Kaki and double-click start_worker.bat. It installs everything and prints an address and a token.', visual: { type: 'terminal', title: 'start_worker.bat', lines: [['>', 'Installing the voice engine (first run only)…'], ['>', 'Voice model ready.'], ['!', 'Same Wi-Fi / LAN   http://192.168.1.42:8001'], ['!', 'Worker token:  jw_Pq71…']] } },
                { title: 'Connect from the laptop', text: 'In Settings > Voice > Cloud GPU, paste the LAN address and token, then press Test connection.', visual: { type: 'app', tab: 'Voice', cards: ['This PC', 'Cloud GPU', 'Browser'], pick: 'Cloud GPU', fields: [['Worker address', 'http://192.168.1.42:8001'], ['Worker token', 'jw_Pq71••••••']], button: 'Test connection', result: '✓ Connected · RTX 3080 · 10 GB · 3 ms away' } },
                { title: 'Away from home?', text: 'A free Cloudflare tunnel gives the PC a private https address: run this on the PC and paste the address it prints.', visual: { type: 'terminal', lines: [['$', 'cloudflared tunnel --url http://localhost:8001'], ['!', 'https://quiet-river-1234.trycloudflare.com']] } },
            ],
        },
        {
            id: 'huggingface', icon: '🤗', title: 'Unlock the voice model', mins: 2,
            blurb: 'A one-time step so your computer may download CSM-1B.',
            cta: { label: 'Open Voice settings', tab: 'voice', mode: 'local' },
            steps: [
                { title: 'Accept the model’s terms', text: 'Open huggingface.co/sesame/csm-1b, sign in (free), and click the button to agree to the terms.', visual: { type: 'browser', url: 'huggingface.co/sesame/csm-1b', heading: 'sesame/csm-1b', button: 'Agree and access repository' } },
                { title: 'Create a Read token', text: 'Go to huggingface.co/settings/tokens, click “Create new token”, choose “Read”, and copy it. It starts with hf_.', visual: { type: 'browser', url: 'huggingface.co/settings/tokens', heading: 'Access Tokens', fields: ['Token type: Read'], button: 'Create token', reveal: 'hf_••••••••••••••••••••••••', revealNote: 'Copied!' } },
                { title: 'Paste it into Kaki', text: 'Settings > Voice > This computer: paste the token and press Save. The first download takes a few minutes; after that it’s offline.', visual: { type: 'app', tab: 'Voice', cards: ['This PC', 'Cloud GPU', 'Browser'], pick: 'This PC', fields: [['Hugging Face token', 'hf_••••••••••••']], button: 'Save & use', result: '⏳ Loading the voice model onto your GPU…' } },
            ],
        },
        {
            id: 'how', icon: '⚡', title: 'How Kaki works', mins: 1,
            blurb: 'Why she answers so quickly, and how she laughs without changing voice.',
            steps: [
                { title: 'Four stages, all overlapping', text: 'Your browser turns speech into text. The brain writes a reply word by word. Each finished sentence goes straight to the voice model, which streams audio back.', visual: { type: 'flow', nodes: [['🎙️', 'You', 'speech → text'], ['🧠', 'Brain', 'any LLM'], ['🔊', 'Voice', 'CSM-1B on a GPU']], links: ['words →', 'sentences →'], back: true } },
                { title: 'She speaks before she’s done thinking', text: 'The first audio arrives about 0.2 seconds after the brain finishes its first clause, while the rest of the reply is still being written.', visual: { type: 'flow', nodes: [['✍️', 'Sentence 1'], ['🔊', 'Speaking'], ['✍️', 'Sentence 2…']], links: ['0.2 s', 'meanwhile'] } },
                { title: 'Emotion without changing her voice', text: 'The brain drops little tags into its reply. They become pauses, breaths and laughs, while her voice stays the same person.', visual: { type: 'tags', text: 'Oh, [laugh] that’s amazing! I… [pause] honestly didn’t see that coming. [breath] Tell me more!' } },
            ],
        },
    ];

    function guidesPanel() {
        return el('div', { class: 'jz-panel' },
            el('div', { class: 'jz-panel-head' },
                el('h3', { class: 'jz-h3', text: 'Guides' }),
                el('p', { class: 'jz-sub', text: 'Short animated walkthroughs. No technical knowledge needed.' })),
            el('div', { class: 'jz-guides' }, TUTORIALS.map((t, k) => el('button', {
                class: 'jz-gcard', type: 'button', style: { '--i': String(k) }, onclick: () => openGuide(t.id),
            },
            el('span', { class: 'jz-gcard-icon', text: t.icon }),
            el('span', { class: 'jz-gcard-text' },
                el('span', { class: 'jz-gcard-title', text: t.title }),
                el('span', { class: 'jz-gcard-blurb', text: t.blurb })),
            el('span', { class: 'jz-gcard-mins', text: `${t.mins} min` })))),
            el('div', { class: 'jz-links center' },
                el('button', { class: 'jz-linkbtn', type: 'button', onclick: () => { closeDrawer(); openWizard(); }, text: 'Run the setup wizard again' }),
                extLink(REPO + '#readme', 'Read the full guide on GitHub')));
    }

    // ---- scenes: each returns { node, play(), stop() } ----
    function timeline() {
        const ids = new Set();
        return {
            at(ms, fn) {
                const id = setTimeout(() => { ids.delete(id); fn(); }, REDUCE_MOTION ? 0 : ms);
                ids.add(id);
            },
            clear() { ids.forEach(clearTimeout); ids.clear(); },
        };
    }

    function typeText(t, node, text, at, speed = 32) {
        [...text].forEach((ch, k) => t.at(at + k * speed, () => { node.textContent += ch; }));
        return at + text.length * speed;
    }

    function winBar(title, extra) {
        return el('div', { class: 'jz-win-bar' }, el('i'), el('i'), el('i'), title && el('span', { class: 'jz-win-title', text: title }), extra);
    }

    function fakeCursor() {
        return el('div', { class: 'jz-cursor' }, icon('cursor', 'jz-cursor-ic'));
    }

    function moveCursor(cursor, target, frame) {
        const f = frame.getBoundingClientRect();
        const r = target.getBoundingClientRect();
        cursor.style.setProperty('transform', `translate(${Math.round(r.left - f.left + r.width * 0.55)}px, ${Math.round(r.top - f.top + r.height * 0.5)}px)`);
    }

    const SCENES = {
        terminal(v) {
            const body = el('div', { class: 'jz-term-body' });
            const node = el('div', { class: 'jz-term' }, winBar(v.title || 'Terminal'), body);
            const t = timeline();
            return {
                node, stop: t.clear,
                play() {
                    let at = 350;
                    for (const [kind, text] of v.lines) {
                        if (kind === '$') {
                            const txt = el('span', { class: 'jz-term-text' });
                            const caret = el('span', { class: 'jz-caret' });
                            const line = el('div', { class: 'jz-term-line cmd' }, el('span', { class: 'jz-term-prompt', text: '$ ' }), txt, caret);
                            t.at(at, () => { body.append(line); });
                            at = typeText(t, txt, text, at + 120, Math.max(12, Math.min(34, 1800 / text.length)));
                            t.at(at + 250, () => caret.remove());
                            at += 650;
                        } else {
                            const line = el('div', { class: 'jz-term-line out' + (kind === '!' ? ' hl' : ''), text });
                            t.at(at, () => { body.append(line); body.scrollTop = body.scrollHeight; });
                            at += 420;
                        }
                    }
                },
            };
        },

        browser(v) {
            const url = el('span', { class: 'jz-url-text' });
            const btn = el('span', { class: 'jz-fakebtn', text: v.button });
            const reveal = v.reveal && el('div', { class: 'jz-reveal' }, el('code', { text: v.reveal }), v.revealNote && el('span', { class: 'jz-reveal-note', text: v.revealNote }));
            const page = el('div', { class: 'jz-page' },
                el('div', { class: 'jz-page-h', text: v.heading }),
                el('div', { class: 'jz-skel w80' }), el('div', { class: 'jz-skel w55' }),
                (v.fields || []).map((f) => el('div', { class: 'jz-fakefield', text: f })),
                btn, reveal);
            const cursor = fakeCursor();
            const node = el('div', { class: 'jz-browser' }, winBar(null, el('div', { class: 'jz-url' }, icon('lock', 'jz-ic xs'), url)), page, cursor);
            const t = timeline();
            return {
                node, stop: t.clear,
                play() {
                    let at = typeText(t, url, v.url, 250, 34) + 250;
                    t.at(at, () => page.classList.add('is-in'));
                    at += 800;
                    t.at(at, () => moveCursor(cursor, btn, node));
                    at += 1050;
                    t.at(at, () => { btn.classList.add('is-clicked'); cursor.classList.add('is-click'); });
                    at += 450;
                    if (reveal) t.at(at, () => reveal.classList.add('is-in'));
                },
            };
        },

        app(v) {
            const cards = v.cards.map((name) => el('div', { class: 'jz-mock-card', text: name }));
            const target = cards[Math.max(0, v.cards.indexOf(v.pick))];
            const fields = (v.fields || []).map(([label]) => {
                const val = el('span', { class: 'jz-mock-val' });
                return { node: el('div', { class: 'jz-mock-field' }, el('span', { class: 'jz-mock-label', text: label }), el('div', { class: 'jz-mock-input' }, val)), val };
            });
            const btn = el('span', { class: 'jz-fakebtn', text: v.button || 'Test' });
            const result = el('div', { class: 'jz-mock-result', text: v.result || '' });
            const cursor = fakeCursor();
            const node = el('div', { class: 'jz-app' },
                el('div', { class: 'jz-mock-head' }, el('span', { class: 'jz-mock-logo' }, el('span', { class: 'jz-brand-orb sm' }), 'Kaki'), el('span', { class: 'jz-mock-tab', text: v.tab || 'Brain' })),
                el('div', { class: 'jz-mock-cards' }, cards),
                el('div', { class: 'jz-mock-form' }, fields.map((f) => f.node), btn, result),
                cursor);
            const t = timeline();
            return {
                node, stop: t.clear,
                play() {
                    let at = 400;
                    t.at(at, () => moveCursor(cursor, target, node));
                    at += 950;
                    t.at(at, () => { target.classList.add('is-on'); cursor.classList.add('is-click'); });
                    at += 400;
                    v.fields && v.fields.forEach(([, value], k) => {
                        t.at(at, () => { cursor.classList.remove('is-click'); moveCursor(cursor, fields[k].node, node); });
                        at += 800;
                        at = typeText(t, fields[k].val, value, at, Math.max(14, Math.min(40, 900 / value.length))) + 250;
                    });
                    t.at(at, () => moveCursor(cursor, btn, node));
                    at += 900;
                    t.at(at, () => { btn.classList.add('is-clicked'); cursor.classList.add('is-click'); });
                    at += 600;
                    t.at(at, () => result.classList.add('is-in'));
                },
            };
        },

        flow(v) {
            const parts = [];
            v.nodes.forEach((n, k) => {
                parts.push(el('div', { class: 'jz-node', style: { '--d': `${k * 0.25}s` } },
                    el('span', { class: 'jz-node-emoji', text: n[0] }),
                    el('span', { class: 'jz-node-label', text: n[1] }),
                    n[2] && el('span', { class: 'jz-node-sub', text: n[2] })));
                if (k < v.nodes.length - 1) {
                    parts.push(el('div', { class: 'jz-conn' },
                        el('span', { class: 'jz-conn-label', text: (v.links || [])[k] || '' }),
                        el('span', { class: 'jz-packet' }), el('span', { class: 'jz-packet p2' }),
                        v.back && k === v.nodes.length - 2 && el('span', { class: 'jz-packet back' }),
                        v.back && k === v.nodes.length - 2 && el('span', { class: 'jz-conn-label back', text: '← audio' })));
                }
            });
            const node = el('div', { class: 'jz-flow' }, el('div', { class: 'jz-flow-row' }, parts), v.note && el('div', { class: 'jz-flow-note', text: v.note }));
            const t = timeline();
            return { node, stop: t.clear, play() { t.at(80, () => node.classList.add('is-on')); } };
        },

        orb(v) {
            const orb = el('div', { class: 'jz-orb', dataset: { state: v.states[0][0] } });
            const label = el('div', { class: 'jz-orb-label', text: v.states[0][1] });
            const bubble = v.caption && el('div', { class: 'jz-bubble' });
            const mic = v.mic && el('div', { class: 'jz-mock-mic' }, icon('mic'));
            const cursor = v.mic && fakeCursor();
            const node = el('div', { class: 'jz-orbscene' }, orb, label, bubble, mic, cursor);
            const t = timeline();
            return {
                node, stop: t.clear,
                play() {
                    let at = 500;
                    if (mic) {
                        t.at(at, () => moveCursor(cursor, mic, node));
                        at += 1000;
                        t.at(at, () => { mic.classList.add('is-on'); cursor.classList.add('is-click'); });
                        at += 300;
                    }
                    v.states.slice(1).forEach(([state, text]) => {
                        t.at(at, () => { orb.dataset.state = state; label.textContent = text; });
                        at += 1500;
                    });
                    if (bubble) typeText(t, bubble, v.caption, mic ? at : 600, 38);
                },
            };
        },

        celebrate(v) {
            const bits = Array.from({ length: 18 }, (_, k) => el('span', {
                class: 'jz-confetti', style: { '--a': `${k * 20}deg`, '--d': `${(k % 5) * 0.06}s`, '--h': `${(k * 47) % 360}` },
            }));
            const node = el('div', { class: 'jz-celebrate' }, el('div', { class: 'jz-cele-emoji', text: v.emoji }), bits);
            const t = timeline();
            return { node, stop: t.clear, play() { t.at(60, () => node.classList.add('is-on')); } };
        },

        tags(v) {
            const MEANING = { pause: '⏸ a beat of silence', laugh: '😄 a laugh, in her voice', breath: '💨 a breath', sigh: '😮‍💨 a sigh', stutter: '〰 a stutter' };
            const tokens = [];
            const line = el('div', { class: 'jz-tagline' });
            for (const part of v.text.split(/(\[[a-z]+\])/)) {
                const m = /^\[([a-z]+)\]$/.exec(part);
                if (m) {
                    const tok = el('span', { class: 'jz-tagtok', dataset: { tag: m[1] }, text: part });
                    tokens.push([tok, m[1]]);
                    line.append(tok);
                } else if (part) line.append(part);
            }
            const legend = el('div', { class: 'jz-taglegend' });
            const node = el('div', { class: 'jz-tagscene' }, line, legend);
            const t = timeline();
            return {
                node, stop: t.clear,
                play() {
                    tokens.forEach(([tok, name], k) => t.at(700 + k * 1100, () => {
                        tok.classList.add('is-on');
                        legend.append(el('div', { class: 'jz-taglegend-row' }, el('code', { text: `[${name}]` }), ' → ', MEANING[name] || name));
                    }));
                },
            };
        },

        keys(v) {
            const rows = v.rows.map(([emoji, name, site], k) => el('div', { class: 'jz-keyrow', style: { '--i': String(k) } },
                el('span', { class: 'jz-keyrow-emoji', text: emoji }), el('span', { class: 'jz-keyrow-name', text: name }), el('code', { text: site })));
            const node = el('div', { class: 'jz-keys' }, rows);
            const t = timeline();
            return { node, stop: t.clear, play() { t.at(60, () => node.classList.add('is-on')); } };
        },
    };

    let guide = null;

    function closeGuide() {
        if (!guide) return;
        guide.stop();
        guide.root.classList.remove('is-open');
        const root = guide.root;
        setTimeout(() => root.remove(), 260);
        guide = null;
    }

    function openGuide(id, startAt = 0) {
        const tut = TUTORIALS.find((t) => t.id === id);
        if (!tut) return;
        closeGuide();
        let i = startAt;
        let playing = !REDUCE_MOTION;
        let scene = null;
        let timer = null;
        const last = tut.steps.length - 1;

        const stage = el('div', { class: 'jz-stage' });
        const capTitle = el('h4', { class: 'jz-cap-title' });
        const capText = el('p', { class: 'jz-cap-text' });
        const counter = el('span', { class: 'jz-tut-count' });
        const prog = el('div', { class: 'jz-prog' }, tut.steps.map((_, k) =>
            el('button', { type: 'button', class: 'jz-prog-seg', 'aria-label': `Go to step ${k + 1}`, onclick: () => go(k) }, el('span'))));
        const prevBtn = el('button', { class: 'jz-iconbtn', type: 'button', 'aria-label': 'Previous step', onclick: () => go(i - 1) }, icon('prev'));
        const playBtn = el('button', { class: 'jz-iconbtn', type: 'button', 'aria-label': 'Pause', onclick: () => { playing = !playing; go(i); } }, icon('pause'));
        const nextBtn = el('button', { class: 'jz-btn primary small', type: 'button', onclick: () => (i < last ? go(i + 1) : closeGuide()) });
        const cta = el('div', { class: 'jz-cta' });

        const root = el('div', { class: 'jz-tut', role: 'dialog', 'aria-modal': 'true', 'aria-label': tut.title, onclick: (e) => { if (e.target === root) closeGuide(); } },
            el('div', { class: 'jz-tut-card' },
                el('div', { class: 'jz-tut-head' },
                    el('span', { class: 'jz-tut-icon', text: tut.icon }),
                    el('div', { class: 'jz-tut-titles' }, el('div', { class: 'jz-tut-title', text: tut.title }), counter),
                    el('button', { class: 'jz-iconbtn', type: 'button', 'aria-label': 'Close guide', onclick: closeGuide }, icon('close'))),
                prog, stage,
                el('div', { class: 'jz-cap' }, capTitle, capText),
                el('div', { class: 'jz-ctrl' }, prevBtn, playBtn, el('span', { class: 'jz-grow' }), cta, nextBtn)));

        function duration(step) {
            return (step.visual.type === 'terminal' ? 5200 : step.visual.type === 'app' ? 6200 : 4200) + Math.min(6000, step.text.length * 40);
        }

        function go(k) {
            clearTimeout(timer);
            if (scene) scene.stop();
            i = Math.max(0, Math.min(last, k));
            const step = tut.steps[i];
            counter.textContent = `Step ${i + 1} of ${tut.steps.length} · ${tut.mins} min`;
            capTitle.textContent = step.title;
            capText.textContent = step.text;
            capTitle.parentNode.classList.remove('is-in');
            void capTitle.offsetWidth;          // restart the caption fade
            capTitle.parentNode.classList.add('is-in');
            const ms = duration(step);
            prog.style.setProperty('--jz-step-ms', `${ms}ms`);
            prog.classList.toggle('is-paused', !playing);
            [...prog.children].forEach((seg, n) => {
                seg.classList.toggle('done', n < i);
                seg.classList.remove('active');
                if (n === i) { void seg.offsetWidth; seg.classList.add('active'); }
            });
            scene = SCENES[step.visual.type](step.visual);
            stage.replaceChildren(scene.node);
            requestAnimationFrame(() => requestAnimationFrame(() => scene && scene.play()));
            prevBtn.disabled = i === 0;
            playBtn.replaceChildren(icon(playing ? 'pause' : 'play'));
            playBtn.setAttribute('aria-label', playing ? 'Pause' : 'Play');
            nextBtn.replaceChildren(i < last ? 'Next' : 'Done', icon(i < last ? 'next' : 'check', 'jz-ic xs'));
            cta.replaceChildren();
            if (i === last && tut.cta) {
                cta.append(el('button', {
                    class: 'jz-btn ghost small', type: 'button', text: tut.cta.label,
                    onclick: () => { closeGuide(); openDrawer(tut.cta.tab, tut.cta); },
                }));
            }
            if (playing && i < last) timer = setTimeout(() => go(i + 1), ms);
        }

        document.body.append(root);
        guide = { root, stop: () => { clearTimeout(timer); if (scene) scene.stop(); } };
        requestAnimationFrame(() => root.classList.add('is-open'));
        go(i);
        nextBtn.focus();
    }

    // ------------------------------------------------------------------ setup wizard
    let wiz = null;

    function openWizard() {
        if (wiz || !S.settings) return;
        const names = ['welcome', 'brain', 'voice', 'mic', 'done'];
        let i = 0;
        let cleanup = null;
        const dots = el('div', { class: 'jz-wiz-dots' }, names.map(() => el('span')));
        const body = el('div', { class: 'jz-wiz-body' });
        const root = el('div', { class: 'jz-wiz', role: 'dialog', 'aria-modal': 'true', 'aria-label': 'Set up Kaki' },
            el('div', { class: 'jz-wiz-card' },
                el('div', { class: 'jz-wiz-top' }, dots,
                    el('button', { class: 'jz-iconbtn', type: 'button', 'aria-label': 'Close setup', onclick: later }, icon('close'))),
                body));

        function later() {
            store('jz-wizard-later', '1');
            close();
        }

        function close() {
            if (cleanup) cleanup();
            root.classList.remove('is-open');
            setTimeout(() => root.remove(), 300);
            wiz = null;
        }

        function back() {
            return el('button', { class: 'jz-linkbtn', type: 'button', onclick: () => show(i - 1, -1), text: '← Back' });
        }

        const VIEWS = {
            welcome: () => el('div', { class: 'jz-wiz-step center' },
                el('div', { class: 'jz-hero-orb' }, el('div', { class: 'jz-orb', dataset: { state: 'speaking' } }),
                    el('div', { class: 'jz-wave' }, Array.from({ length: 24 }, (_, k) => el('span', { style: { '--i': String(k) } })))),
                el('h2', { class: 'jz-wiz-title', text: 'Hi, I’m Kaki.' }),
                el('p', { class: 'jz-wiz-lead', text: 'A voice AI that talks like a person: I laugh, I pause, and you can interrupt me. Let’s get me set up. It takes about two minutes.' }),
                el('div', { class: 'jz-wiz-actions center' },
                    el('button', { class: 'jz-btn primary big', type: 'button', onclick: () => show(1) }, 'Let’s go', icon('next', 'jz-ic xs'))),
                el('button', { class: 'jz-linkbtn', type: 'button', onclick: later, text: 'I’ll set up later' })),

            brain: () => el('div', { class: 'jz-wiz-step' },
                el('h2', { class: 'jz-wiz-title', text: 'First, choose my brain' }),
                el('p', { class: 'jz-wiz-lead', text: 'This is the AI that writes what I say. Not sure? Gemini is free and quick; Ollama keeps everything on your computer.' }),
                brainPanel({ compact: true, onSaved: () => show(2) }),
                el('div', { class: 'jz-wiz-actions' }, back())),

            voice: () => el('div', { class: 'jz-wiz-step' },
                el('h2', { class: 'jz-wiz-title', text: 'Now, where should my voice come from?' }),
                el('p', { class: 'jz-wiz-lead', text: 'My real voice needs an NVIDIA graphics card: yours or a rented one. The browser voice works anywhere, right now.' }),
                voicePanel({ compact: true, onSaved: () => show(3) }),
                el('div', { class: 'jz-wiz-actions' }, back())),

            mic: () => {
                const bars = el('div', { class: 'jz-meter' }, Array.from({ length: 16 }, (_, k) => el('span', { style: { '--i': String(k) } })));
                const msg = el('p', { class: 'jz-wiz-lead', text: 'Click the button, allow the microphone, and say “hello”.' });
                let stream = null;
                let raf = 0;
                let heard = false;
                const nextBtn = el('button', { class: 'jz-btn primary', type: 'button', onclick: () => show(4) }, 'Continue', icon('next', 'jz-ic xs'));
                const allow = el('button', {
                    class: 'jz-btn ghost', type: 'button',
                    onclick: async () => {
                        try {
                            stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
                        } catch (e) {
                            msg.textContent = 'I couldn’t get the microphone. Click the lock icon in the address bar, allow the microphone, and try again. You can also skip this and type to me.';
                            return;
                        }
                        allow.hidden = true;
                        const ctx = new (window.AudioContext || window.webkitAudioContext)();
                        const an = ctx.createAnalyser();
                        an.fftSize = 512;
                        ctx.createMediaStreamSource(stream).connect(an);
                        const data = new Uint8Array(an.frequencyBinCount);
                        const loop = () => {
                            an.getByteTimeDomainData(data);
                            let sum = 0;
                            for (const x of data) sum += ((x - 128) / 128) ** 2;
                            const level = Math.min(1, Math.sqrt(sum / data.length) * 6);
                            bars.style.setProperty('--lvl', level.toFixed(3));
                            [...bars.children].forEach((b, k) => b.classList.toggle('on', level * 16 > k));
                            if (level > 0.35 && !heard) {
                                heard = true;
                                msg.textContent = 'I can hear you! ✨';
                                msg.classList.add('ok');
                            }
                            raf = requestAnimationFrame(loop);
                        };
                        loop();
                        cleanup = () => { cancelAnimationFrame(raf); stream.getTracks().forEach((tr) => tr.stop()); ctx.close(); cleanup = null; };
                    },
                }, icon('mic', 'jz-ic xs'), 'Allow microphone');
                const noStt = !(window.SpeechRecognition || window.webkitSpeechRecognition);
                return el('div', { class: 'jz-wiz-step center' },
                    el('h2', { class: 'jz-wiz-title', text: 'Can I hear you?' }),
                    msg, bars,
                    noStt && callout('warn', 'This browser can’t turn speech into text.', el('p', { text: 'Chrome or Edge work best for talking. You can still type to me here.' })),
                    el('div', { class: 'jz-wiz-actions center' }, allow, nextBtn),
                    el('div', { class: 'jz-wiz-actions center' }, back(), el('button', { class: 'jz-linkbtn', type: 'button', onclick: () => show(4), text: 'Skip' })));
            },

            done: () => {
                const st = S.status || {};
                const b = st.brain || {};
                const v = st.voice || {};
                const voiceLine = v.state === 'loading' ? 'Starting up. I’ll use my basic voice until it’s ready.'
                    : v.state === 'error' ? 'Needs attention (see Settings > Voice).'
                        : v.mode === 'google' ? `Google TTS${v.engine ? ` (${v.engine})` : ''}`
                            : v.mode === 'browser' ? 'Browser voice' : v.mode === 'remote' ? 'Cloud GPU' : 'This computer';
                return el('div', { class: 'jz-wiz-step center' },
                    SCENES.celebrate({ emoji: '🎉' }).node,
                    el('h2', { class: 'jz-wiz-title', text: 'All set!' }),
                    el('div', { class: 'jz-summary' },
                        el('div', null, el('span', { text: '🧠 Brain' }), el('strong', { text: b.state === 'ready' ? `${b.name}${b.model ? ' · ' + b.model : ''}` : 'Not set yet' })),
                        el('div', null, el('span', { text: '🔊 Voice' }), el('strong', { text: voiceLine }))),
                    el('p', { class: 'jz-wiz-lead', text: 'Tap the microphone and say hello. Change anything later with the ⚙ button.' }),
                    el('div', { class: 'jz-wiz-actions center' },
                        el('button', {
                            class: 'jz-btn primary big', type: 'button',
                            onclick: async () => {
                                try { await saveSettings({ onboarded: true }); } catch (e) { /* not fatal */ }
                                close();
                            },
                        }, 'Start talking', icon('mic', 'jz-ic xs'))),
                    guideLink('talk', 'Watch the 1-minute guide first'));
            },
        };

        function show(k, dir = 1) {
            if (cleanup) cleanup();
            i = Math.max(0, Math.min(names.length - 1, k));
            [...dots.children].forEach((d, n) => { d.classList.toggle('on', n <= i); d.classList.toggle('cur', n === i); });
            const view = VIEWS[names[i]]();
            view.classList.add(dir > 0 ? 'from-right' : 'from-left');
            body.replaceChildren(view);
            body.scrollTop = 0;
            requestAnimationFrame(() => requestAnimationFrame(() => view.classList.add('is-in')));
        }

        document.body.append(root);
        wiz = { root, close };
        requestAnimationFrame(() => root.classList.add('is-open'));
        show(0);
        schedulePoll();
    }

    // ------------------------------------------------------------------ keyboard + boot
    document.addEventListener('keydown', (e) => {
        if (e.key !== 'Escape') return;
        if (guide) closeGuide();
        else if (drawer && drawer.classList.contains('is-open')) closeDrawer();
    });

    async function boot() {
        mountLauncher();
        try {
            await loadAll();
        } catch (e) {
            S.offline = true;
            renderChips();
            schedulePoll();
            return;
        }
        if (!S.settings.onboarded && !store('jz-wizard-later')) openWizard();
    }

    window.KakiVoice = KakiVoice;
    window.KakiSettings = {
        open: openDrawer,
        close: closeDrawer,
        openGuide,
        openWizard,
        onStatus,
        get status() { return S.status; },
        get voiceMode() { return S.status && S.status.voice ? S.status.voice.mode : null; },
    };

    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
    else boot();
})();
