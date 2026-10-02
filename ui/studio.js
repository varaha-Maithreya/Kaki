// Kaki Studio: create, edit and voice personas. Vanilla JS, hash-routed, no build step —
// this is a small enough surface that a framework would cost more than it saves.
'use strict';

// ============================================================================ icons (feather-style)
const I = {
    personas: '<path d="M12 12a4 4 0 1 0 0-8 4 4 0 0 0 0 8Z"/><path d="M5 21v-1a7 7 0 0 1 14 0v1"/>',
    voices: '<path d="M12 2a3 3 0 0 0-3 3v6a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/><path d="M19 10v1a7 7 0 0 1-14 0v-1"/><path d="M12 18v4M8 22h8"/>',
    plan: '<path d="m12 2 2.4 6.6L21 9l-5 4.6L17.4 21 12 17.2 6.6 21 8 13.6 3 9l6.6-.4Z"/>',
    plus: '<path d="M12 5v14M5 12h14"/>',
    more: '<circle cx="12" cy="5" r="1.5"/><circle cx="12" cy="12" r="1.5"/><circle cx="12" cy="19" r="1.5"/>',
    back: '<path d="m15 18-6-6 6-6"/>',
    check: '<path d="M20 6 9 17l-5-5"/>',
    x: '<path d="M18 6 6 18M6 6l12 12"/>',
    play: '<path d="M7 5v14l12-7Z"/>',
    pause: '<path d="M7 5h4v14H7zM13 5h4v14h-4z"/>',
    upload: '<path d="M12 16V4M6 10l6-6 6 6"/><path d="M4 20h16"/>',
    mic: '<path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/><path d="M19 10v1a7 7 0 0 1-14 0v-1M12 18v4"/>',
    file: '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z"/><path d="M14 2v6h6"/>',
    chat: '<path d="M21 11.5a8.4 8.4 0 0 1-.9 3.8 8.5 8.5 0 0 1-7.6 4.7 8.4 8.4 0 0 1-3.8-.9L3 21l1.9-5.7a8.4 8.4 0 0 1-.9-3.8 8.5 8.5 0 0 1 4.7-7.6 8.4 8.4 0 0 1 3.8-.9h.5a8.48 8.48 0 0 1 8 8v.5Z"/>',
    flow: '<path d="M13 2 3 14h7l-1 8 10-12h-7l1-8Z"/>',
    heart: '<path d="M20.8 4.6a5.5 5.5 0 0 0-7.8 0L12 5.6l-1-1a5.5 5.5 0 0 0-7.8 7.8l1 1L12 21l7.8-7.6 1-1a5.5 5.5 0 0 0 0-7.8Z"/>',
    book: '<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2Z"/>',
    sparkle: '<path d="m12 3 1.9 4.9L19 9.8l-5.1 1.9L12 16.6l-1.9-4.9L5 9.8l5.1-1.9Z"/><path d="M19 3v4M21 5h-4"/>',
    crown: '<path d="m3 8 4 3 5-6 5 6 4-3-2 11H5Z"/>',
    lock: '<rect x="4" y="11" width="16" height="9" rx="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/>',
    trash: '<path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13"/>',
    copy: '<rect x="8" y="8" width="12" height="12" rx="2"/><path d="M5 16H4a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h11a1 1 0 0 1 1 1v1"/>',
    reset: '<path d="M3 12a9 9 0 1 0 3-6.7"/><path d="M3 4v5h5"/>',
    download: '<path d="M12 3v13M6 11l6 6 6-6"/><path d="M4 21h16"/>',
    history: '<path d="M3 12a9 9 0 1 0 3-6.7"/><path d="M3 4v5h5"/><path d="M12 8v5l3 2"/>',
    save: '<path d="M5 4h11l3 3v13H5Z"/><path d="M8 4v5h7V4M8 14h8v6H8Z"/>',
    warn: '<path d="M12 3 2 20h20Z"/><path d="M12 10v4M12 17h.01"/>',
    info: '<circle cx="12" cy="12" r="9"/><path d="M12 8h.01M11 12h1v5h1"/>',
    hourglass: '<path d="M6 2h12M6 22h12M8 2c0 4 8 4 8 8s-8 4-8 8M16 2c0 4-8 4-8 8s8 4 8 8"/>',
    trending: '<path d="m3 17 6-6 4 4 8-8"/><path d="M17 7h4v4"/>',
    shield: '<path d="M12 2 4 5v6c0 5 3.4 8.3 8 11 4.6-2.7 8-6 8-11V5Z"/>',
    zap: '<path d="M13 2 3 14h7l-1 8 10-12h-7Z"/>',
    globe: '<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3a14 14 0 0 1 0 18 14 14 0 0 1 0-18Z"/>',
    dots: '<circle cx="5" cy="12" r="1.6"/><circle cx="12" cy="12" r="1.6"/><circle cx="19" cy="12" r="1.6"/>',
};
const svg = (name, extra = '') => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" ${extra}>${I[name] || ''}</svg>`;

// ============================================================================ api
const API = '/api/studio';
async function api(path, { method = 'GET', json, form, isBlob } = {}) {
    const headers = { 'X-Kaki-Studio': '1' };
    let body;
    if (json !== undefined) { headers['Content-Type'] = 'application/json'; body = JSON.stringify(json); }
    else if (form) { body = form; }
    const res = await fetch(API + path, { method, headers, body });
    if (res.status === 204) return null;
    const ct = res.headers.get('content-type') || '';
    const data = isBlob ? await res.blob() : ct.includes('json') ? await res.json().catch(() => null) : await res.text();
    if (!res.ok) {
        const detail = data && data.detail;
        const err = new Error((detail && detail.message) || (typeof detail === 'string' ? detail : `Request failed (${res.status})`));
        err.status = res.status; err.feature = detail && detail.feature;
        throw err;
    }
    return data;
}
const get = p => api(p);
const post = (p, json) => api(p, { method: 'POST', json });
const put = (p, json) => api(p, { method: 'PUT', json });
const patch = (p, json) => api(p, { method: 'PATCH', json });
const del = p => api(p, { method: 'DELETE' });

// ============================================================================ dom helpers
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const timeAgo = ts => {
    const s = Math.max(0, Date.now() / 1000 - ts);
    if (s < 60) return 'just now';
    if (s < 3600) return `${Math.floor(s / 60)}m ago`;
    if (s < 86400) return `${Math.floor(s / 3600)}h ago`;
    if (s < 86400 * 30) return `${Math.floor(s / 86400)}d ago`;
    return new Date(ts * 1000).toLocaleDateString();
};
const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
function toast(kind, message) {
    const host = $('#toasts');
    const el = document.createElement('div');
    el.className = `toast ${kind}`;
    el.innerHTML = `${svg(kind === 'err' ? 'warn' : kind === 'ok' ? 'check' : 'info')}<span>${esc(message)}</span>`;
    host.appendChild(el);
    setTimeout(() => { el.classList.add('leave'); setTimeout(() => el.remove(), 260); }, 4200);
}
const okToast = m => toast('ok', m);
const errToast = e => toast('err', e && e.message ? e.message : String(e));

let closeMenu = () => {};
function openMenu(anchor, items) {
    closeMenu();
    const rect = anchor.getBoundingClientRect();
    const menu = document.createElement('div');
    menu.className = 'menu';
    menu.innerHTML = items.map((it, i) => it === '-' ? '<hr>' :
        `<button data-i="${i}" class="${it.danger ? 'danger' : ''}">${svg(it.icon)}<span>${esc(it.label)}</span></button>`).join('');
    document.getElementById('layer').appendChild(menu);
    const top = Math.min(rect.bottom + 6, window.innerHeight - menu.offsetHeight - 10);
    const left = Math.min(rect.right - menu.offsetWidth, window.innerWidth - menu.offsetWidth - 10);
    menu.style.top = `${Math.max(8, top)}px`;
    menu.style.left = `${Math.max(8, left)}px`;
    menu.addEventListener('click', e => {
        const b = e.target.closest('button');
        if (b) { closeMenu(); items[+b.dataset.i].run(); }
    });
    const onDoc = e => { if (!menu.contains(e.target) && e.target !== anchor) closeMenu(); };
    const onKey = e => { if (e.key === 'Escape') closeMenu(); };
    setTimeout(() => { document.addEventListener('click', onDoc); document.addEventListener('keydown', onKey); }, 0);
    closeMenu = () => { menu.remove(); document.removeEventListener('click', onDoc); document.removeEventListener('keydown', onKey); closeMenu = () => {}; };
}

function modal(bodyHtml, { wide = false, onClose } = {}) {
    const scrim = document.createElement('div');
    scrim.className = 'scrim';
    scrim.innerHTML = `<div class="modal ${wide ? 'wide' : ''}" role="dialog" aria-modal="true">${bodyHtml}</div>`;
    document.getElementById('layer').appendChild(scrim);
    const box = $('.modal', scrim);
    const close = () => { StudioAudio.Player.stop(); scrim.remove(); document.removeEventListener('keydown', onKey); onClose && onClose(); };
    const onKey = e => { if (e.key === 'Escape') close(); };
    scrim.addEventListener('mousedown', e => { if (e.target === scrim) close(); });
    document.addEventListener('keydown', onKey);
    box.querySelector('[data-close]') && box.querySelector('[data-close]').addEventListener('click', close);
    return { scrim, box, close };
}

function confirmDialog(title, body, confirmLabel = 'Delete', danger = true) {
    return new Promise(resolve => {
        const m = modal(`
            <button class="icon-btn close" data-close>${svg('x')}</button>
            <div class="modal-body">
                <h2>${esc(title)}</h2>
                <p class="muted">${body}</p>
            </div>
            <div class="modal-foot">
                <span></span>
                <div class="right">
                    <button class="btn ghost" data-cancel>Cancel</button>
                    <button class="btn ${danger ? 'danger' : 'primary'}" data-ok>${esc(confirmLabel)}</button>
                </div>
            </div>`, { onClose: () => resolve(false) });
        $('[data-cancel]', m.box).onclick = m.close;
        $('[data-ok]', m.box).onclick = () => { m.close(); resolve(true); };
    });
}

// ============================================================================ state
const S = { personas: [], traitsSpec: [], voices: { stock: [], cloned: [], clone: {} }, plan: {}, app: {} };

async function refreshApp() { S.app = await get('/state'); paintLiveCard(); return S.app; }
async function refreshPersonas() { const r = await get('/personas'); S.personas = r.personas; S.traitsSpec = r.traits; }
async function refreshVoices() { S.voices = await get('/voices'); }
async function refreshPlan() { S.plan = await get('/plan'); }

function paintLiveCard() {
    const host = $('#live-card');
    if (!host) return;
    const active = S.app.active;
    if (!active) { host.innerHTML = ''; return; }
    const eng = S.app.engine || {};
    const live = eng.ready && !eng.busy ? 'live' : eng.busy ? 'warn' : '';
    const label = eng.busy ? 'Speaking…' : eng.ready ? 'Ready' : (eng.voice && eng.voice.detail) || 'Starting…';
    host.innerHTML = `
        <div class="orb sm breathe" style="--h:${active.hue}"></div>
        <div class="who">
            <b>${esc(active.name)}</b>
            <span><i class="dot ${live}"></i>${esc(label)}</span>
        </div>`;
}

// ============================================================================ router
const routes = { personas: renderPersonaList, voices: renderVoices, plan: renderPlan };
function parseHash() {
    const [, view = 'personas', id, sub] = (location.hash || '#/personas').slice(2).split('/');
    return { view, id, sub };
}
async function route() {
    closeMenu(); StudioAudio.Player.stop();
    const r = parseHash();
    $$('.nav a').forEach(a => a.classList.toggle('on', a.dataset.nav === r.view));
    const main = $('#main');
    main.innerHTML = '<div class="view"><div class="skeleton" style="height:220px;border-radius:28px"></div></div>';
    try {
        if (r.view === 'personas' && r.id) await renderPersonaEditor(r.id, r.sub);
        else if (routes[r.view]) await routes[r.view]();
        else { location.hash = '#/personas'; return; }
    } catch (e) {
        main.innerHTML = `<div class="view"><div class="empty panel" style="padding:60px">${svg('warn')}<p>${esc(e.message)}</p>
            <a class="btn" href="#/personas">Back to personas</a></div></div>`;
    }
    main.focus();
}
window.addEventListener('hashchange', route);

// ============================================================================ nav (built once)
function buildNav() {
    const nav = $('.nav');
    nav.innerHTML = [
        ['personas', 'Personas'], ['voices', 'Voices'], ['plan', 'Plan'],
    ].map(([id, label]) => `<a href="#/${id}" data-nav="${id}">${svg(id)}<span class="label">${label}</span>${id === 'plan' ? '<span class="pro-dot"></span>' : ''}</a>`).join('');
}

// ============================================================================ persona list
function personaCard(p) {
    const badge = p.builtin ? '<span class="chip accent">Built in</span>' : p.draft ? '<span class="chip warn">Draft</span>' : '';
    return `
    <div class="card ${p.active ? 'active' : ''}" data-open="${p.id}" tabindex="0" role="button" aria-label="Open ${esc(p.name)}">
        <div class="card-top">
            <div class="orb md breathe" style="--h:${p.hue}"></div>
            <button class="icon-btn" data-menu="${p.id}" aria-label="More" onclick="event.stopPropagation()">${svg('more')}</button>
        </div>
        <div>
            <h3>${esc(p.name)}</h3>
            <p>${esc(p.tagline) || '<span class="muted">No tagline yet</span>'}</p>
        </div>
        <div class="card-foot">
            <div class="meta">${p.active ? '<span class="chip ok">Speaking now</span>' : badge}
                ${p.sources ? `<span>· ${p.sources} source${p.sources === 1 ? '' : 's'}</span>` : ''}</div>
            <span class="quick">${timeAgo(p.updated_at)}</span>
        </div>
    </div>`;
}

async function renderPersonaList() {
    await Promise.all([refreshPersonas(), refreshApp()]);
    const active = S.personas.find(p => p.active) || S.personas[0];
    $('#main').innerHTML = `
    <div class="view">
        <div class="hero" style="--h:${active.hue}">
            <div class="orb xl breathe" style="--h:${active.hue}"></div>
            <div>
                <div class="eyebrow">Now speaking as</div>
                <div class="name">${esc(active.name)}</div>
                <p class="tagline">${esc(active.tagline) || 'No tagline yet — give this persona a one-line pitch.'}</p>
                <div class="chips">
                    <span class="chip">${svg('voices')} ${voiceLabel(active.voice_id)}</span>
                    ${active.sources ? `<span class="chip">${svg('book')} ${active.sources} learned source${active.sources === 1 ? '' : 's'}</span>` : ''}
                    ${active.builtin ? `<span class="chip accent">Built in</span>` : ''}
                    ${!active.builtin && S.app.applied && !S.app.applied.personality_synced ?
                      `<span class="chip warn">${svg('warn')} Voice only — personality not yet live</span>` : ''}
                </div>
            </div>
            <div class="side">
                <a class="btn primary" href="#/personas/${active.id}">Edit persona</a>
                <a class="btn ghost" href="/">Open voice chat</a>
            </div>
        </div>

        <div class="section-head" style="margin-top:44px">
            <div><h2>Your cast</h2><p>Every avatar you've built, and the voice each one speaks with.</p></div>
            <div class="actions">
                <button class="btn ghost" id="import-btn">${svg('upload')} Import</button>
                <button class="btn primary" id="new-btn">${svg('plus')} New persona</button>
            </div>
        </div>
        <div class="cards" id="card-grid">
            ${S.personas.map(personaCard).join('')}
            <div class="card new" id="new-card" tabindex="0" role="button" aria-label="Create a new persona">
                <div class="plus">${svg('plus')}</div>
                <b style="margin-top:10px">New persona</b>
                <span class="muted" style="font-size:12.5px">From scratch, or from a chat export</span>
            </div>
        </div>
        <input type="file" id="import-file" accept=".json" hidden>
    </div>`;

    $('#card-grid').addEventListener('click', e => {
        const menuBtn = e.target.closest('[data-menu]');
        if (menuBtn) return openPersonaMenu(menuBtn, menuBtn.dataset.menu);
        const card = e.target.closest('[data-open]');
        if (card) location.hash = `#/personas/${card.dataset.open}`;
    });
    $('#card-grid').addEventListener('keydown', e => {
        if (e.key !== 'Enter') return;
        const card = e.target.closest('[data-open]');
        if (card) location.hash = `#/personas/${card.dataset.open}`;
    });
    $('#new-btn').onclick = $('#new-card').onclick = openCreateModal;
    $('#import-btn').onclick = () => $('#import-file').click();
    $('#import-file').onchange = async e => {
        const file = e.target.files[0]; if (!file) return;
        const form = new FormData(); form.append('file', file);
        try { const p = await api('/personas/import', { method: 'POST', form }); okToast(`Imported "${p.name}".`); location.hash = `#/personas/${p.id}`; }
        catch (err) { errToast(err); }
        e.target.value = '';
    };
}
function voiceLabel(vid) {
    const all = [...S.voices.stock, ...S.voices.cloned];
    const v = all.find(v => v.id === vid);
    return v ? v.name : 'Kaki';
}

function openPersonaMenu(anchor, id) {
    const p = S.personas.find(p => p.id === id);
    const items = [
        { icon: 'personas', label: 'Open', run: () => location.hash = `#/personas/${id}` },
        !p.active && { icon: 'check', label: 'Make active', run: () => activatePersona(id) },
        { icon: 'copy', label: 'Duplicate', run: async () => { try { const d = await post(`/personas/${id}/duplicate`); await refreshPersonas(); renderPersonaList(); okToast(`Duplicated as "${d.name}".`); } catch (e) { errToast(e); } } },
        { icon: 'download', label: 'Export', run: () => window.open(`${API}/personas/${id}/export`, '_blank') },
        p.builtin ? { icon: 'reset', label: 'Reset to factory', run: () => resetPersona(id) } : '-',
        !p.builtin && { icon: 'trash', label: 'Delete', danger: true, run: () => deletePersona(id) },
    ].filter(Boolean);
    openMenu(anchor, items);
}
async function activatePersona(id) {
    try {
        const r = await post(`/personas/${id}/activate`);
        await refreshApp();
        // Voice takes effect immediately. Personality is owned by the CRM brain, which doesn't yet
        // have a way to receive it — say so plainly rather than implying the switch is complete.
        toast(r.applied.personality_synced ? 'ok' : 'info',
              r.applied.personality_synced ? 'This persona is now speaking.' : (r.applied.note || 'Voice switched.'));
        route();
    } catch (e) { errToast(e); }
}
async function resetPersona(id) {
    if (!await confirmDialog('Reset Kaki?', 'This clears every edit and learned source, back to how she shipped.', 'Reset', true)) return;
    try { await post(`/personas/${id}/reset`); okToast('Reset to factory settings.'); route(); } catch (e) { errToast(e); }
}
async function deletePersona(id) {
    const p = S.personas.find(p => p.id === id);
    if (!await confirmDialog(`Delete "${p.name}"?`, 'This removes the persona and everything it learned. This can\'t be undone.')) return;
    try { await del(`/personas/${id}`); await refreshPersonas(); toast('ok', 'Deleted.'); location.hash = '#/personas'; route(); } catch (e) { errToast(e); }
}

function openCreateModal() {
    const m = modal(`
        <button class="icon-btn close" data-close>${svg('x')}</button>
        <div class="modal-body">
            <h2>New persona</h2>
            <div class="field"><span>Name</span><input class="input big" id="cp-name" maxlength="60" placeholder="e.g. Nova" autofocus></div>
            <div class="field"><span>Tagline (optional)</span><input class="input" id="cp-tag" maxlength="140" placeholder="A one-line pitch for who this is"></div>
        </div>
        <div class="modal-foot">
            <span class="hint">You can teach it from a chat export next.</span>
            <div class="right">
                <button class="btn ghost" data-cancel>Cancel</button>
                <button class="btn primary" id="cp-create">${svg('plus')} Create</button>
            </div>
        </div>`);
    $('[data-cancel]', m.box).onclick = m.close;
    const nameEl = $('#cp-name', m.box);
    nameEl.addEventListener('keydown', e => { if (e.key === 'Enter') $('#cp-create', m.box).click(); });
    $('#cp-create', m.box).onclick = async () => {
        const name = nameEl.value.trim();
        if (!name) return nameEl.focus();
        try {
            const p = await post('/personas', { name, tagline: $('#cp-tag', m.box).value.trim() });
            m.close(); location.hash = `#/personas/${p.id}`;
        } catch (e) { errToast(e); }
    };
}

// ============================================================================ persona editor
const TABS = [
    ['identity', 'Identity', 'personas'], ['personality', 'Personality', 'sparkle'],
    ['knowledge', 'Knowledge', 'book'], ['voice', 'Voice', 'voices'], ['history', 'History', 'history'],
];
const HUES = [268, 292, 328, 12, 34, 158, 190, 210];

let ED = null; // { record, dirty:{}, saving, tab }

async function renderPersonaEditor(id, tab = 'identity') {
    const [record] = await Promise.all([get(`/personas/${id}`), refreshVoices(), S.traitsSpec.length ? null : refreshPersonas()]);
    ED = { record, dirty: {}, tab: TABS.some(t => t[0] === tab) ? tab : 'identity' };
    paintEditor();
}
function edValue(key) { return key in ED.dirty ? ED.dirty[key] : ED.record[key]; }
function markDirty(key, value) { ED.dirty[key] = value; paintSaveBar(); }
function isDirty() { return Object.keys(ED.dirty).length > 0; }

function paintEditor() {
    const r = ED.record;
    $('#main').innerHTML = `
    <div class="view">
        <a class="back" href="#/personas">${svg('back')} All personas</a>
        <div class="editor-head">
            <div class="orb lg breathe" data-hue-preview style="--h:${edValue('hue')}"></div>
            <div class="titles">
                <input class="input big" id="ed-name" maxlength="60" value="${esc(edValue('name'))}" placeholder="Name" ${r.builtin ? '' : ''}>
                <input class="input" style="margin-top:8px;max-width:480px" id="ed-tag" maxlength="140" value="${esc(edValue('tagline'))}" placeholder="A one-line tagline">
            </div>
            <div class="actions">
                ${r.active ? '<span class="chip ok">' + svg('check') + ' Speaking now</span>' : `<button class="btn" id="ed-activate">${svg('check')} Make active</button>`}
                <button class="icon-btn" id="ed-menu">${svg('more')}</button>
            </div>
        </div>
        ${r.active && !r.builtin && S.app.applied && !S.app.applied.personality_synced ?
          `<div class="note" style="margin-bottom:24px">${svg('warn')} Its voice is live. Personality isn't wired to the brain yet — see the History tab for what would be sent.</div>` : ''}

        <div class="tabs" role="tablist">
            ${TABS.map(([id, label, icon]) => `<button role="tab" class="${ED.tab === id ? 'on' : ''}" data-tab="${id}">${svg(icon)}<span>${label}</span>${id === 'knowledge' && r.sources.length ? `<span class="count">${r.sources.length}</span>` : ''}</button>`).join('')}
        </div>

        <div class="panel pane" id="tab-pane"></div>
    </div>
    <div class="savebar" id="savebar">
        <span id="save-status">Unsaved changes</span>
        <div class="right" style="display:flex;gap:10px">
            <button class="btn ghost sm" id="sb-discard">Discard</button>
            <button class="btn primary sm" id="sb-save">${svg('save')} Save<kbd>Ctrl+S</kbd></button>
        </div>
    </div>`;

    $('#ed-name').oninput = e => { markDirty('name', e.target.value); $('.wizard-preview b', document).forEach && 0; };
    $('#ed-tag').oninput = e => markDirty('tagline', e.target.value);
    if (!r.active) $('#ed-activate').onclick = () => activatePersona(r.id);
    $('#ed-menu').onclick = e => openPersonaMenu(e.currentTarget, r.id);
    $$('.tabs button').forEach(b => b.onclick = () => { ED.tab = b.dataset.tab; location.hash = `#/personas/${r.id}/${b.dataset.tab}`; paintEditor(); });
    $('#sb-discard').onclick = () => { ED.dirty = {}; paintEditor(); };
    $('#sb-save').onclick = saveEditor;
    paintTab();
    paintSaveBar();
}

function paintSaveBar() {
    const bar = $('#savebar'); if (!bar) return;
    bar.classList.toggle('show', isDirty());
}
async function saveEditor() {
    if (!isDirty()) return;
    const bar = $('#savebar'); const btn = $('#sb-save');
    btn.disabled = true; btn.innerHTML = `<span class="spinner"></span> Saving`;
    try {
        const updated = await put(`/personas/${ED.record.id}`, { ...ED.dirty, base_version: ED.record.version });
        ED.record = updated; ED.dirty = {};
        await refreshPersonas(); await refreshApp();
        okToast('Saved.');
        paintEditor();
    } catch (e) {
        if (e.status === 409) {
            const fresh = await get(`/personas/${ED.record.id}`);
            ED.record = fresh; // keep ED.dirty so the user's edits survive the reload
            toast('err', 'Someone changed this persona elsewhere — reloaded the latest version. Your edits are still here; save again.');
            paintEditor();
        } else errToast(e);
    } finally { btn.disabled = false; btn.innerHTML = `${svg('save')} Save<kbd>Ctrl+S</kbd>`; }
}
document.addEventListener('keydown', e => {
    if ((e.ctrlKey || e.metaKey) && e.key === 's' && ED && parseHash().view === 'personas') { e.preventDefault(); saveEditor(); }
});

function paintTab() {
    const pane = $('#tab-pane');
    const fn = { identity: paneIdentity, personality: panePersonality, knowledge: paneKnowledge, voice: paneVoice, history: paneHistory }[ED.tab];
    pane.innerHTML = fn.html();
    fn.wire && fn.wire();
}

// ---- identity ------------------------------------------------------------
const paneIdentity = {
    html: () => {
        const r = ED.record;
        return `
        <div class="field"><span>Hue</span><div class="hues">${HUES.map(h => `<button class="hue ${edValue('hue') === h ? 'on' : ''}" data-hue="${h}" style="background:hsl(${h} 80% 62%)" aria-label="Hue ${h}"></button>`).join('')}</div></div>
        <div class="grid-2">
            <div class="field"><span>Language</span><input class="input" id="id-lang" value="${esc(edValue('language'))}" maxlength="40" placeholder="English"></div>
            <div class="field"><span>Opening line (optional)</span><input class="input" id="id-greet" value="${esc(edValue('greeting'))}" maxlength="300" placeholder="How they say hello"></div>
        </div>
        <div class="field"><span>Description</span>
            <textarea class="textarea" id="id-desc" maxlength="8000" rows="6" placeholder="Who are they? Background, role, what they care about.">${esc(edValue('description'))}</textarea>
            <small>Free text — this goes straight into the brief the voice reads from.</small>
        </div>
        <div class="grid-2">
            <div class="field"><span>Always</span><textarea class="textarea" id="id-do" maxlength="4000" rows="4" placeholder="Rules it always follows">${esc((edValue('rules') || r.rules).do)}</textarea></div>
            <div class="field"><span>Never</span><textarea class="textarea" id="id-dont" maxlength="4000" rows="4" placeholder="Things it avoids">${esc((edValue('rules') || r.rules).dont)}</textarea></div>
        </div>
        ${r.builtin ? `<div class="note info">${svg('info')} Kaki's constitution and speaking rules from the CRM brain always apply underneath whatever you write here.</div>` : ''}`;
    },
    wire: () => {
        $$('.hue', $('#tab-pane')).forEach(b => b.onclick = () => { markDirty('hue', +b.dataset.hue); $('[data-hue-preview]').style.setProperty('--h', b.dataset.hue); $$('.hue').forEach(x => x.classList.toggle('on', x === b)); });
        $('#id-lang').oninput = e => markDirty('language', e.target.value);
        $('#id-greet').oninput = e => markDirty('greeting', e.target.value);
        $('#id-desc').oninput = e => markDirty('description', e.target.value);
        const rules = () => ({ do: $('#id-do').value, dont: $('#id-dont').value });
        $('#id-do').oninput = $('#id-dont').oninput = () => markDirty('rules', rules());
    },
};

// ---- personality -----------------------------------------------------------
const panePersonality = {
    html: () => {
        const traits = edValue('traits');
        const suggested = suggestedFromSources();
        return `
        <div class="traits">
            ${S.traitsSpec.map(([key, lo, hi]) => {
                const v = traits[key];
                const s = suggested[key];
                return `<div class="trait-row">
                    <span class="lo ${v <= 50 ? 'lead' : ''}">${cap(lo)}</span>
                    <input class="range" type="range" min="0" max="100" value="${v}" data-trait="${key}" style="--v:${v}%">
                    <span class="hi ${v > 50 ? 'lead' : ''}">${cap(hi)}</span>
                </div>
                ${s !== undefined && s !== v ? `<div class="suggested" style="margin:-10px 0 0 110px">${svg('sparkle')} Learned material suggests ${s} — <button class="btn ghost sm" data-apply-trait="${key}" data-apply-val="${s}" style="height:22px;padding:0 8px">use it</button></div>` : ''}`;
            }).join('')}
        </div>`;
    },
    wire: () => {
        $$('[data-trait]').forEach(input => {
            const row = input.closest('.trait-row');
            input.oninput = () => {
                input.style.setProperty('--v', `${input.value}%`);
                row.querySelector('.lo').classList.toggle('lead', +input.value <= 50);
                row.querySelector('.hi').classList.toggle('lead', +input.value > 50);
                markDirty('traits', { ...edValue('traits'), [input.dataset.trait]: +input.value });
            };
        });
        $$('[data-apply-trait]').forEach(b => b.onclick = () => { markDirty('traits', { ...edValue('traits'), [b.dataset.applyTrait]: +b.dataset.applyVal }); paintTab(); });
    },
};
const cap = s => s.charAt(0).toUpperCase() + s.slice(1);
function suggestedFromSources() {
    const chats = ED.record.sources.filter(s => s.kind === 'chat' && s.suggested_traits && Object.keys(s.suggested_traits).length);
    if (!chats.length) return {};
    const out = {};
    for (const key of Object.keys(chats[0].suggested_traits)) out[key] = Math.round(chats.reduce((a, c) => a + c.suggested_traits[key], 0) / chats.length);
    return out;
}

// ---- knowledge -------------------------------------------------------------
const FORMAT_ICON = { markdown: 'file', text: 'file', pdf: 'file', json: 'chat' };
const KIND_META = { chat: ['chat', 'Chat'], workflow: ['flow', 'Workflow'], behaviour: ['heart', 'Behaviour'], knowledge: ['book', 'Knowledge'] };
const paneKnowledge = {
    html: () => {
        const r = ED.record;
        return `
        <div class="drop" id="kn-drop" tabindex="0" role="button" aria-label="Upload files">
            <div class="glyph">${svg('upload')}</div>
            <b>Drop chats, workflows or notes here</b>
            <span class="muted" style="font-size:13px">or click to browse — Kaki learns how they talk and what they know</span>
            <div class="formats"><span class="chip">.md</span><span class="chip">.txt</span><span class="chip">.pdf</span><span class="chip">.json</span></div>
            <input type="file" id="kn-file" multiple hidden accept=".md,.markdown,.txt,.pdf,.json">
        </div>
        <div class="sources" id="kn-list">${r.sources.length ? r.sources.map(sourceRow).join('') : `<div class="empty">${svg('book')}<p>Nothing uploaded yet — this persona speaks from its Identity and Personality tabs alone.</p></div>`}</div>`;
    },
    wire: () => {
        const drop = $('#kn-drop'), input = $('#kn-file');
        drop.onclick = () => input.click();
        drop.onkeydown = e => { if (e.key === 'Enter') input.click(); };
        input.onchange = () => uploadSources(input.files);
        ['dragenter', 'dragover'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('over'); }));
        ['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove('over'); }));
        drop.addEventListener('drop', e => uploadSources(e.dataTransfer.files));
        wireSourceRows();
    },
};
function sourceRow(m) {
    const [icon] = KIND_META[m.kind];
    const speakerOpts = (m.speakers || []).map(s => `<option value="${esc(s.name)}" ${s.name === m.speaker ? 'selected' : ''}>${esc(s.name)} (${s.messages})</option>`).join('');
    return `
    <div class="source" data-src="${m.id}">
        <div class="source-head">
            <div class="ficon">${svg(FORMAT_ICON[m.format] || 'file')}</div>
            <div class="fname"><b>${esc(m.filename)}</b><span>${m.words.toLocaleString()} words · uploaded ${timeAgo(m.created_at)}${m.truncated ? ' · trimmed to fit' : ''}</span></div>
            <button class="icon-btn" data-remove-src="${m.id}" aria-label="Remove">${svg('trash')}</button>
        </div>
        <div class="source-controls">
            <select class="select" data-kind="${m.id}">${Object.entries(KIND_META).map(([k, [, label]]) => `<option value="${k}" ${k === m.kind ? 'selected' : ''}>${label}</option>`).join('')}</select>
            ${m.speakers && m.speakers.length > 1 ? `<span class="hint">as</span><select class="select" data-speaker="${m.id}">${speakerOpts}</select>` : ''}
        </div>
        ${m.habits && m.habits.length ? `<div class="habits">${m.habits.map(h => `<span class="habit">${esc(h)}</span>`).join('')}</div>` : ''}
        ${m.samples && m.samples[0] ? `<div class="quote">“${esc(m.samples[0])}”</div>` : ''}
    </div>`;
}
function wireSourceRows() {
    $$('[data-remove-src]').forEach(b => b.onclick = async () => {
        try { await del(`/personas/${ED.record.id}/sources/${b.dataset.removeSrc}`); ED.record = await get(`/personas/${ED.record.id}`); paintTab(); paintEditor(); }
        catch (e) { errToast(e); }
    });
    $$('[data-kind]').forEach(s => s.onchange = () => patchSource(s.dataset.kind, { kind: s.value }));
    $$('[data-speaker]').forEach(s => s.onchange = () => patchSource(s.dataset.speaker, { speaker: s.value }));
}
async function patchSource(sid, body) {
    try {
        const meta = await patch(`/personas/${ED.record.id}/sources/${sid}`, body);
        const i = ED.record.sources.findIndex(s => s.id === sid);
        ED.record.sources[i] = meta;
        $(`[data-src="${sid}"]`).outerHTML = sourceRow(meta);
        wireSourceRows();
    } catch (e) { errToast(e); }
}
async function uploadSources(fileList) {
    const files = Array.from(fileList);
    if (!files.length) return;
    const form = new FormData(); files.forEach(f => form.append('files', f));
    toast('info', `Reading ${files.length} file${files.length > 1 ? 's' : ''}…`);
    try {
        const r = await api(`/personas/${ED.record.id}/sources`, { method: 'POST', form });
        ED.record = await get(`/personas/${ED.record.id}`);
        paintEditor();
        if (r.added.length) okToast(`Learned from ${r.added.length} file${r.added.length > 1 ? 's' : ''}.`);
        r.errors.forEach(e => errToast({ message: `${e.filename}: ${e.message}` }));
    } catch (e) { errToast(e); }
}

// ---- voice -----------------------------------------------------------------
const paneVoice = {
    html: () => `
        <div class="tryline"><input id="v-try" maxlength="200" placeholder="Type a line to hear this persona say it…" value="Hey, it's good to hear from you."><button class="icon-btn" id="v-try-play">${svg('play')}</button></div>
        <div id="v-grid">${voiceGrid(edValue('voice_id'), true)}</div>
        <a class="btn ghost" href="#/voices" style="width:max-content">${svg('voices')} Manage all voices</a>`,
    wire: () => {
        wireVoiceGrid(true);
        $('#v-try-play').onclick = () => previewVoice(edValue('voice_id'), $('#v-try').value.trim(), $('#v-try-play'));
    },
};
function voiceGrid(selectedId, selectable) {
    const all = [...S.voices.stock, ...S.voices.cloned];
    return `<div class="voice-grid">${all.map(v => voiceCard(v, selectable && v.id === selectedId)).join('')}</div>`;
}
function voiceCard(v, selected) {
    const disabled = !v.available || v.locked;
    return `
    <div class="voice ${selectable(v) ? 'selectable' : ''} ${selected ? 'selected' : ''} ${!v.available ? 'unavailable' : ''} ${v.locked ? 'locked' : ''}" data-voice="${v.id}">
        <div class="sel-mark">${svg('check')}</div>
        <div class="voice-head">
            <div class="orb sm" style="--h:${hueFor(v.id)}"></div>
            <div class="vname"><h3>${esc(v.name)}</h3><p>${v.kind === 'cloned' ? 'Your voice' : esc(v.description)}</p></div>
            ${v.locked ? `<span class="pro-tag">${svg('crown')}Pro</span>` : ''}
            ${v.kind === 'cloned' ? `<button class="icon-btn" data-del-voice="${v.id}" aria-label="Delete">${svg('trash')}</button>` : ''}
        </div>
        ${!v.available ? `<p class="hint">Not generated on this server yet.</p>` :
          `<button class="play" data-play="${v.id}" aria-label="Play sample">${svg('play')}</button>`}
        ${v.kind === 'cloned' ? `<p class="desc">${esc(v.quality.grade[0].toUpperCase() + v.quality.grade.slice(1))} quality · ${v.consent.method === 'live' ? 'recorded live' : 'uploaded'}</p>` : ''}
    </div>`;
}
function selectable() { return true; }
function hueFor(id) { let h = 0; for (const c of id) h = (h * 31 + c.charCodeAt(0)) % 360; return h; }
function wireVoiceGrid(assignsToPersona) {
    $$('[data-voice]').forEach(card => {
        const id = card.dataset.voice;
        const v = [...S.voices.stock, ...S.voices.cloned].find(v => v.id === id);
        const playBtn = card.querySelector('[data-play]');
        if (playBtn) playBtn.onclick = e => { e.stopPropagation(); toggleSample(v, playBtn); };
        const delBtn = card.querySelector('[data-del-voice]');
        if (delBtn) delBtn.onclick = e => { e.stopPropagation(); deleteVoice(id); };
        if (assignsToPersona) card.onclick = () => {
            if (v.locked) return openUpgradeModal();
            if (!v.available) return errToast({ message: 'This voice needs to be generated on the server first.' });
            markDirty('voice_id', id);
            $$('[data-voice]').forEach(c => c.classList.toggle('selected', c.dataset.voice === id));
        };
    });
}
async function toggleSample(v, btn) {
    if (StudioAudio.Player.isPlaying(btn)) return StudioAudio.Player.stop();
    $$('.play.on').forEach(b => { b.classList.remove('on'); b.innerHTML = svg('play'); });
    btn.classList.add('on'); btn.innerHTML = svg('pause');
    const onChange = owner => { if (owner !== btn) { btn.classList.remove('on'); btn.innerHTML = svg('play'); StudioAudio.Player.onChange.delete(onChange); } };
    StudioAudio.Player.onChange.add(onChange);
    try { await StudioAudio.Player.play(`${API}/voices/${v.id}/sample`, btn); }
    catch (e) { errToast(e); btn.classList.remove('on'); btn.innerHTML = svg('play'); }
}
async function previewVoice(voiceId, text, btn) {
    if (!text) return;
    const original = btn.innerHTML;
    btn.disabled = true; btn.innerHTML = `<span class="spinner"></span>`;
    try {
        const blob = await api(`/voices/${voiceId}/preview`, { method: 'POST', json: { text }, isBlob: true });
        await StudioAudio.Player.play(blob, btn);
    } catch (e) { errToast(e); }
    finally { btn.disabled = false; btn.innerHTML = original; }
}
async function deleteVoice(id) {
    if (!await confirmDialog('Delete this cloned voice?', 'Any persona using it will switch back to Kaki\'s voice.')) return;
    try { await del(`/voices/${id}`); await refreshVoices(); if (parseHash().view === 'personas') { ED.record = await get(`/personas/${ED.record.id}`); paintEditor(); } else route(); okToast('Voice deleted.'); }
    catch (e) { errToast(e); }
}

// ---- history -----------------------------------------------------------------
const paneHistory = {
    html: () => `<div class="timeline" id="hist-list"><div class="skeleton" style="height:120px"></div></div>`,
    wire: async () => {
        const { versions } = await get(`/personas/${ED.record.id}/history`);
        $('#hist-list').innerHTML = versions.map((v, i) => `
            <div class="version ${i === 0 ? 'current' : ''}">
                <div class="node"></div>
                <div><b>v${v.version} — ${esc(v.name)}</b><br><span>${timeAgo(v.updated_at)}${v.voice_id ? ` · ${voiceLabel(v.voice_id)}` : ''}</span></div>
                ${i === 0 ? '<span class="chip">Current</span>' : `<button class="btn ghost sm" data-restore="${v.version}">${svg('reset')} Restore</button>`}
            </div>`).join('') || `<div class="empty">${svg('history')}<p>No history yet.</p></div>`;
        $$('[data-restore]', $('#hist-list')).forEach(b => b.onclick = async () => {
            if (!await confirmDialog(`Restore v${b.dataset.restore}?`, 'This becomes the new current version. Nothing is lost — it just adds one more entry to history.', 'Restore', false)) return;
            try { ED.record = await post(`/personas/${ED.record.id}/history/${b.dataset.restore}/restore`); ED.dirty = {}; paintEditor(); okToast('Restored.'); }
            catch (e) { errToast(e); }
        });
        const brief = await get(`/personas/${ED.record.id}/brief`);
        $('#hist-list').insertAdjacentHTML('afterend', `
            <div class="section-head" style="margin-top:36px"><div><h2 style="font-size:20px">What the voice actually receives</h2></div></div>
            ${brief.native ? `<div class="note info">${svg('info')} This is factory Kaki — the brain uses its own native persona, nothing is injected.</div>` :
              `<div class="meterbar" style="margin-bottom:10px" title="${brief.chars}/${brief.limit} characters"><i style="--p:${Math.min(100, brief.chars / brief.limit * 100)}%"></i></div>
               <pre class="brief">${esc(brief.brief)}</pre>`}`);
    },
};

// ============================================================================ voices page
async function renderVoices() {
    await Promise.all([refreshVoices(), refreshApp()]);
    const c = S.voices.clone;
    $('#main').innerHTML = `
    <div class="view">
        <div class="topbar">
            <div><div class="eyebrow">Voices</div><div class="title">Give every persona <em>a real voice</em></div>
                <p class="lede">Free stock voices for everyone. Clone your own once you're on a paid plan.</p></div>
        </div>

        <div class="tryline"><input id="vp-try" maxlength="200" placeholder="Type something to preview…" value="Hi there, I'm glad we finally get to talk."></div>
        <div class="section-head"><h2>Stock voices</h2><p>Free, unlimited use.</p></div>
        <div class="voice-grid">${S.voices.stock.map(v => voiceCard(v, false)).join('')}</div>

        <div class="section">
            <div class="section-head">
                <h2>Your cloned voices</h2>
                <div class="actions">
                    <span class="chip ${c.allowed ? 'accent' : 'gold'}">${c.used}/${c.limit || '—'} used</span>
                    <button class="btn ${c.allowed ? 'primary' : 'gold'}" id="clone-btn">${svg(c.allowed ? 'mic' : 'crown')} Clone a voice</button>
                </div>
            </div>
            ${S.voices.cloned.length ? `<div class="voice-grid">${S.voices.cloned.map(v => voiceCard(v, false)).join('')}</div>` :
              `<div class="empty panel">${svg('mic')}<p>No cloned voices yet.</p><p class="hint">${esc(c.statement || '')}</p></div>`}
        </div>

        ${!c.allowed ? premiumBlock() : ''}
    </div>`;
    wireVoiceGrid(false);
    $('#clone-btn').onclick = () => c.allowed ? openCloneWizard() : openUpgradeModal();
    $$('[data-play]').forEach(btn => { const orig = btn.onclick; btn.onclick = async e => { e.stopPropagation();
        const text = $('#vp-try').value.trim();
        const v = [...S.voices.stock, ...S.voices.cloned].find(v => v.id === btn.closest('[data-voice]').dataset.voice);
        if (text && v.available) return previewVoice(v.id, text, btn).catch(() => toggleSample(v, btn));
        orig && orig(e);
    }; });
}
function premiumBlock() {
    return `
    <div class="section">
    <div class="premium">
        <div>
            <span class="pro-tag">${svg('crown')} Creator &amp; Studio</span>
            <h2 style="margin-top:14px">Clone a voice. <em>Sound like anyone</em> who says it's okay.</h2>
            <ul>
                <li>${svg('check')} Record 10–20 seconds, or upload a clip</li>
                <li>${svg('check')} Automatic quality check — clarity, noise, loudness</li>
                <li>${svg('check')} Consent recorded on every clone, live or uploaded</li>
                <li>${svg('check')} Up to 50 cloned voices on Studio</li>
            </ul>
            <button class="btn gold lg" onclick="openUpgradeModal()">${svg('crown')} See plans</button>
        </div>
        <div class="showcase"><div class="seal"><div class="ring"></div><div class="ring"></div><div class="ring"></div>${svg('mic')}</div></div>
    </div>
    </div>`;
}
function openUpgradeModal() { location.hash = '#/plan'; }

// ---- clone wizard --------------------------------------------------------
function openCloneWizard() {
    const W = { step: 'method', method: null, name: '', consentName: '', consentConfirmed: false,
                challenge: null, clip: null, quality: null, recorder: null, cancelled: false };
    const steps = () => W.method === 'live' ? ['method', 'consent', 'record', 'review', 'name'] : ['method', 'upload', 'consent2', 'review', 'name'];

    const m = modal(`<div class="wizard">
        <div class="wizard-side">
            <div class="wizard-preview">
                <div class="orb lg breathe" id="wz-orb" style="--h:${hueFor('new')}"></div>
                <b id="wz-name">New voice</b><span id="wz-sub">Let's give this persona a real voice.</span>
            </div>
            <ol class="steps" id="wz-steps"></ol>
        </div>
        <div class="wizard-main">
            <div class="modal-body" id="wz-body"></div>
            <div class="modal-foot"><button class="btn ghost" id="wz-back">${svg('back')} Back</button>
                <div class="right"><button class="btn primary" id="wz-next">Continue</button></div></div>
        </div>
    </div>`, { wide: true, onClose: () => { W.recorder && W.recorder.release(); StudioAudio.Player.stop(); } });

    const STEP_LABEL = { method: 'How to record', upload: 'Upload a clip', consent: 'Consent', consent2: 'Consent',
                        record: 'Record', review: 'Check quality', name: 'Name it' };
    function paintSteps() {
        $('#wz-steps', m.box).innerHTML = steps().map(s => `<li class="${s === W.step ? 'on' : steps().indexOf(s) < steps().indexOf(W.step) ? 'done' : ''}">${STEP_LABEL[s]}</li>`).join('');
        $('#wz-back', m.box).style.visibility = steps()[0] === W.step ? 'hidden' : 'visible';
    }

    function go(step) { W.step = step; paintSteps(); paintStep(); }
    $('#wz-back', m.box).onclick = () => { const s = steps(); const i = s.indexOf(W.step); if (i > 0) go(s[i - 1]); };

    function paintStep() {
        const body = $('#wz-body', m.box), next = $('#wz-next', m.box);
        next.disabled = false; next.innerHTML = 'Continue';
        if (W.step === 'method') {
            body.innerHTML = `<div class="step-title">How should we record it?</div><p class="step-sub">Either way, you'll confirm you have permission to use this voice.</p>
                <div class="choice-grid">
                    <button class="choice" data-m="live">${svg('mic')}<b>Record live</b><span>Read a short script out loud — best quality, clearest consent</span></button>
                    <button class="choice" data-m="upload">${svg('upload')}<b>Upload a clip</b><span>Use an existing recording, 5–20 seconds of clear speech</span></button>
                </div>`;
            next.style.display = 'none';
            $$('.choice', body).forEach(b => b.onclick = () => { W.method = b.dataset.m; next.style.display = ''; go(b.dataset.m === 'live' ? 'consent' : 'upload'); });
            return;
        }
        next.style.display = '';
        if (W.step === 'upload') {
            body.innerHTML = `<div class="step-title">Upload a recording</div><p class="step-sub">5–20 seconds of one person talking normally works best. Longer clips are trimmed automatically.</p>
                <div class="drop" id="wz-drop" tabindex="0"><div class="glyph">${svg('upload')}</div><b>Drop an audio file</b><span class="muted" style="font-size:13px">or click to browse — most formats work</span>
                <input type="file" id="wz-file" accept="audio/*,video/webm" hidden></div>
                <div id="wz-clip-slot"></div>`;
            const drop = $('#wz-drop', body), input = $('#wz-file', body);
            drop.onclick = () => input.click();
            const handle = async file => {
                if (!file) return;
                try { W.clip = await StudioAudio.decode(file); paintClipPreview(); }
                catch (e) { errToast(e); }
            };
            input.onchange = () => handle(input.files[0]);
            ['dragover', 'dragenter'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('over'); }));
            ['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove('over'); }));
            drop.addEventListener('drop', e => handle(e.dataTransfer.files[0]));
            function paintClipPreview() {
                if (!W.clip) return;
                const peaks = StudioAudio.peaks(W.clip.samples);
                $('#wz-clip-slot', body).innerHTML = `<div class="clip"><button class="play sm" id="wz-clip-play">${svg('play')}</button><canvas id="wz-clip-wave"></canvas><span class="hint">${(W.clip.samples.length / StudioAudio.RATE).toFixed(1)}s</span></div>`;
                StudioAudio.drawWave($('#wz-clip-wave', body), peaks);
                $('#wz-clip-play', body).onclick = () => playClip($('#wz-clip-play', body), W.clip, $('#wz-clip-wave', body), peaks);
            }
            next.onclick = () => { if (!W.clip) return errToast({ message: 'Choose an audio file first.' }); go('consent2'); };
            return;
        }
        if (W.step === 'consent' || W.step === 'consent2') {
            const live = W.step === 'consent';
            body.innerHTML = `<div class="step-title">Consent</div><p class="step-sub">Required before any clone is created.</p>
                <div class="field"><span>Full name of the person whose voice this is</span><input class="input" id="wz-consent-name" maxlength="80" placeholder="e.g. Maitreya" value="${esc(W.consentName)}"></div>
                <label class="check"><input type="checkbox" id="wz-consent-check" ${W.consentConfirmed ? 'checked' : ''}><span>${esc(S.voices.clone.statement)}</span></label>
                ${live ? '' : `<div class="field"><span>Transcript (optional)</span><textarea class="textarea" id="wz-transcript" rows="3" maxlength="2000" placeholder="What is said in the clip — helps the clone sound more accurate"></textarea></div>`}`;
            next.onclick = async () => {
                const name = $('#wz-consent-name', body).value.trim();
                W.consentConfirmed = $('#wz-consent-check', body).checked;
                if (!name) return errToast({ message: 'Enter the name of the person whose voice this is.' });
                if (!W.consentConfirmed) return errToast({ message: 'Confirm consent to continue.' });
                W.consentName = name;
                if (!live) { W.transcript = $('#wz-transcript', body).value.trim(); return go('review'); }
                next.disabled = true; next.innerHTML = `<span class="spinner"></span>`;
                try { W.challenge = await post('/voices/consent', { name }); go('record'); }
                catch (e) { errToast(e); next.disabled = false; next.innerHTML = 'Continue'; }
            };
            return;
        }
        if (W.step === 'record') {
            body.innerHTML = `<div class="step-title">Read this out loud</div>
                <div class="script"><div class="label">Say your consent phrase, then the passage</div>
                    <p class="consent">${esc(W.challenge.phrase)}</p><p>${esc(W.challenge.script)}</p></div>
                <div class="recorder">
                    <button class="rec-btn" id="wz-rec"><div class="halo"></div><span id="wz-rec-icon">${svg('mic')}</span></button>
                    <div class="rec-time" id="wz-rec-time">0:00</div>
                    <div class="meter" style="width:220px"><i id="wz-rec-level"></i></div>
                    <span class="hint" id="wz-rec-hint">Tap to start recording</span>
                </div>`;
            next.style.display = 'none';
            let raf, recording = false;
            $('#wz-rec', body).onclick = async () => {
                if (!recording) {
                    try { W.recorder = new StudioAudio.Recorder(); await W.recorder.start(); }
                    catch (e) { return errToast({ message: 'Microphone access is needed to record.' }); }
                    recording = true;
                    $('#wz-rec-icon', body).innerHTML = svg('pause');
                    $('#wz-rec-hint', body).textContent = 'Tap again when you\'re done (10–20s is plenty)';
                    const tick = () => {
                        const secs = W.recorder.seconds;
                        $('#wz-rec-time', body).textContent = `${Math.floor(secs / 60)}:${String(Math.floor(secs % 60)).padStart(2, '0')}`;
                        const lvl = W.recorder.level();
                        $('#wz-rec-level', body).style.setProperty('--p', `${Math.round(lvl * 100)}%`);
                        $('#wz-rec', body).style.setProperty('--lvl', 1 + lvl * 0.35);
                        raf = requestAnimationFrame(tick);
                    };
                    tick();
                } else {
                    recording = false; cancelAnimationFrame(raf);
                    $('#wz-rec-icon', body).innerHTML = `<span class="spinner"></span>`;
                    const clip = await W.recorder.stop();
                    W.clip = clip;
                    go('review');
                }
            };
            return;
        }
        if (W.step === 'review') {
            body.innerHTML = `<div class="step-title">How does it sound?</div><p class="step-sub">We checked the recording automatically.</p>
                <div id="wz-review-slot"><div class="skeleton" style="height:220px"></div></div>`;
            next.innerHTML = 'Use this recording';
            analyseClip(body);
            return;
        }
        if (W.step === 'name') {
            body.innerHTML = `<div class="step-title">Name this voice</div><p class="step-sub">You'll pick it from the voice list when building a persona.</p>
                <div class="field"><span>Voice name</span><input class="input big" id="wz-voice-name" maxlength="40" placeholder="e.g. My voice" value="${esc(W.name)}" autofocus></div>`;
            next.innerHTML = `${svg('sparkle')} Create voice`;
            next.onclick = createClone;
            setTimeout(() => $('#wz-voice-name', body).focus(), 0);
            return;
        }
    }

    async function analyseClip(body) {
        try {
            const wav = StudioAudio.toWav(W.clip.samples);
            const form = new FormData();
            form.append('audio', wav, 'clip.wav');
            form.append('name', '__preview__'); form.append('method', W.method);
            form.append('consent_name', W.consentName); form.append('consent_confirmed', 'true');
            if (W.method === 'live') form.append('challenge_id', '__used_for_preview_only__');
            // A quality check without spending the one-time consent phrase: analyse client-side length/levels only.
            const peaks = StudioAudio.peaks(W.clip.samples);
            const dur = W.clip.samples.length / StudioAudio.RATE;
            $('#wz-review-slot', body).innerHTML = `
                <div class="clip"><button class="play sm" id="wz-rev-play">${svg('play')}</button><canvas id="wz-rev-wave"></canvas><span class="hint">${dur.toFixed(1)}s</span></div>
                <div class="quality" style="margin-top:16px">
                    <div class="grade">${svg(dur >= 8 ? 'check' : 'warn')}<b>${dur >= 8 ? 'Looks good' : 'A bit short'}</b></div>
                    <p class="hint">${dur < 8 ? 'Aim for 10–20 seconds for the most natural clone — you can re-record if you\'d like.' : 'The full quality report (noise, clipping, loudness) appears right after you name it.'}</p>
                </div>`;
            StudioAudio.drawWave($('#wz-rev-wave', body), peaks);
            $('#wz-rev-play', body).onclick = () => playClip($('#wz-rev-play', body), W.clip, $('#wz-rev-wave', body), peaks);
        } catch (e) { errToast(e); }
    }

    function playClip(btn, clip, canvas, peaks) {
        if (StudioAudio.Player.isPlaying(btn)) return StudioAudio.Player.stop();
        btn.innerHTML = svg('pause');
        const onTick = owner => { if (owner === btn) StudioAudio.drawWave(canvas, peaks, StudioAudio.Player.progress(btn)); };
        const onChange = owner => { if (owner !== btn) { btn.innerHTML = svg('play'); StudioAudio.drawWave(canvas, peaks, 0); StudioAudio.Player.onTick.delete(onTick); StudioAudio.Player.onChange.delete(onChange); } };
        StudioAudio.Player.onTick.add(onTick); StudioAudio.Player.onChange.add(onChange);
        StudioAudio.Player.play(StudioAudio.toWav(clip.samples), btn).catch(e => errToast(e));
    }

    async function createClone() {
        const name = $('#wz-voice-name', m.box).value.trim();
        if (!name) return;
        const next = $('#wz-next', m.box);
        next.disabled = true; next.innerHTML = `<span class="spinner"></span> Creating`;
        try {
            const form = new FormData();
            form.append('audio', StudioAudio.toWav(W.clip.samples), 'clip.wav');
            form.append('name', name); form.append('method', W.method);
            form.append('consent_name', W.consentName); form.append('consent_confirmed', 'true');
            if (W.method === 'live') form.append('challenge_id', W.challenge.id);
            else if (W.transcript) form.append('transcript', W.transcript);
            const voice = await api('/voices/clone', { method: 'POST', form });
            m.close(); await refreshVoices();
            okToast(`"${voice.name}" is ready. ${voice.quality.tips[0] || ''}`.trim());
            if (parseHash().view === 'personas' && ED) { ED.record = await get(`/personas/${ED.record.id}`); paintEditor(); } else route();
        } catch (e) {
            errToast(e);
            if (e.status === 402) { m.close(); openUpgradeModal(); }
        } finally { next.disabled = false; }
    }

    go('method');
}

// ============================================================================ plan page
function renderPlan() {
    return refreshPlan().then(paintPlan);
}
function paintPlan() {
    const p = S.plan;
    const tiers = [
        { id: 'free', name: 'Free', price: '$0', blurb: 'Everything to build and voice personas.', features: [
            ['Unlimited personas', true], ['Learn from chats, workflows & docs', true], ['All stock voices', true], ['Clone your own voice', false] ] },
        { id: 'creator', name: 'Creator', price: '$12/mo', blurb: 'For one voice, done right.', features: [
            ['Everything in Free', true], ['5 cloned voices', true], ['Live-record or upload consent', true], ['Priority rendering', false] ] },
        { id: 'studio', name: 'Studio', price: '$39/mo', blurb: 'For teams building a cast.', features: [
            ['Everything in Creator', true], ['50 cloned voices', true], ['Priority rendering', true], ['Early access to new voices', true] ] },
    ];
    $('#main').innerHTML = `
    <div class="view">
        <div class="topbar"><div><div class="eyebrow">Plan</div><div class="title">Free to build. <em>Paid to sound like you.</em></div>
            <p class="lede">Cloning a real voice deserves consent and a little friction — that's what keeps this from being misused.</p></div></div>

        <div class="plans">${tiers.map(t => `
            <div class="plan ${p.plan === t.id ? 'current' : ''} ${t.id === 'studio' ? 'featured' : ''}">
                ${t.id === 'studio' ? `<span class="pro-tag" style="width:max-content">${svg('crown')} Most cloning</span>` : ''}
                <h3>${t.name}</h3><div style="font-size:28px;font-weight:300">${t.price}</div><p class="muted">${t.blurb}</p>
                <ul>${t.features.map(([label, on]) => `<li class="${on ? '' : 'off'}">${svg(on ? 'check' : 'x')}<span>${label}</span></li>`).join('')}</ul>
                ${p.plan === t.id ? `<button class="btn" disabled>${svg('check')} Current plan</button>` :
                  t.id === 'free' ? '' : `<a class="btn ${t.id === 'studio' ? 'gold' : 'primary'}" href="${p.checkout_url || '#'}" target="${p.checkout_url ? '_blank' : ''}" rel="noopener">${svg('crown')} Upgrade</a>`}
            </div>`).join('')}
        </div>

        <div class="section">
            <div class="section-head"><h2>License key</h2><p>Paste the key from your receipt to unlock cloning on this install.</p></div>
            <div class="panel" style="padding:24px">
                ${p.licensed ? `<div class="note" style="border-color:rgba(116,224,176,.3);background:rgba(116,224,176,.06);color:#c8f3de">${svg('check')} Licensed to ${esc(p.licensed_to || 'you')} on the ${esc(p.label)} plan.</div>`
                             : p.error ? `<div class="note">${svg('warn')} ${esc(p.error)}</div>` : ''}
                ${!p.configured ? `<div class="note info" style="margin-top:${p.licensed || p.error ? '12px' : '0'}">${svg('info')} Licensing isn't configured on this server yet (KAKI_LICENSE_PUBLIC_KEY).</div>` : ''}
                <div class="license" style="margin-top:16px">
                    <textarea class="textarea" id="lic-input" placeholder="Paste your license key…"></textarea>
                    <div style="display:flex;flex-direction:column;gap:8px">
                        <button class="btn primary" id="lic-apply">Apply</button>
                        ${p.licensed ? '<button class="btn ghost" id="lic-remove">Remove</button>' : ''}
                    </div>
                </div>
            </div>
        </div>
    </div>`;
    $('#lic-apply').onclick = async () => {
        const token = $('#lic-input').value.trim();
        if (!token) return;
        try { await post('/plan/license', { token }); await refreshPlan(); await refreshVoices(); paintPlan(); okToast('License applied.'); }
        catch (e) { errToast(e); }
    };
    const rm = $('#lic-remove'); if (rm) rm.onclick = async () => { await del('/plan/license'); await refreshPlan(); paintPlan(); toast('ok', 'License removed.'); };
}

// ============================================================================ boot
(async function boot() {
    buildNav();
    try { await refreshApp(); } catch (e) { /* engine not mounted yet; views still load their own state */ }
    route();
    setInterval(() => { refreshApp().catch(() => {}); }, 8000);
})();
