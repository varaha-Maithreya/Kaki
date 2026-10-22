// Approvals and notifications for Kaki's tool layer (see core/tool_routes.py).
// Actions that change the physical world, send messages or run code wait here until you click
// Approve. Text from the model is rendered with textContent only, never as HTML.
(function () {
    const panel = document.getElementById('approvals');
    const toast = document.getElementById('notice');
    if (!panel || !toast) return;
    const shown = new Map();   // pending id -> card element

    function card(action) {
        const el = document.createElement('div');
        el.className = 'approval-card';
        const title = document.createElement('div');
        title.className = 'approval-title';
        title.textContent = 'Kaki wants to do this:';
        const body = document.createElement('pre');
        body.className = 'approval-summary';
        body.textContent = action.summary;
        const row = document.createElement('div');
        row.className = 'approval-actions';
        const approve = document.createElement('button');
        approve.textContent = 'Approve';
        approve.className = 'approve';
        const deny = document.createElement('button');
        deny.textContent = 'Deny';
        deny.className = 'deny';
        approve.onclick = () => decide(action.id, 'approve', el);
        deny.onclick = () => decide(action.id, 'deny', el);
        row.append(approve, deny);
        el.append(title, body, row);
        return el;
    }

    async function decide(id, verb, el) {
        el.querySelectorAll('button').forEach(b => b.disabled = true);
        try {
            const r = await fetch(`/api/tools/pending/${encodeURIComponent(id)}/${verb}`, { method: 'POST' });
            const data = await r.json().catch(() => ({}));
            if (verb === 'approve') notify(r.ok ? (data.result || 'Done.') : (data.detail || 'That did not work.'));
        } finally {
            el.remove();
            shown.delete(id);
        }
    }

    function notify(text) {
        toast.textContent = text;
        toast.classList.add('visible');
        clearTimeout(notify.timer);
        notify.timer = setTimeout(() => toast.classList.remove('visible'), 8000);
    }

    function speak(text) {
        if (window.speechSynthesis && text) window.speechSynthesis.speak(new SpeechSynthesisUtterance(text));
    }

    async function poll() {
        try {
            const pending = (await (await fetch('/api/tools/pending')).json()).pending || [];
            const ids = new Set(pending.map(a => a.id));
            for (const [id, el] of shown) if (!ids.has(id)) { el.remove(); shown.delete(id); }
            for (const a of pending) if (!shown.has(a.id)) { const el = card(a); shown.set(a.id, el); panel.append(el); }
            const notes = (await (await fetch('/api/notifications')).json()).notifications || [];
            for (const n of notes) {
                if (n.type === 'reminder') { notify('Reminder: ' + n.text); speak('Reminder: ' + n.text); }
                else if (n.text) notify(n.text);
            }
        } catch (e) {
            // Server restarting or tool routes not mounted: try again on the next tick.
        }
    }

    poll();
    setInterval(poll, 3000);
})();
