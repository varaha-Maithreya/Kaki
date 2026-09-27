// Audio helpers for Jasmine Studio: decode anything the browser can play into 24 kHz mono WAV,
// record from the mic with a live level, draw waveforms, and play one clip at a time.
// Converting in the browser means the server only ever has to parse plain WAV.
'use strict';

const StudioAudio = (() => {
    const RATE = 24000;
    const MAX_UPLOAD_SECONDS = 60;   // the server keeps the best 20 s; no need to send more

    let sharedCtx = null;
    function ctx() {
        if (!sharedCtx) sharedCtx = new (window.AudioContext || window.webkitAudioContext)();
        if (sharedCtx.state === 'suspended') sharedCtx.resume();
        return sharedCtx;
    }

    // Any audio blob/file -> Float32Array of mono samples at 24 kHz.
    async function decode(blob) {
        const bytes = await blob.arrayBuffer();
        let buffer;
        try {
            buffer = await ctx().decodeAudioData(bytes);
        } catch (e) {
            throw new Error("This browser can't read that audio file. Try WAV, MP3 or M4A.");
        }
        const seconds = Math.min(buffer.duration, MAX_UPLOAD_SECONDS);
        const off = new OfflineAudioContext(1, Math.max(1, Math.ceil(seconds * RATE)), RATE);
        const src = off.createBufferSource();
        src.buffer = buffer;
        src.connect(off.destination);   // stereo is down-mixed to mono by the destination
        src.start();
        const rendered = await off.startRendering();
        return { samples: rendered.getChannelData(0), clipped: buffer.duration > MAX_UPLOAD_SECONDS };
    }

    function toWav(samples, rate = RATE) {
        const view = new DataView(new ArrayBuffer(44 + samples.length * 2));
        const text = (o, s) => { for (let i = 0; i < s.length; i++) view.setUint8(o + i, s.charCodeAt(i)); };
        text(0, 'RIFF'); view.setUint32(4, 36 + samples.length * 2, true); text(8, 'WAVE');
        text(12, 'fmt '); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
        view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true); view.setUint16(32, 2, true);
        view.setUint16(34, 16, true); text(36, 'data'); view.setUint32(40, samples.length * 2, true);
        for (let i = 0; i < samples.length; i++) {
            const s = Math.max(-1, Math.min(1, samples[i]));
            view.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
        }
        return new Blob([view], { type: 'audio/wav' });
    }

    // Normalized peak per bucket, for drawing.
    function peaks(samples, buckets = 96) {
        const out = new Array(buckets).fill(0);
        const size = Math.max(1, Math.floor(samples.length / buckets));
        let max = 1e-6;
        for (let b = 0; b < buckets; b++) {
            let p = 0;
            const end = Math.min(samples.length, (b + 1) * size);
            for (let i = b * size; i < end; i += 4) p = Math.max(p, Math.abs(samples[i]));
            out[b] = p;
            max = Math.max(max, p);
        }
        return out.map(p => Math.pow(p / max, 0.8));
    }

    function drawWave(canvas, data, progress = 0) {
        const dpr = window.devicePixelRatio || 1;
        const w = canvas.clientWidth, h = canvas.clientHeight;
        if (!w || !h) return;
        if (canvas.width !== Math.round(w * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
        const g = canvas.getContext('2d');
        g.setTransform(dpr, 0, 0, dpr, 0, 0);
        g.clearRect(0, 0, w, h);
        const styles = getComputedStyle(canvas);
        const idle = styles.getPropertyValue('--wave').trim() || 'rgba(255,255,255,.22)';
        const done = styles.getPropertyValue('--wave-done').trim() || '#c4b5fd';
        const n = data.length, gap = 2, bar = Math.max(1.5, (w - gap * (n - 1)) / n);
        for (let i = 0; i < n; i++) {
            const bh = Math.max(2, data[i] * (h - 4));
            const x = i * (bar + gap), y = (h - bh) / 2;
            g.fillStyle = (i + 0.5) / n <= progress ? done : idle;
            g.beginPath();
            if (g.roundRect) g.roundRect(x, y, bar, bh, bar / 2); else g.rect(x, y, bar, bh);
            g.fill();
        }
    }

    // One clip at a time across the whole Studio.
    const Player = {
        audio: null, url: null, owner: null,
        onChange: new Set(),   // fn(owner) when a clip starts or stops
        onTick: new Set(),     // fn(owner) every frame while it plays (progress)
        async play(source, owner) {
            this.stop();
            ctx();
            const blob = source instanceof Blob ? source : await (async () => {
                const r = await fetch(source, { headers: { 'X-Jasmine-Studio': '1' } });
                if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || 'Could not load audio');
                return r.blob();
            })();
            this.url = URL.createObjectURL(blob);
            this.audio = new Audio(this.url);
            this.owner = owner;
            this.audio.onended = () => this.stop();
            await this.audio.play();
            this.emit();
            const tick = () => {
                if (!this.audio || this.owner !== owner) return;
                for (const fn of this.onTick) fn(owner);
                requestAnimationFrame(tick);
            };
            requestAnimationFrame(tick);
        },
        stop() {
            if (this.audio) { this.audio.pause(); this.audio.onended = null; }
            if (this.url) URL.revokeObjectURL(this.url);
            const was = this.owner;
            this.audio = this.url = this.owner = null;
            if (was) this.emit(was);
        },
        progress(owner) {
            if (!this.audio || this.owner !== owner || !this.audio.duration) return 0;
            return this.audio.currentTime / this.audio.duration;
        },
        isPlaying(owner) { return !!this.audio && this.owner === owner; },
        emit(owner = this.owner) { for (const fn of this.onChange) fn(owner); },
    };

    // Mic recorder. Voice cloning wants the raw voice, so browser noise suppression and AGC are off.
    class Recorder {
        async start() {
            this.stream = await navigator.mediaDevices.getUserMedia({
                audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
            });
            const c = ctx();
            this.analyser = c.createAnalyser();
            this.analyser.fftSize = 1024;
            this.source = c.createMediaStreamSource(this.stream);
            this.source.connect(this.analyser);
            this.buf = new Float32Array(this.analyser.fftSize);
            this.chunks = [];
            this.rec = new MediaRecorder(this.stream);
            this.rec.ondataavailable = e => e.data.size && this.chunks.push(e.data);
            this.rec.start(250);
            this.startedAt = performance.now();
        }
        get seconds() { return this.startedAt ? (performance.now() - this.startedAt) / 1000 : 0; }
        level() {
            if (!this.analyser) return 0;
            this.analyser.getFloatTimeDomainData(this.buf);
            let sum = 0;
            for (const v of this.buf) sum += v * v;
            return Math.min(1, Math.sqrt(sum / this.buf.length) * 4);
        }
        async stop() {
            const done = new Promise(res => { this.rec.onstop = res; });
            this.rec.stop();
            await done;
            this.release();
            return decode(new Blob(this.chunks, { type: this.rec.mimeType || 'audio/webm' }));
        }
        release() {
            try { this.source && this.source.disconnect(); } catch (e) { /* already gone */ }
            if (this.stream) this.stream.getTracks().forEach(t => t.stop());
            this.analyser = this.source = this.stream = null;
            this.startedAt = 0;
        }
    }

    return { RATE, decode, toWav, peaks, drawWave, Player, Recorder };
})();
