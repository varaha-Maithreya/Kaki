const orb = document.getElementById('orb');
const statusText = document.getElementById('status-text');
const startBtn = document.getElementById('start-btn');
const transcriptText = document.getElementById('transcript-text');
const chatForm = document.getElementById('chat-form');
const chatInput = document.getElementById('chat-input');

const isMobile = /Android|iPhone|iPad|iPod/i.test(navigator.userAgent);

let isListening = false;
let agentIsSpeaking = false;
let currentAbortController = null;
let silenceTimer = null;
let restartTimer = null;
let currentTranscript = "";
let lastInterim = "";
let lastSpeakTime = 0;

// Stable per-tab conversation id so the server can keep history.
const sessionId = (crypto.randomUUID ? crypto.randomUUID() : String(Date.now()) + Math.random().toString(16).slice(2)).replace(/[^A-Za-z0-9_-]/g, '');

// Gapless PCM player: each streamed chunk is scheduled right after the previous one.
class PcmPlayer {
    constructor() {
        this.ctx = null;
        this.nextTime = 0;
        this.sources = new Set();
        this.underruns = 0;   // starvations this turn; each one grows the cushion
    }

    // Jitter buffer: TTS runs at ~1x realtime, so start with a short cushion and widen it
    // if playback catches up with generation.
    get lead() {
        return Math.min(0.9, 0.25 + 0.2 * this.underruns);
    }

    get isPlaying() {
        return this.sources.size > 0;
    }

    ensureContext() {
        if (!this.ctx) this.ctx = new (window.AudioContext || window.webkitAudioContext)();
        if (this.ctx.state === 'suspended') this.ctx.resume();
        return this.ctx;
    }

    unlock() {
        this.ensureContext(); // must be called from a user gesture
    }

    enqueue(base64Pcm, sampleRate) {
        const ctx = this.ensureContext();
        const bin = atob(base64Pcm);
        const n = bin.length >> 1;
        if (n === 0) return;
        const buffer = ctx.createBuffer(1, n, sampleRate);
        const ch = buffer.getChannelData(0);
        for (let i = 0; i < n; i++) {
            let v = bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8);
            if (v & 0x8000) v -= 0x10000;
            ch[i] = v / 32768;
        }
        const src = ctx.createBufferSource();
        src.buffer = buffer;
        src.connect(ctx.destination);
        let startAt = this.nextTime;
        if (startAt <= ctx.currentTime) {
            if (agentIsGenerating && this.nextTime > 0) this.underruns++;
            startAt = ctx.currentTime + this.lead;
        }
        src.start(startAt);
        this.nextTime = startAt + buffer.duration;
        this.sources.add(src);
        lastSpeakTime = Date.now();
        setOrbState('speaking', 'Speaking...');
        src.onended = () => {
            this.sources.delete(src);
            if (!this.isPlaying && !agentIsGenerating) {
                if (isListening) {
                    setOrbState('listening', 'Listening...');
                    if (isMobile) scheduleRecognitionRestart();
                } else {
                    setOrbState('idle', 'Tap mic or type below');
                }
            }
        };
    }

    stop() {
        for (const src of this.sources) {
            src.onended = null;
            try { src.stop(); } catch (e) {}
        }
        this.sources.clear();
        this.nextTime = 0;
        this.underruns = 0;
    }
}

const audioQueue = new PcmPlayer();
let agentIsGenerating = false;

// --- Web Audio API for VAD (Voice Activity Detection) ---
let audioContext;
let analyser;
let microphone;
const VAD_THRESHOLD = 25; // Increased threshold to avoid false positives

async function initVAD() {
    try {
        // Unlock audio elements to bypass browser autoplay policies
        audioQueue.unlock();

        // Request audio with echo cancellation to prevent the AI from interrupting itself
        const stream = await navigator.mediaDevices.getUserMedia({ 
            audio: { 
                echoCancellation: true, 
                noiseSuppression: true, 
                autoGainControl: true 
            }, 
            video: false 
        });
        audioContext = new (window.AudioContext || window.webkitAudioContext)();
        analyser = audioContext.createAnalyser();
        analyser.fftSize = 512;
        microphone = audioContext.createMediaStreamSource(stream);
        microphone.connect(analyser);
        checkVolumeLoop();
    } catch (e) {
        console.error("VAD initialization failed:", e);
    }
}

function checkVolumeLoop() {
    if (!isListening) {
        requestAnimationFrame(checkVolumeLoop);
        return;
    }

    const dataArray = new Uint8Array(analyser.frequencyBinCount);
    analyser.getByteTimeDomainData(dataArray);

    let sumSquares = 0;
    for (let i = 0; i < dataArray.length; i++) {
        let norm = (dataArray[i] / 128.0) - 1.0;
        sumSquares += norm * norm;
    }
    let rms = Math.sqrt(sumSquares / dataArray.length) * 100;

    // Interruption Logic (Wait at least 1 second after agent starts speaking to allow echo cancellation to kick in)
    const isSpeaking = audioQueue.isPlaying;
    if (rms > VAD_THRESHOLD && isSpeaking && (Date.now() - lastSpeakTime > 1000)) {
        console.log("BARGE-IN DETECTED! RMS:", rms);
        interruptAgent();
    }

    requestAnimationFrame(checkVolumeLoop);
}

// --- Speech Recognition ---
const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
let recognition = null;
let recognitionActive = false;

function stopListeningUI(message) {
    isListening = false;
    if (restartTimer) {
        clearTimeout(restartTimer);
        restartTimer = null;
    }
    if (silenceTimer) {
        clearTimeout(silenceTimer);
        silenceTimer = null;
    }
    startBtn.classList.remove('active');
    setOrbState('idle', message || 'Tap mic or type below');
}

function scheduleRecognitionRestart(delayMs = 250) {
    if (!recognition || !isListening || recognitionActive) return;
    if (isMobile && (agentIsGenerating || audioQueue.isPlaying)) return;
    if (restartTimer) clearTimeout(restartTimer);
    restartTimer = setTimeout(() => {
        restartTimer = null;
        if (!isListening || recognitionActive) return;
        if (isMobile && (agentIsGenerating || audioQueue.isPlaying)) return;
        try {
            recognition.start();
        } catch (e) {
            console.warn("SpeechRecognition restart skipped:", e);
        }
    }, delayMs);
}

if (SpeechRecognition) {
    recognition = new SpeechRecognition();
    recognition.continuous = !isMobile;
    recognition.interimResults = true;
    recognition.lang = 'en-US';

    recognition.onstart = () => {
        recognitionActive = true;
        isListening = true;
        startBtn.classList.add('active');
        if (!agentIsGenerating && !audioQueue.isPlaying) setOrbState('listening', 'Listening...');
    };

    recognition.onresult = (event) => {
        let interim = '';
        let final = '';

        for (let i = event.resultIndex; i < event.results.length; ++i) {
            if (event.results[i].isFinal) {
                final += event.results[i][0].transcript;
            } else {
                interim += event.results[i][0].transcript;
            }
        }

        if (final) {
            currentTranscript += " " + final;
        }
        lastInterim = interim;

        const textToShow = (currentTranscript + " " + interim).trim();
        if (textToShow) {
            showTranscript(textToShow);

            // Clear previous silence timer
            if (silenceTimer) clearTimeout(silenceTimer);

            // Trigger pipeline after 1.5s of absolute silence, even if the browser hasn't fired isFinal
            if (!agentIsGenerating && !audioQueue.isPlaying) {
                silenceTimer = setTimeout(() => {
                    const finalPayload = (currentTranscript + " " + lastInterim).trim();
                    if (finalPayload) {
                        currentTranscript = ""; // reset for next turn
                        lastInterim = "";
                        triggerPipeline(finalPayload);
                    }
                }, 1500);
            }
        }
    };

    recognition.onerror = (event) => {
        console.error("Speech recognition error", event.error);
        const err = event.error;
        if (err === 'not-allowed' || err === 'service-not-allowed') {
            stopListeningUI('Mic permission denied — allow mic or type below');
        } else if (err === 'audio-capture') {
            stopListeningUI('Microphone unavailable — type below instead');
        } else if (err === 'network') {
            setOrbState('idle', 'Speech recognition network error — try typing below');
        } else if (err !== 'no-speech' && err !== 'aborted') {
            setOrbState('idle', `Mic error (${err}) — try typing below`);
        }
    };

    recognition.onend = () => {
        recognitionActive = false;
        const pending = (currentTranscript + " " + lastInterim).trim();
        if (pending && !agentIsGenerating && !audioQueue.isPlaying) {
            if (silenceTimer) {
                clearTimeout(silenceTimer);
                silenceTimer = null;
            }
            currentTranscript = "";
            lastInterim = "";
            triggerPipeline(pending);
        }
        if (isListening) {
            if (isMobile && (agentIsGenerating || audioQueue.isPlaying)) {
                return; // will restart once reply finishes playing
            }
            scheduleRecognitionRestart(250);
        }
    };
}

startBtn.addEventListener('click', () => {
    audioQueue.unlock(); // must run from a user gesture

    if (!isMobile && !audioContext) initVAD();

    if (!recognition) {
        setOrbState('idle', "Voice input isn't supported in this browser — type below");
        if (chatInput) chatInput.focus();
        return;
    }

    if (isListening) {
        stopListeningUI('Tap mic or type below');
        try {
            recognition.stop();
        } catch (e) {}
    } else {
        isListening = true;
        startBtn.classList.add('active');
        setOrbState('listening', 'Listening...');
        try {
            recognition.start();
        } catch (e) {
            console.warn("SpeechRecognition start failed:", e);
            scheduleRecognitionRestart(250);
        }
    }
});

if (chatForm && chatInput) {
    chatForm.addEventListener('submit', (e) => {
        e.preventDefault();
        audioQueue.unlock();
        const text = chatInput.value.trim();
        if (!text) return;
        chatInput.value = '';
        showTranscript(text);
        triggerPipeline(text);
    });
}

function setOrbState(state, text) {
    orb.className = `orb ${state}`;
    statusText.innerText = text;
}

function showTranscript(text) {
    transcriptText.innerText = text;
    transcriptText.classList.remove('fade-out');
    // Fade out after 3 seconds of inactivity
    setTimeout(() => {
        if (transcriptText.innerText === text) transcriptText.classList.add('fade-out');
    }, 3000);
}

function interruptAgent() {
    agentIsGenerating = false;
    audioQueue.stop();
    
    // Abort pending API requests
    if (currentAbortController) {
        currentAbortController.abort();
        currentAbortController = null;
    }
    
    setOrbState('listening', 'Listening...');
    showTranscript("...");
}

async function triggerPipeline(text) {
    if (agentIsGenerating || audioQueue.isPlaying) return;
    agentIsGenerating = true;
    audioQueue.underruns = 0;
    if (!audioQueue.isPlaying) audioQueue.nextTime = 0;

    setOrbState('thinking', 'Thinking...');

    currentAbortController = new AbortController();
    const signal = currentAbortController.signal;
    let sawError = false;

    try {
        const response = await fetch('/api/stream_chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text: text, session_id: sessionId }),
            signal: signal
        });

        if (!response.ok) {
            let msg = `Server error (${response.status})`;
            try {
                const errBody = await response.json();
                if (errBody && errBody.detail) msg = String(errBody.detail);
            } catch (e) {}
            throw new Error(msg);
        }

        // Read SSE stream. Events are separated by a blank line and may be split across reads.
        const reader = response.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let buffer = "";
        let finished = false;

        while (!finished) {
            const { done, value } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });

            let sep;
            while ((sep = buffer.indexOf("\n\n")) !== -1) {
                const rawEvent = buffer.slice(0, sep);
                buffer = buffer.slice(sep + 2);
                const dataLine = rawEvent.split("\n").find(l => l.startsWith("data: "));
                if (!dataLine) continue;
                let ev;
                try {
                    ev = JSON.parse(dataLine.slice(6));
                } catch (e) {
                    console.error("Error parsing SSE JSON:", e);
                    continue;
                }
                if (ev.type === 'audio') {
                    audioQueue.enqueue(ev.pcm, ev.sample_rate);
                } else if (ev.type === 'text') {
                    showTranscript(ev.text);
                } else if (ev.type === 'error') {
                    sawError = true;
                    const msg = ev.message || 'Generation failed';
                    console.error("Server error:", msg);
                    setOrbState('idle', msg);
                    showTranscript(msg);
                    finished = true;
                } else if (ev.type === 'done') {
                    finished = true;
                }
            }
        }

        agentIsGenerating = false;
        if (!sawError && !audioQueue.isPlaying) {
            if (isListening) {
                setOrbState('listening', 'Listening...');
                if (isMobile) scheduleRecognitionRestart();
            } else {
                setOrbState('idle', 'Tap mic or type below');
            }
        }

    } catch (err) {
        if (err.name === 'AbortError') {
            console.log("Pipeline aborted due to interruption.");
        } else {
            console.error(err);
            agentIsGenerating = false;
            const msg = err && err.message ? err.message : 'Request failed';
            setOrbState('idle', msg);
            showTranscript(msg);
        }
    }
}
