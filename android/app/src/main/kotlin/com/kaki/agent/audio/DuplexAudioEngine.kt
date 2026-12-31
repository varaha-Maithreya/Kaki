package com.kaki.agent.audio

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.media.audiofx.AcousticEchoCanceler
import android.media.audiofx.NoiseSuppressor
import android.os.Handler
import android.os.Looper
import android.util.Log
import com.k2fsa.sherpa.onnx.FeatureConfig
import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.OfflineTransducerModelConfig
import com.k2fsa.sherpa.onnx.SileroVadModelConfig
import com.k2fsa.sherpa.onnx.Vad
import com.k2fsa.sherpa.onnx.VadModelConfig
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.sqrt

/**
 * Real on-device duplex audio pipeline for Samsung Galaxy S25:
 * - `AudioSource.MIC` (or `VOICE_COMMUNICATION` + hardware AEC/NS when barge-in is enabled)
 * - `sherpa-onnx` **Silero VAD** (`acceptWaveform` + `isSpeechDetected` with native hysteresis)
 * - `sherpa-onnx` **Parakeet-TDT-110M-EN INT8** end-of-turn English transcription
 * - [EndOfTurnDetector.MAX_SPEECH_MS] cap + 1100 ms / RMS-keepalive pause gating + live barge-in detection
 */
class DuplexAudioEngine(paths: SherpaModelPaths) {

    interface Callbacks {
        fun onLevel(level: Float)
        fun onPartial(text: String)
        fun onBargeIn()
        fun onFinalTurn(text: String, bargedIn: Boolean, pauseBeforeSpeakMs: Long)
        fun onError(message: String)
    }

    companion object {
        private const val TAG = "KakiDuplex"
        const val SAMPLE_RATE = 16000
        private const val FRAME_SAMPLES = 512 // 32 ms @ 16 kHz (Silero v4/v5 window)
        private const val VAD_THRESHOLD = 0.35f
        private const val SILENCE_HYSTERESIS_S = 0.35f
        private const val BARGE_IN_TRIGGER_MS = 192L
        private const val SPEECH_START_MIN_MS = 0L // Native Silero minSpeechDuration gates onset
        private const val PRE_ROLL_FRAMES = 20 // ~640 ms pre-roll so word onsets are never clipped
        private const val END_OF_TURN_SILENCE_MS = 1100L
        private const val VOICE_ENERGY_KEEPALIVE_RMS = 0.025f
        private const val MAX_UTTERANCE_SAMPLES = (SAMPLE_RATE * (EndOfTurnDetector.MAX_SPEECH_MS / 1000L)).toInt()
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private val running = AtomicBoolean(false)
    private val released = AtomicBoolean(false)
    private val manualFinalize = AtomicBoolean(false)
    private var workerThread: Thread? = null

    private val vad: Vad
    private val recognizerLock = Any()
    private val recognizer: OfflineRecognizer

    val isActive: Boolean
        get() = running.get()

    init {
        val silero = SileroVadModelConfig().apply {
            model = paths.vadModel
            threshold = VAD_THRESHOLD
            minSilenceDuration = SILENCE_HYSTERESIS_S
            minSpeechDuration = 0.16f
            windowSize = FRAME_SAMPLES
            maxSpeechDuration = 20f
        }
        val vadCfg = VadModelConfig().apply {
            sileroVadModelConfig = silero
            sampleRate = SAMPLE_RATE
            numThreads = 1
            provider = "cpu"
            debug = false
        }
        vad = Vad(assetManager = null, config = vadCfg)

        val transducer = OfflineTransducerModelConfig().apply {
            encoder = paths.asrEncoder
            decoder = paths.asrDecoder
            joiner = paths.asrJoiner
        }
        val offlineModel = OfflineModelConfig().apply {
            this.transducer = transducer
            modelType = "nemo_transducer"
            tokens = paths.asrTokens
            numThreads = 4
            debug = false
            provider = "cpu"
        }
        val featCfg = FeatureConfig().apply {
            sampleRate = SAMPLE_RATE
            featureDim = 80
        }
        val recCfg = OfflineRecognizerConfig().apply {
            featConfig = featCfg
            modelConfig = offlineModel
            decodingMethod = "greedy_search"
        }
        recognizer = OfflineRecognizer(assetManager = null, config = recCfg)
    }

    @SuppressLint("MissingPermission")
    fun startListening(
        isAssistantSpeaking: () -> Boolean,
        bargeInEnabled: () -> Boolean,
        callbacks: Callbacks,
    ) {
        stop()
        if (released.get()) return
        manualFinalize.set(false)

        val minBuf = AudioRecord.getMinBufferSize(
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
        )
        if (minBuf <= 0) {
            mainHandler.post { callbacks.onError("AudioRecord unavailable") }
            return
        }
        val useAec = bargeInEnabled()
        val source = if (useAec) {
            MediaRecorder.AudioSource.VOICE_COMMUNICATION
        } else {
            MediaRecorder.AudioSource.MIC
        }
        val bufBytes = (minBuf * 2).coerceAtLeast(FRAME_SAMPLES * 2 * 4)
        val record = try {
            AudioRecord(
                source,
                SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
                bufBytes,
            )
        } catch (e: Exception) {
            mainHandler.post { callbacks.onError(e.message ?: "Mic open failed") }
            return
        }

        if (record.state != AudioRecord.STATE_INITIALIZED) {
            try {
                record.release()
            } catch (_: Exception) {
            }
            mainHandler.post { callbacks.onError("Mic init failed") }
            return
        }

        var aec: AcousticEchoCanceler? = null
        var ns: NoiseSuppressor? = null
        if (useAec) {
            try {
                if (AcousticEchoCanceler.isAvailable()) {
                    aec = AcousticEchoCanceler.create(record.audioSessionId)?.apply { enabled = true }
                }
                if (NoiseSuppressor.isAvailable()) {
                    ns = NoiseSuppressor.create(record.audioSessionId)?.apply { enabled = true }
                }
            } catch (_: Exception) {
            }
        }

        try {
            record.startRecording()
        } catch (e: Exception) {
            try {
                aec?.release()
                ns?.release()
                record.release()
            } catch (_: Exception) {
            }
            mainHandler.post { callbacks.onError(e.message ?: "Mic start failed") }
            return
        }

        running.set(true)
        Log.i(TAG, "Mic opened: source=$source useAec=$useAec bufBytes=$bufBytes aec=${aec != null} ns=${ns != null}")
        workerThread = Thread({
            val shortBuf = ShortArray(FRAME_SAMPLES)
            val floatBuf = FloatArray(FRAME_SAMPLES)
            val ringPreRoll = ArrayDeque<FloatArray>() // keep ~640ms before VAD trigger
            val utteranceChunks = ArrayList<FloatArray>()
            var utteranceSamples = 0
            vad.reset()

            var inSpeech = false
            var prevIsVoice = false
            var speechStartMs = 0L
            var lastVoiceMs = 0L
            var consecVoiceMs = 0L
            var bargedIn = false
            var lastLevelPostMs = 0L
            var lastDiagLogMs = 0L
            val listenStartMs = System.currentTimeMillis()
            var pauseBeforeSpeakMs = 0L

            try {
                while (running.get() && !released.get()) {
                    val n = record.read(shortBuf, 0, FRAME_SAMPLES)
                    if (n <= 0) {
                        if (n < 0) {
                            Log.w(TAG, "AudioRecord.read returned $n; exiting loop")
                            break
                        }
                        continue
                    }

                    var sumSq = 0.0
                    for (i in 0 until n) {
                        val f = shortBuf[i] / 32768f
                        floatBuf[i] = f
                        sumSq += (f * f).toDouble()
                    }
                    val rms = sqrt(sumSq / n).toFloat()
                    val now = System.currentTimeMillis()
                    if (now - lastLevelPostMs >= 48L) {
                        lastLevelPostMs = now
                        val lvl = (rms * 7.5f).coerceIn(0f, 1f)
                        mainHandler.post {
                            if (running.get()) callbacks.onLevel(lvl)
                        }
                    }

                    val frameMs = (n * 1000L) / SAMPLE_RATE
                    val chunk = if (n == FRAME_SAMPLES) floatBuf else floatBuf.copyOf(n)
                    // Use acceptWaveform + isSpeechDetected so both Silero v4 and v5 (512+64 overlap)
                    // and native hysteresis (neg_threshold = threshold - 0.15f) work reliably.
                    vad.acceptWaveform(chunk)
                    while (!vad.empty()) {
                        vad.pop()
                    }
                    val isVoice = vad.isSpeechDetected()

                    if (now - lastDiagLogMs >= 1000L) {
                        lastDiagLogMs = now
                        Log.d(TAG, "rms=%.4f vad=$isVoice inSpeech=$inSpeech samples=$utteranceSamples".format(rms))
                    }

                    if (isVoice != prevIsVoice) {
                        Log.i(TAG, "VAD state -> $isVoice (rms=%.4f, inSpeech=$inSpeech)".format(rms))
                        prevIsVoice = isVoice
                    }

                    val speakingNow = isAssistantSpeaking()
                    if (speakingNow && !bargeInEnabled()) {
                        consecVoiceMs = 0L
                        continue
                    }

                    if (isVoice) {
                        consecVoiceMs += frameMs
                        lastVoiceMs = now
                        if (!inSpeech) {
                            if (speakingNow && consecVoiceMs >= BARGE_IN_TRIGGER_MS) {
                                bargedIn = true
                                inSpeech = true
                                speechStartMs = now
                                pauseBeforeSpeakMs = 0L
                                Log.i(TAG, "Barge-in triggered (consecMs=$consecVoiceMs rms=%.4f)".format(rms))
                                mainHandler.post {
                                    callbacks.onBargeIn()
                                    if (running.get()) callbacks.onPartial("Hearing speech...")
                                }
                                while (ringPreRoll.isNotEmpty()) {
                                    val pre = ringPreRoll.removeFirst()
                                    utteranceChunks.add(pre)
                                    utteranceSamples += pre.size
                                }
                            } else if (!speakingNow && consecVoiceMs >= SPEECH_START_MIN_MS) {
                                inSpeech = true
                                speechStartMs = now
                                pauseBeforeSpeakMs = (now - listenStartMs).coerceAtLeast(0L)
                                Log.i(TAG, "Speech start (pauseBeforeSpeakMs=$pauseBeforeSpeakMs preRoll=${ringPreRoll.size})")
                                mainHandler.post {
                                    if (running.get()) callbacks.onPartial("Hearing speech...")
                                }
                                while (ringPreRoll.isNotEmpty()) {
                                    val pre = ringPreRoll.removeFirst()
                                    utteranceChunks.add(pre)
                                    utteranceSamples += pre.size
                                }
                            }
                        }
                    } else {
                        consecVoiceMs = 0L
                    }

                    if (inSpeech && rms >= VOICE_ENERGY_KEEPALIVE_RMS && (!speakingNow || bargeInEnabled())) {
                        lastVoiceMs = now
                    }

                    if (!inSpeech) {
                        ringPreRoll.addLast(chunk.copyOf())
                        while (ringPreRoll.size > PRE_ROLL_FRAMES) ringPreRoll.removeFirst()
                        if (manualFinalize.get()) break
                        continue
                    }

                    if (utteranceSamples + chunk.size <= MAX_UTTERANCE_SAMPLES) {
                        val copy = chunk.copyOf()
                        utteranceChunks.add(copy)
                        utteranceSamples += copy.size
                    }

                    val silenceMs = if (lastVoiceMs > 0L) (now - lastVoiceMs).coerceAtLeast(0L) else 0L
                    val speechDurMs = (now - speechStartMs).coerceAtLeast(0L)
                    if (manualFinalize.get() ||
                        utteranceSamples >= MAX_UTTERANCE_SAMPLES ||
                        (silenceMs >= END_OF_TURN_SILENCE_MS || speechDurMs >= EndOfTurnDetector.MAX_SPEECH_MS)
                    ) {
                        Log.i(TAG, "Finalizing turn (manual=${manualFinalize.get()} silenceMs=$silenceMs speechDurMs=$speechDurMs samples=$utteranceSamples)")
                        break
                    }
                }

                if (inSpeech && running.get() && utteranceSamples > 0) {
                    val allSamples = FloatArray(utteranceSamples)
                    var pos = 0
                    for (c in utteranceChunks) {
                        System.arraycopy(c, 0, allSamples, pos, c.size)
                        pos += c.size
                    }
                    val t0 = System.currentTimeMillis()
                    val finalText = transcribeBuffer(allSamples, SAMPLE_RATE)
                    val decodeMs = System.currentTimeMillis() - t0
                    Log.i(TAG, "ParakeetTDT final (${decodeMs}ms, ${allSamples.size} samples): \"$finalText\" (bargedIn=$bargedIn pauseMs=$pauseBeforeSpeakMs)")
                    mainHandler.post {
                        callbacks.onLevel(0f)
                        callbacks.onFinalTurn(finalText, bargedIn, pauseBeforeSpeakMs)
                    }
                } else {
                    Log.i(TAG, "Audio loop exited without finalized speech (inSpeech=$inSpeech running=${running.get()} samples=$utteranceSamples)")
                }
            } catch (e: Exception) {
                if (running.get()) {
                    Log.e(TAG, "Audio loop error: ${e.message}", e)
                    mainHandler.post { callbacks.onError(e.message ?: "Audio loop error") }
                }
            } finally {
                running.set(false)
                try {
                    vad.clear()
                } catch (_: Exception) {
                }
                try {
                    record.stop()
                } catch (_: Exception) {
                }
                try {
                    aec?.release()
                    ns?.release()
                    record.release()
                } catch (_: Exception) {
                }
                mainHandler.post { callbacks.onLevel(0f) }
            }
        }, "KakiDuplexAudio").apply {
            isDaemon = true
            start()
        }
    }

    fun transcribeBuffer(samples: FloatArray, sampleRate: Int = SAMPLE_RATE): String {
        if (released.get() || samples.isEmpty()) return ""
        val rate = if (sampleRate > 0) sampleRate else SAMPLE_RATE
        return synchronized(recognizerLock) {
            if (released.get()) return@synchronized ""
            val stream = recognizer.createStream()
            try {
                stream.acceptWaveform(samples, rate)
                recognizer.decode(stream)
                recognizer.getResult(stream).text.trim()
            } finally {
                try {
                    stream.release()
                } catch (_: Exception) {
                }
            }
        }
    }

    fun finishTurnEarly() {
        manualFinalize.set(true)
    }

    fun stop() {
        val t = workerThread
        workerThread = null
        running.set(false)
        manualFinalize.set(true)
        t?.interrupt()
        if (t != null && t !== Thread.currentThread()) {
            try {
                t.join(400L)
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
            }
        }
    }

    fun release() {
        if (released.compareAndSet(false, true)) {
            stop()
            try {
                vad.release()
            } catch (_: Exception) {
            }
            synchronized(recognizerLock) {
                try {
                    recognizer.release()
                } catch (_: Exception) {
                }
            }
        }
    }
}
