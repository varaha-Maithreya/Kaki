package com.kaki.agent.audio

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.media.audiofx.AcousticEchoCanceler
import android.media.audiofx.NoiseSuppressor
import android.os.Handler
import android.os.Looper
import com.k2fsa.sherpa.onnx.EndpointConfig
import com.k2fsa.sherpa.onnx.FeatureConfig
import com.k2fsa.sherpa.onnx.OnlineModelConfig
import com.k2fsa.sherpa.onnx.OnlineRecognizer
import com.k2fsa.sherpa.onnx.OnlineRecognizerConfig
import com.k2fsa.sherpa.onnx.OnlineTransducerModelConfig
import com.k2fsa.sherpa.onnx.SileroVadModelConfig
import com.k2fsa.sherpa.onnx.Vad
import com.k2fsa.sherpa.onnx.VadModelConfig
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.sqrt

/**
 * Real on-device duplex audio pipeline for Samsung Galaxy S25:
 * - `AudioSource.VOICE_COMMUNICATION` + hardware [AcousticEchoCanceler] + [NoiseSuppressor]
 * - `sherpa-onnx` **Silero VAD v5** (frame-level speech probability)
 * - `sherpa-onnx` **Streaming Zipformer-20M INT8** live partial transcription
 * - [EndOfTurnDetector] semantic/syntactic pause holding (never hard-chops thoughts)
 * - Live barge-in detection during Kokoro playback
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
        const val SAMPLE_RATE = 16000
        private const val FRAME_SAMPLES = 512 // 32 ms @ 16 kHz (Silero v5 window)
        private const val VAD_THRESHOLD = 0.50f
        private const val BARGE_IN_TRIGGER_MS = 192L
        private const val SPEECH_START_MIN_MS = 128L
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private val running = AtomicBoolean(false)
    private val released = AtomicBoolean(false)
    private val manualFinalize = AtomicBoolean(false)
    private var workerThread: Thread? = null

    private val vad: Vad
    private val recognizer: OnlineRecognizer

    val isActive: Boolean
        get() = running.get()

    init {
        val silero = SileroVadModelConfig().apply {
            model = paths.vadModel
            threshold = VAD_THRESHOLD
            minSilenceDuration = 0.5f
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

        val transducer = OnlineTransducerModelConfig().apply {
            encoder = paths.asrEncoder
            decoder = paths.asrDecoder
            joiner = paths.asrJoiner
        }
        val onlineModel = OnlineModelConfig().apply {
            this.transducer = transducer
            tokens = paths.asrTokens
            numThreads = 2
            debug = false
            provider = "cpu"
            modelType = "zipformer"
        }
        val featCfg = FeatureConfig().apply {
            sampleRate = SAMPLE_RATE
            featureDim = 80
        }
        val recCfg = OnlineRecognizerConfig().apply {
            featConfig = featCfg
            modelConfig = onlineModel
            endpointConfig = EndpointConfig()
            enableEndpoint = false // Controlled by our EndOfTurnDetector
            decodingMethod = "greedy_search"
            maxActivePaths = 4
        }
        recognizer = OnlineRecognizer(assetManager = null, config = recCfg)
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
            MediaRecorder.AudioSource.VOICE_RECOGNITION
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
        workerThread = Thread({
            val shortBuf = ShortArray(FRAME_SAMPLES)
            val floatBuf = FloatArray(FRAME_SAMPLES)
            val ringPreRoll = ArrayDeque<FloatArray>() // keep ~256ms before VAD trigger
            val stream = recognizer.createStream("")
            vad.reset()

            var inSpeech = false
            var speechStartMs = 0L
            var lastVoiceMs = 0L
            var consecVoiceMs = 0L
            var bargedIn = false
            var lastPartial = ""
            var lastLevelPostMs = 0L
            val listenStartMs = System.currentTimeMillis()
            var pauseBeforeSpeakMs = 0L

            try {
                while (running.get() && !released.get()) {
                    val n = record.read(shortBuf, 0, FRAME_SAMPLES)
                    if (n <= 0) {
                        if (n < 0) break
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
                    val prob = if (n == FRAME_SAMPLES) vad.compute(chunk) else 0f
                    val isVoice = prob >= VAD_THRESHOLD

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
                                mainHandler.post { callbacks.onBargeIn() }
                                while (ringPreRoll.isNotEmpty()) {
                                    stream.acceptWaveform(ringPreRoll.removeFirst(), SAMPLE_RATE)
                                }
                            } else if (!speakingNow && consecVoiceMs >= SPEECH_START_MIN_MS) {
                                inSpeech = true
                                speechStartMs = now
                                pauseBeforeSpeakMs = (now - listenStartMs).coerceAtLeast(0L)
                                while (ringPreRoll.isNotEmpty()) {
                                    stream.acceptWaveform(ringPreRoll.removeFirst(), SAMPLE_RATE)
                                }
                            }
                        }
                    } else {
                        consecVoiceMs = 0L
                    }

                    if (!inSpeech) {
                        ringPreRoll.addLast(chunk.copyOf())
                        while (ringPreRoll.size > 8) ringPreRoll.removeFirst()
                        if (manualFinalize.get()) break
                        continue
                    }

                    stream.acceptWaveform(chunk, SAMPLE_RATE)
                    while (recognizer.isReady(stream)) {
                        recognizer.decode(stream)
                    }
                    val partial = recognizer.getResult(stream).text.trim()
                    if (partial.isNotEmpty() && partial != lastPartial) {
                        lastPartial = partial
                        mainHandler.post {
                            if (running.get()) callbacks.onPartial(partial)
                        }
                    }

                    val silenceMs = if (lastVoiceMs > 0L) (now - lastVoiceMs).coerceAtLeast(0L) else 0L
                    val speechDurMs = (now - speechStartMs).coerceAtLeast(0L)
                    if (manualFinalize.get() ||
                        EndOfTurnDetector.shouldFinalizeTurn(lastPartial, silenceMs, speechDurMs)
                    ) {
                        break
                    }
                }

                if (inSpeech && running.get()) {
                    stream.inputFinished()
                    while (recognizer.isReady(stream)) {
                        recognizer.decode(stream)
                    }
                    val finalText = recognizer.getResult(stream).text.trim().ifEmpty { lastPartial }
                    mainHandler.post {
                        callbacks.onLevel(0f)
                        callbacks.onFinalTurn(finalText, bargedIn, pauseBeforeSpeakMs)
                    }
                }
            } catch (e: Exception) {
                if (running.get()) {
                    mainHandler.post { callbacks.onError(e.message ?: "Audio loop error") }
                }
            } finally {
                running.set(false)
                try {
                    vad.clear()
                    stream.release()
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

    fun finishTurnEarly() {
        manualFinalize.set(true)
    }

    fun stop() {
        running.set(false)
        manualFinalize.set(true)
        workerThread?.interrupt()
        workerThread = null
    }

    fun release() {
        if (released.compareAndSet(false, true)) {
            stop()
            try {
                vad.release()
            } catch (_: Exception) {
            }
            try {
                recognizer.release()
            } catch (_: Exception) {
            }
        }
    }
}
