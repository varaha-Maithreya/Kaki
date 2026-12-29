package com.kaki.agent.audio

import android.util.Log
import com.k2fsa.sherpa.onnx.OfflineTts
import com.k2fsa.sherpa.onnx.OfflineTtsConfig
import com.k2fsa.sherpa.onnx.OfflineTtsKokoroModelConfig
import com.k2fsa.sherpa.onnx.OfflineTtsModelConfig
import com.kaki.agent.PcmAudioPlayer
import com.kaki.agent.cognition.KokoroProsody
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/**
 * On-device Kokoro-82M INT8 TTS engine powered by `sherpa-onnx` v1.13.8 (with built-in espeak-ng G2P).
 * Streams clauses into [PcmAudioPlayer] with instant generation-gated cancellation.
 */
class KokoroTtsEngine(
    paths: SherpaModelPaths,
    private val audioPlayer: PcmAudioPlayer,
) {
    private data class SynthTask(
        val text: String,
        val prosody: KokoroProsody,
        val generation: Int,
        val isFinal: Boolean,
        val onError: ((String) -> Unit)? = null,
    )

    private val queue = LinkedBlockingQueue<SynthTask>()
    private val generation = AtomicInteger(0)
    private val released = AtomicBoolean(false)
    private val synthesizing = AtomicBoolean(false)
    @Volatile
    private var totalClausesInTurn = 0
    @Volatile
    private var finishedClausesInTurn = 0
    @Volatile
    var lastSynthesisMs: Long = 0L
        private set
    @Volatile
    var lastError: String = ""
        private set

    val isCustomModel: Boolean = paths.isCustomKokoro
    val numSpeakers: Int
    val sampleRate: Int
    val isBusy: Boolean
        get() = synthesizing.get() || queue.isNotEmpty()

    private val tts: OfflineTts

    private val worker = Thread({ loop() }, "KakiKokoroTts").apply {
        isDaemon = true
        start()
    }

    init {
        val kokoroCfg = OfflineTtsKokoroModelConfig().apply {
            model = paths.kokoroModel
            voices = paths.kokoroVoices
            tokens = paths.kokoroTokens
            dataDir = paths.kokoroDataDir
            lang = "en"
        }
        val modelCfg = OfflineTtsModelConfig().apply {
            kokoro = kokoroCfg
            numThreads = 4
            debug = false
            provider = "cpu"
        }
        val config = OfflineTtsConfig().apply {
            model = modelCfg
            maxNumSentences = 1
        }
        tts = OfflineTts(assetManager = null, config = config)
        numSpeakers = tts.numSpeakers().coerceAtLeast(1)
        sampleRate = tts.sampleRate().coerceAtLeast(24000)
        Log.i(TAG, "Kokoro initialized: sr=$sampleRate speakers=$numSpeakers custom=$isCustomModel")
    }

    fun startNewTurn(): Int {
        val gen = generation.incrementAndGet()
        queue.clear()
        totalClausesInTurn = 0
        finishedClausesInTurn = 0
        lastError = ""
        return gen
    }

    fun enqueueClause(
        text: String,
        prosody: KokoroProsody,
        turnGen: Int,
        onError: ((String) -> Unit)? = null,
    ) {
        val clean = cleanForSpeech(text)
        if (clean.isEmpty() || released.get() || turnGen != generation.get()) return
        totalClausesInTurn++
        queue.offer(SynthTask(clean, prosody, turnGen, isFinal = false, onError = onError))
    }

    fun finishTurn(turnGen: Int) {
        if (released.get() || turnGen != generation.get()) return
        queue.offer(SynthTask("", KokoroProsody(1.0f, 0, "calm"), turnGen, isFinal = true))
    }

    fun speakTestPhrase(prosody: KokoroProsody, onError: ((String) -> Unit)? = null) {
        val gen = startNewTurn()
        enqueueClause(
            "Hey! On-device Kokoro speech synthesis is working locally on your phone.",
            prosody,
            gen,
            onError,
        )
        finishTurn(gen)
    }

    fun cancel() {
        generation.incrementAndGet()
        queue.clear()
        totalClausesInTurn = 0
        finishedClausesInTurn = 0
        audioPlayer.stop()
    }

    fun playbackProgressRatio(): Float {
        val total = totalClausesInTurn
        if (total <= 0) return 1.0f
        return (finishedClausesInTurn.toFloat() / total.toFloat()).coerceIn(0f, 1f)
    }

    fun release() {
        if (released.compareAndSet(false, true)) {
            cancel()
            worker.interrupt()
            try {
                tts.release()
            } catch (_: Exception) {
            }
        }
    }

    private fun loop() {
        while (!released.get()) {
            val task = try {
                queue.take()
            } catch (_: InterruptedException) {
                if (released.get()) break else continue
            }
            if (task.generation != generation.get()) continue
            if (task.isFinal) {
                audioPlayer.markStreamDone()
                continue
            }
            try {
                synthesizing.set(true)
                val t0 = System.currentTimeMillis()
                val sid = task.prosody.speakerId.coerceIn(0, numSpeakers - 1)
                val speed = task.prosody.speed.coerceIn(0.8f, 1.25f)
                val audio = tts.generate(task.text, sid, speed)
                if (task.generation != generation.get()) continue
                val samples = audio.samples
                lastSynthesisMs = System.currentTimeMillis() - t0
                if (samples.isNotEmpty()) {
                    val pcm = floatToPcm16Le(samples)
                    audioPlayer.enqueue(pcm, audio.sampleRate)
                    Log.i(TAG, "Synthesized ${samples.size} samples in ${lastSynthesisMs}ms (sr=${audio.sampleRate}, sid=$sid)")
                } else {
                    val msg = "Kokoro returned 0 samples"
                    lastError = msg
                    Log.e(TAG, msg)
                    task.onError?.invoke(msg)
                }
                finishedClausesInTurn++
            } catch (e: Throwable) {
                val msg = "Kokoro synth failed: ${e.message ?: e::class.java.simpleName}"
                lastError = msg
                Log.e(TAG, msg, e)
                task.onError?.invoke(msg)
            } finally {
                synthesizing.set(false)
            }
        }
    }

    private fun floatToPcm16Le(samples: FloatArray): ByteArray {
        val out = ByteArray(samples.size * 2)
        for (i in samples.indices) {
            val s = (samples[i].coerceIn(-1f, 1f) * 32767f).toInt()
            out[i * 2] = (s and 0xFF).toByte()
            out[i * 2 + 1] = ((s shr 8) and 0xFF).toByte()
        }
        return out
    }

    private fun cleanForSpeech(text: String): String {
        return text
            .replace(Regex("[*_`#~]+"), "")
            .replace(Regex("\\s+"), " ")
            .trim()
    }

    companion object {
        private const val TAG = "KakiKokoro"
    }
}
