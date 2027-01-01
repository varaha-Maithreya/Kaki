package com.kaki.agent.audio

import android.util.Log
import com.k2fsa.sherpa.onnx.GenerationConfig
import com.k2fsa.sherpa.onnx.OfflineTts
import com.k2fsa.sherpa.onnx.OfflineTtsConfig
import com.k2fsa.sherpa.onnx.OfflineTtsModelConfig
import com.k2fsa.sherpa.onnx.OfflineTtsPocketModelConfig
import com.kaki.agent.PcmAudioPlayer
import com.kaki.agent.cognition.KokoroProsody
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.ceil

/**
 * On-device streaming Kyutai Pocket TTS FP32 engine powered by `sherpa-onnx` v1.13.8.
 * Clones voice timbre/cadence from the bundled Sesame CSM-1B `reference.wav` and
 * streams audio chunks directly into [PcmAudioPlayer] via `generateWithConfigAndCallback`
 * with instant generation-gated cancellation.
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
    private var emittedClausesInTurn = 0
    @Volatile
    private var turnSeed = 42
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

    private val refAudio: FloatArray
    private val refSampleRate: Int
    private val energeticRefAudio: FloatArray
    private val energeticRefSampleRate: Int
    private val diagWavFile: File
    private val tts: OfflineTts

    private val worker = Thread({ loop() }, "KakiPocketTts").apply {
        isDaemon = true
        start()
    }

    init {
        val refFile = File(paths.pocketReferenceWav)
        diagWavFile = File(refFile.parentFile, "last_tts_diag.wav")
        val (loadedSamples, loadedRate) = loadPcm16Wav(refFile)
        refAudio = loadedSamples
        refSampleRate = loadedRate

        val energeticFile = File(paths.pocketReferenceEnergeticWav)
        if (energeticFile.exists()) {
            val (engSamples, engRate) = loadPcm16Wav(energeticFile)
            energeticRefAudio = engSamples
            energeticRefSampleRate = engRate
        } else {
            energeticRefAudio = refAudio
            energeticRefSampleRate = refSampleRate
        }

        val pocketCfg = OfflineTtsPocketModelConfig().apply {
            lmFlow = paths.pocketLmFlow
            lmMain = paths.pocketLmMain
            encoder = paths.pocketEncoder
            decoder = paths.pocketDecoder
            textConditioner = paths.pocketTextConditioner
            vocabJson = paths.pocketVocabJson
            tokenScoresJson = paths.pocketTokenScoresJson
            voiceEmbeddingCacheCapacity = 8
        }
        val modelCfg = OfflineTtsModelConfig().apply {
            pocket = pocketCfg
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
        // Warm Pocket TTS voice embedding cache for both warm and energetic registers.
        try {
            val warmCfg = GenerationConfig().apply {
                this.speed = 1.0f
                this.silenceScale = 1.0f
                this.referenceAudio = refAudio
                this.referenceSampleRate = refSampleRate
                this.numSteps = 5
                this.extra = mapOf(
                    "chunk_size" to "25",
                    "temperature" to "0.55",
                    "seed" to "42",
                    "max_reference_audio_len" to MAX_REF_AUDIO_LEN,
                )
            }
            tts.generateWithConfig("Hello.", warmCfg)
            if (energeticRefAudio !== refAudio) {
                val engWarmCfg = GenerationConfig().apply {
                    this.speed = 1.0f
                    this.silenceScale = 1.0f
                    this.referenceAudio = energeticRefAudio
                    this.referenceSampleRate = energeticRefSampleRate
                    this.numSteps = 5
                    this.extra = mapOf(
                        "chunk_size" to "25",
                        "temperature" to "0.55",
                        "seed" to "42",
                        "max_reference_audio_len" to MAX_REF_AUDIO_LEN,
                    )
                }
                tts.generateWithConfig("... Hello.", engWarmCfg)
            }
        } catch (e: Throwable) {
            Log.w(TAG, "Voice cache warmup skipped: ${e.message ?: e::class.java.simpleName}")
        }
        Log.i(TAG, "Pocket TTS FP32 initialized: sr=$sampleRate refSr=$refSampleRate refSamples=${refAudio.size} energeticSamples=${energeticRefAudio.size} custom=$isCustomModel")
    }

    fun startNewTurn(): Int {
        val gen = generation.incrementAndGet()
        queue.clear()
        totalClausesInTurn = 0
        finishedClausesInTurn = 0
        emittedClausesInTurn = 0
        turnSeed = 42 + (gen and 0x7FFF)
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
            "Hey! On-device dual-register Jasmine voice synthesis is running locally on your phone.",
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
        emittedClausesInTurn = 0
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
                var firstChunkMs = -1L
                var chunkCount = 0
                var streamedSamples = 0
                val useEnergetic = shouldUseEnergeticVoice(task.prosody.registerLabel)
                val activeRefAudio = if (useEnergetic) energeticRefAudio else refAudio
                val activeRefSampleRate = if (useEnergetic) energeticRefSampleRate else refSampleRate
                val synthText = prepareTextForRegister(task.text, useEnergetic)
                val voiceLabel = if (useEnergetic) "energetic" else "warm"
                val speed = task.prosody.speed.coerceIn(0.8f, 1.25f)
                val wordCount = task.text.split(Regex("\\s+")).count { it.isNotEmpty() }
                val maxFrames = ceil((wordCount * 1.4 / 3.0 + 2.5) * 12.5).toInt().coerceIn(28, 250)
                val framesAfterEos = if (wordCount <= 4) 5 else 3
                val genCfg = GenerationConfig().apply {
                    this.speed = speed
                    this.silenceScale = 1.0f
                    this.referenceAudio = activeRefAudio
                    this.referenceSampleRate = activeRefSampleRate
                    this.numSteps = 5
                    this.extra = mapOf(
                        "chunk_size" to "25",
                        "temperature" to "0.55",
                        "seed" to turnSeed.toString(),
                        "max_reference_audio_len" to MAX_REF_AUDIO_LEN,
                        "max_frames" to maxFrames.toString(),
                        "frames_after_eos" to framesAfterEos.toString(),
                    )
                }

                // Insert a natural breath gap between consecutive clauses in the same turn.
                val needsInterClausePause = emittedClausesInTurn > 0
                var insertedInterClausePause = false
                fun maybeInsertInterClausePause() {
                    if (needsInterClausePause && !insertedInterClausePause) {
                        insertedInterClausePause = true
                        val silenceSamples = (sampleRate * INTER_CLAUSE_PAUSE_MS) / 1000
                        audioPlayer.enqueue(ByteArray(silenceSamples * 2), sampleRate)
                    }
                }

                // Use explicit anonymous Function1 (not invokedynamic lambda) so sherpa-onnx JNI
                // finds concrete invoke([F)Ljava/lang/Integer; under Kotlin 2.3 / D8.
                val diagPcm = java.io.ByteArrayOutputStream()
                val streamCallback = object : Function1<FloatArray, Int> {
                    override fun invoke(chunk: FloatArray): Int {
                        if (task.generation != generation.get() || released.get()) {
                            return 0
                        }
                        if (chunk.isNotEmpty()) {
                            if (firstChunkMs < 0L) {
                                firstChunkMs = System.currentTimeMillis() - t0
                            }
                            maybeInsertInterClausePause()
                            chunkCount++
                            streamedSamples += chunk.size
                            // Copy/convert immediately before returning; native buffer is freed right after callback.
                            val pcm = floatToPcm16Le(chunk)
                            diagPcm.write(pcm)
                            audioPlayer.enqueue(pcm, sampleRate)
                        }
                        return 1
                    }
                }
                val audio = tts.generateWithConfigAndCallback(synthText, genCfg, streamCallback)
                if (task.generation != generation.get()) continue
                lastSynthesisMs = System.currentTimeMillis() - t0
                if (streamedSamples > 0) {
                    emittedClausesInTurn++
                    writeDiagWav(diagPcm.toByteArray(), sampleRate)
                    Log.i(TAG, "Streamed $streamedSamples samples ($chunkCount chunks) firstChunk=${firstChunkMs}ms total=${lastSynthesisMs}ms sr=$sampleRate seed=$turnSeed reg=${task.prosody.registerLabel} voice=$voiceLabel")
                } else if (audio.samples.isNotEmpty()) {
                    maybeInsertInterClausePause()
                    emittedClausesInTurn++
                    val pcm = floatToPcm16Le(audio.samples)
                    writeDiagWav(pcm, audio.sampleRate)
                    audioPlayer.enqueue(pcm, audio.sampleRate)
                    Log.i(TAG, "Synthesized ${audio.samples.size} samples in ${lastSynthesisMs}ms (sr=${audio.sampleRate} seed=$turnSeed reg=${task.prosody.registerLabel} voice=$voiceLabel)")
                } else {
                    val msg = "Pocket TTS returned 0 samples"
                    lastError = msg
                    Log.e(TAG, msg)
                    task.onError?.invoke(msg)
                }
                finishedClausesInTurn++
            } catch (e: Throwable) {
                val msg = "Pocket TTS synth failed: ${e.message ?: e::class.java.simpleName}"
                lastError = msg
                Log.e(TAG, msg, e)
                task.onError?.invoke(msg)
            } finally {
                synthesizing.set(false)
            }
        }
    }

    private fun loadPcm16Wav(file: File): Pair<FloatArray, Int> {
        val bytes = file.readBytes()
        require(bytes.size >= 44) { "Reference WAV too small: ${file.absolutePath}" }
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        val riff = String(bytes, 0, 4, Charsets.US_ASCII)
        val wave = String(bytes, 8, 4, Charsets.US_ASCII)
        require(riff == "RIFF" && wave == "WAVE") { "Invalid WAV header: ${file.absolutePath}" }

        var offset = 12
        var channels = 1
        var sr = 24000
        var bitsPerSample = 16
        var dataOffset = -1
        var dataSize = 0
        while (offset + 8 <= bytes.size) {
            val chunkId = String(bytes, offset, 4, Charsets.US_ASCII)
            val chunkSize = buf.getInt(offset + 4)
            val payload = offset + 8
            if (chunkId == "fmt " && payload + 16 <= bytes.size) {
                channels = buf.getShort(payload + 2).toInt().coerceAtLeast(1)
                sr = buf.getInt(payload + 4)
                bitsPerSample = buf.getShort(payload + 14).toInt()
            } else if (chunkId == "data") {
                dataOffset = payload
                dataSize = chunkSize.coerceAtMost(bytes.size - payload).coerceAtLeast(0)
                break
            }
            offset = payload + chunkSize + (chunkSize and 1)
        }
        require(dataOffset >= 0 && dataSize > 0 && bitsPerSample == 16) {
            "Reference WAV must be 16-bit PCM: ${file.absolutePath} (bits=$bitsPerSample)"
        }
        val frameSize = channels * 2
        val numFrames = dataSize / frameSize
        val out = FloatArray(numFrames)
        for (i in 0 until numFrames) {
            val pos = dataOffset + i * frameSize
            var sum = 0f
            for (c in 0 until channels) {
                sum += buf.getShort(pos + c * 2).toFloat() / 32768f
            }
            out[i] = (sum / channels).coerceIn(-1f, 1f)
        }
        return out to sr
    }

    private fun writeDiagWav(pcm16Le: ByteArray, sr: Int) {
        try {
            val dataLen = pcm16Le.size
            val hdr = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
            hdr.put("RIFF".toByteArray(Charsets.US_ASCII))
            hdr.putInt(36 + dataLen)
            hdr.put("WAVE".toByteArray(Charsets.US_ASCII))
            hdr.put("fmt ".toByteArray(Charsets.US_ASCII))
            hdr.putInt(16)
            hdr.putShort(1) // PCM
            hdr.putShort(1) // mono
            hdr.putInt(sr)
            hdr.putInt(sr * 2)
            hdr.putShort(2)
            hdr.putShort(16)
            hdr.put("data".toByteArray(Charsets.US_ASCII))
            hdr.putInt(dataLen)
            diagWavFile.outputStream().use { out ->
                out.write(hdr.array())
                out.write(pcm16Le)
            }
        } catch (_: Exception) {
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
        var s = text
            .replace(Regex("[*_`#~]+"), "")
            .replace(Regex("\\s+"), " ")
            .trim()
        if (s.isEmpty()) return s

        // Capitalize first alphabetic character (prevents dropped leading word in Pocket TTS).
        val firstAlphaIdx = s.indexOfFirst { it.isLetter() }
        if (firstAlphaIdx >= 0 && s[firstAlphaIdx].isLowerCase()) {
            val chars = s.toCharArray()
            chars[firstAlphaIdx] = chars[firstAlphaIdx].uppercaseChar()
            s = String(chars)
        }

        // Convert trailing weak punctuation to period and ensure terminal punctuation.
        val last = s.last()
        if (last == ',' || last == ';' || last == ':') {
            s = s.dropLast(1).trimEnd() + "."
        } else if (last != '.' && last != '?' && last != '!') {
            val hasQuotedEnd = (last == '"' || last == '\'' || last == ')' || last == '”' || last == '’') &&
                s.length >= 2 && (s[s.length - 2] == '.' || s[s.length - 2] == '?' || s[s.length - 2] == '!')
            if (!hasQuotedEnd) {
                s = "$s."
            }
        }
        return s
    }

    companion object {
        private const val TAG = "KakiPocketTts"
        private const val INTER_CLAUSE_PAUSE_MS = 220
        private const val MAX_REF_AUDIO_LEN = "10.5"
        private val INTERNAL_SENTENCE_BREAK = Regex("(?<!\\.)([.!?])\\s+(?!\\.\\.\\.)")

        fun shouldUseEnergeticVoice(registerLabel: String): Boolean =
            !registerLabel.equals("repair", ignoreCase = true) &&
                !registerLabel.equals("grounded", ignoreCase = true)

        fun prepareTextForRegister(text: String, useEnergetic: Boolean): String {
            if (!useEnergetic || text.isBlank()) return text
            val trimmed = text.trim()
            val withLead = if (trimmed.startsWith("...")) trimmed else "... $trimmed"
            return INTERNAL_SENTENCE_BREAK.replace(withLead, "$1 ... ")
        }
    }
}
