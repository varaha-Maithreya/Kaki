package com.kaki.agent

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Handler
import android.os.Looper
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.sqrt

/**
 * Lightweight 16 kHz mono 16-bit PCM voice recorder with client-side RMS VAD.
 * Wraps captured speech in a standard 44-byte WAV container for /api/transcribe.
 */
class SmartVoiceRecorder {

    companion object {
        const val SAMPLE_RATE = 16000
        private const val SPEECH_RMS_THRESHOLD = 0.016f
        private const val MIN_SPEECH_MS = 160L
        private const val SILENCE_STOP_MS = 950L
        private const val NO_SPEECH_TIMEOUT_MS = 7000L
        private const val MAX_DURATION_MS = 15000L
        private const val MIN_MANUAL_BYTES = 3200
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private val recording = AtomicBoolean(false)
    private val stopRequested = AtomicBoolean(false)
    private val cancelled = AtomicBoolean(false)
    private var workerThread: Thread? = null

    val isRecording: Boolean
        get() = recording.get()

    @SuppressLint("MissingPermission")
    fun start(
        onLevel: (Float) -> Unit,
        onHearingSpeech: () -> Unit,
        onFinished: (ByteArray?) -> Unit,
        onInitFailed: () -> Unit,
    ) {
        cancel()
        stopRequested.set(false)
        cancelled.set(false)

        val minBuf = AudioRecord.getMinBufferSize(
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
        )
        if (minBuf <= 0) {
            mainHandler.post { onInitFailed() }
            return
        }
        val bufferSize = (minBuf * 2).coerceAtLeast(SAMPLE_RATE / 2)
        val audioRecord = try {
            AudioRecord(
                MediaRecorder.AudioSource.VOICE_RECOGNITION,
                SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
                bufferSize,
            )
        } catch (_: Exception) {
            mainHandler.post { onInitFailed() }
            return
        }

        if (audioRecord.state != AudioRecord.STATE_INITIALIZED) {
            try {
                audioRecord.release()
            } catch (_: Exception) {
            }
            mainHandler.post { onInitFailed() }
            return
        }

        try {
            audioRecord.startRecording()
        } catch (_: Exception) {
            try {
                audioRecord.release()
            } catch (_: Exception) {
            }
            mainHandler.post { onInitFailed() }
            return
        }

        recording.set(true)
        workerThread = Thread({
            val pcmOut = ByteArrayOutputStream(SAMPLE_RATE * 2 * 4)
            val shortBuf = ShortArray(1024)
            val byteBuf = ByteArray(shortBuf.size * 2)
            val startMs = System.currentTimeMillis()
            var speechMs = 0L
            var heardSpeech = false
            var notifiedHearing = false
            var lastSpeechMs = 0L
            var lastLevelMs = 0L

            try {
                while (!cancelled.get() && !stopRequested.get()) {
                    val readCount = audioRecord.read(shortBuf, 0, shortBuf.size)
                    if (readCount <= 0) {
                        if (readCount < 0) break
                        continue
                    }

                    var sumSq = 0.0
                    for (i in 0 until readCount) {
                        val s = shortBuf[i]
                        val norm = s / 32768.0
                        sumSq += norm * norm
                        byteBuf[i * 2] = (s.toInt() and 0xFF).toByte()
                        byteBuf[i * 2 + 1] = ((s.toInt() shr 8) and 0xFF).toByte()
                    }
                    pcmOut.write(byteBuf, 0, readCount * 2)

                    val rms = sqrt(sumSq / readCount).toFloat()
                    val now = System.currentTimeMillis()
                    if (now - lastLevelMs >= 45L) {
                        lastLevelMs = now
                        val level = (rms * 8f).coerceIn(0f, 1f)
                        mainHandler.post {
                            if (!cancelled.get() && recording.get()) onLevel(level)
                        }
                    }

                    val frameMs = (readCount * 1000L) / SAMPLE_RATE
                    if (rms > SPEECH_RMS_THRESHOLD) {
                        speechMs += frameMs
                        lastSpeechMs = now
                        if (speechMs >= MIN_SPEECH_MS) {
                            heardSpeech = true
                            if (!notifiedHearing) {
                                notifiedHearing = true
                                mainHandler.post {
                                    if (!cancelled.get() && recording.get()) onHearingSpeech()
                                }
                            }
                        }
                    } else if (heardSpeech && lastSpeechMs > 0L && (now - lastSpeechMs) >= SILENCE_STOP_MS) {
                        break
                    } else if (!heardSpeech && (now - startMs) >= NO_SPEECH_TIMEOUT_MS) {
                        break
                    }

                    if ((now - startMs) >= MAX_DURATION_MS) {
                        break
                    }
                }
            } catch (_: Exception) {
            } finally {
                recording.set(false)
                try {
                    audioRecord.stop()
                } catch (_: Exception) {
                }
                try {
                    audioRecord.release()
                } catch (_: Exception) {
                }
                mainHandler.post { onLevel(0f) }
            }

            if (cancelled.get()) return@Thread

            val pcm = pcmOut.toByteArray()
            val shouldSend = heardSpeech || (stopRequested.get() && pcm.size > MIN_MANUAL_BYTES)
            val wav = if (shouldSend && pcm.isNotEmpty()) wrapWav(pcm, SAMPLE_RATE) else null
            mainHandler.post {
                if (!cancelled.get()) onFinished(wav)
            }
        }, "KakiSmartRecorder").apply {
            isDaemon = true
            start()
        }
    }

    fun stopAndFinalize() {
        stopRequested.set(true)
    }

    fun cancel() {
        cancelled.set(true)
        stopRequested.set(true)
        recording.set(false)
        workerThread?.interrupt()
        workerThread = null
    }

    private fun wrapWav(pcm: ByteArray, sampleRate: Int): ByteArray {
        val channels = 1
        val bitsPerSample = 16
        val byteRate = sampleRate * channels * (bitsPerSample / 8)
        val blockAlign = channels * (bitsPerSample / 8)
        val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
        header.put("RIFF".toByteArray(Charsets.US_ASCII))
        header.putInt(36 + pcm.size)
        header.put("WAVE".toByteArray(Charsets.US_ASCII))
        header.put("fmt ".toByteArray(Charsets.US_ASCII))
        header.putInt(16)
        header.putShort(1) // PCM
        header.putShort(channels.toShort())
        header.putInt(sampleRate)
        header.putInt(byteRate)
        header.putShort(blockAlign.toShort())
        header.putShort(bitsPerSample.toShort())
        header.put("data".toByteArray(Charsets.US_ASCII))
        header.putInt(pcm.size)
        val out = ByteArray(44 + pcm.size)
        System.arraycopy(header.array(), 0, out, 0, 44)
        System.arraycopy(pcm, 0, out, 44, pcm.size)
        return out
    }
}
