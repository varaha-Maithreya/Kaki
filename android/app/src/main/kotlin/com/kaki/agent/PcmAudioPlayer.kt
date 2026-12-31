package com.kaki.agent

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.Build
import android.util.Log
import java.io.ByteArrayOutputStream
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

class PcmAudioPlayer(
    private val sampleRate: Int = 24000,
    private val onPlaybackStateChanged: (Boolean) -> Unit = {},
) {
    private sealed class Item {
        class Chunk(val pcm: ByteArray, val rate: Int) : Item()
        object EndOfStream : Item()
        class Clear(val gen: Int) : Item()
    }

    private val queue = LinkedBlockingQueue<Item>()
    private val playing = AtomicBoolean(false)
    private val released = AtomicBoolean(false)
    private val generation = AtomicInteger(0)
    private val trackLock = Any()
    private var track: AudioTrack? = null
    private var trackRate: Int = 48000
    @Volatile
    private var framesWritten: Long = 0L
    @Volatile
    private var playbackHeadBase: Long = 0L
    @Volatile
    private var streamActive: Boolean = false
    private var hasPrevSample: Boolean = false
    private var prevSample: Int = 0

    private val preBuffer = ByteArrayOutputStream(PREBUFFER_BYTES * 2)
    private var preBufferRate = sampleRate
    private var streamStarted = false

    private val worker = Thread({ loop() }, "KakiPcmPlayer").apply {
        isDaemon = true
        start()
    }

    val isPlaying: Boolean
        get() = playing.get()

    val hasPendingWork: Boolean
        get() = playing.get() || queue.isNotEmpty()

    fun enqueue(pcm: ByteArray, rate: Int = sampleRate) {
        if (pcm.isEmpty() || released.get()) return
        queue.offer(Item.Chunk(pcm, if (rate > 0) rate else sampleRate))
    }

    fun markStreamDone() {
        if (!released.get()) queue.offer(Item.EndOfStream)
    }

    fun stop() {
        val gen = generation.incrementAndGet()
        queue.clear()
        queue.offer(Item.Clear(gen))
        synchronized(trackLock) {
            framesWritten = 0L
            streamActive = false
            val t = track
            if (t != null) {
                try {
                    t.pause()
                    t.flush()
                    t.stop()
                    playbackHeadBase = t.playbackHeadPosition.toLong() and 0xFFFFFFFFL
                } catch (e: IllegalStateException) {
                    Log.w(TAG, "stop() AudioTrack state warning: ${e.message}")
                }
            } else {
                playbackHeadBase = 0L
            }
        }
        Log.i(TAG, "stop() gen=$gen base=$playbackHeadBase")
        setPlaying(false)
    }

    fun release() {
        if (released.compareAndSet(false, true)) {
            stop()
            worker.interrupt()
            synchronized(trackLock) {
                try {
                    track?.release()
                } catch (_: Exception) {
                }
                track = null
            }
        }
    }

    private fun setPlaying(value: Boolean) {
        if (playing.getAndSet(value) != value) {
            onPlaybackStateChanged(value)
        }
    }

    private fun ensureTrack(rate: Int): AudioTrack? = synchronized(trackLock) {
        val outRate = if (rate == 24000) 48000 else rate
        val current = track
        if (current != null && trackRate == outRate && current.state == AudioTrack.STATE_INITIALIZED) {
            return current
        }
        try {
            current?.release()
        } catch (_: Exception) {
        }
        val minBuf = AudioTrack.getMinBufferSize(
            outRate,
            AudioFormat.CHANNEL_OUT_STEREO,
            AudioFormat.ENCODING_PCM_16BIT,
        ).coerceAtLeast(outRate / 2)
        val bufBytes = (minBuf * 4).coerceAtLeast(outRate * 2) // >= 500ms @ 48kHz stereo PCM16
        val created = AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_MUSIC)
                    .build(),
            )
            .setAudioFormat(
                AudioFormat.Builder()
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                    .setSampleRate(outRate)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_STEREO)
                    .build(),
            )
            .setBufferSizeInBytes(bufBytes)
            .setTransferMode(AudioTrack.MODE_STREAM)
            .build()
        if (created.state != AudioTrack.STATE_INITIALIZED) {
            created.release()
            return null
        }
        val startThreshold = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            val target = (outRate / 12).coerceAtMost(created.bufferSizeInFrames).coerceAtLeast(1)
            created.setStartThresholdInFrames(target)
        } else {
            -1
        }
        Log.i(TAG, "AudioTrack created: outSr=$outRate ch=STEREO usage=MEDIA minBuf=$minBuf bufBytes=$bufBytes bufFrames=${created.bufferSizeInFrames} startThreshold=$startThreshold")
        track = created
        trackRate = outRate
        framesWritten = 0L
        playbackHeadBase = 0L
        streamActive = false
        hasPrevSample = false
        prevSample = 0
        return created
    }

    /** Convert mono PCM16LE (24 kHz or native) to stereo PCM16LE (48 kHz linear 2x upsample when 24 kHz). */
    private fun toStereoOutputPcm(monoPcm: ByteArray, inRate: Int): ByteArray {
        val inSamples = monoPcm.size / 2
        if (inSamples <= 0) return ByteArray(0)
        if (inRate != 24000) {
            val out = ByteArray(inSamples * 4)
            for (i in 0 until inSamples) {
                val lo = monoPcm[i * 2]
                val hi = monoPcm[i * 2 + 1]
                val base = i * 4
                out[base] = lo
                out[base + 1] = hi
                out[base + 2] = lo
                out[base + 3] = hi
            }
            return out
        }
        val out = ByteArray(inSamples * 8) // 2x frames * 2 channels * 2 bytes
        var outPos = 0
        for (i in 0 until inSamples) {
            val cur = ((monoPcm[i * 2 + 1].toInt() shl 8) or (monoPcm[i * 2].toInt() and 0xFF)).toShort().toInt()
            val mid = if (hasPrevSample) (prevSample + cur) / 2 else cur
            hasPrevSample = true
            prevSample = cur

            // Frame 1: interpolated midpoint (L + R)
            val mLo = (mid and 0xFF).toByte()
            val mHi = ((mid shr 8) and 0xFF).toByte()
            out[outPos++] = mLo; out[outPos++] = mHi
            out[outPos++] = mLo; out[outPos++] = mHi
            // Frame 2: current sample (L + R)
            val cLo = (cur and 0xFF).toByte()
            val cHi = ((cur shr 8) and 0xFF).toByte()
            out[outPos++] = cLo; out[outPos++] = cHi
            out[outPos++] = cLo; out[outPos++] = cHi
        }
        return out
    }

    private fun writePcm(pcm: ByteArray, rate: Int, gen: Int) {
        val t = ensureTrack(rate) ?: return
        val stereoPcm = toStereoOutputPcm(pcm, rate)
        if (stereoPcm.isEmpty()) return
        try {
            synchronized(trackLock) {
                if (generation.get() != gen || released.get()) return
                if (!streamActive && framesWritten == 0L) {
                    playbackHeadBase = t.playbackHeadPosition.toLong() and 0xFFFFFFFFL
                }
                if (t.playState != AudioTrack.PLAYSTATE_PLAYING) {
                    t.play()
                }
                streamActive = true
            }
            setPlaying(true)
            var offset = 0
            while (offset < stereoPcm.size && generation.get() == gen && !released.get()) {
                val slice = (stereoPcm.size - offset).coerceAtMost(16384)
                val written = t.write(stereoPcm, offset, slice)
                if (written <= 0) {
                    Log.w(TAG, "writePcm returned $written at offset=$offset/${stereoPcm.size}")
                    break
                }
                framesWritten += (written / 4).toLong()
                offset += written
            }
            Log.i(TAG, "writePcm gen=$gen inSr=$rate outSr=$trackRate stereoBytes=$offset/${stereoPcm.size} framesWritten=$framesWritten base=$playbackHeadBase")
        } catch (e: IllegalStateException) {
            Log.w(TAG, "writePcm IllegalStateException: ${e.message}")
            setPlaying(false)
        }
    }

    private fun resetPrebuffer() {
        preBuffer.reset()
        streamStarted = false
        hasPrevSample = false
        prevSample = 0
    }

    private fun loop() {
        while (!released.get()) {
            val item = try {
                queue.take()
            } catch (_: InterruptedException) {
                if (released.get()) break else continue
            }
            when (item) {
                is Item.Clear -> {
                    if (item.gen == generation.get()) {
                        framesWritten = 0L
                        streamActive = false
                        resetPrebuffer()
                        setPlaying(false)
                    }
                }
                is Item.EndOfStream -> {
                    val gen = generation.get()
                    if (!streamStarted && preBuffer.size() > 0) {
                        val buffered = preBuffer.toByteArray()
                        resetPrebuffer()
                        streamStarted = true
                        writePcm(buffered, preBufferRate, gen)
                    }
                    try {
                        val t = synchronized(trackLock) { track }
                        val targetFrames = framesWritten
                        val base = playbackHeadBase
                        val wasPlaying = synchronized(trackLock) {
                            if (t != null && t.playState == AudioTrack.PLAYSTATE_PLAYING && targetFrames > 0L) {
                                // In MODE_STREAM, stop() flushes any remaining samples below bufferSizeInFrames to the HAL.
                                t.stop()
                                true
                            } else {
                                false
                            }
                        }
                        if (t != null && wasPlaying) {
                            val startMs = System.currentTimeMillis()
                            var head = t.playbackHeadPosition.toLong() and 0xFFFFFFFFL
                            // Handle both HALs that reset playbackHeadPosition to 0 and HALs that advance monotonically.
                            var played = if (head >= base) head - base else head
                            // writePcm() already blocks in real time until only the hardware buffer remains.
                            // Bound drain wait by bufferSizeInFrames so HALs that reset head=0 on stop() never stall.
                            val bufTailMs = (t.bufferSizeInFrames.toLong() * 1000L) / trackRate.coerceAtLeast(8000)
                            val maxWaitMs = (bufTailMs + 200L).coerceIn(250L, 700L)
                            Log.i(TAG, "EndOfStream drain start gen=$gen base=$base head=$head played=$played target=$targetFrames maxWaitMs=$maxWaitMs")
                            while (played < targetFrames &&
                                generation.get() == gen &&
                                !released.get() &&
                                System.currentTimeMillis() - startMs < maxWaitMs
                            ) {
                                Thread.sleep(30L)
                                head = t.playbackHeadPosition.toLong() and 0xFFFFFFFFL
                                played = if (head >= base) head - base else head
                            }
                            val waitedMs = System.currentTimeMillis() - startMs
                            Log.i(TAG, "EndOfStream drain done gen=$gen head=$head played=$played/$targetFrames waitedMs=$waitedMs")
                            if (generation.get() == gen && !released.get()) {
                                // Brief DAC/room tail before re-arming mic.
                                Thread.sleep(100L)
                            }
                        }
                    } catch (_: InterruptedException) {
                    } catch (_: IllegalStateException) {
                    }
                    if (queue.isEmpty() && generation.get() == gen) {
                        synchronized(trackLock) {
                            framesWritten = 0L
                            streamActive = false
                        }
                        resetPrebuffer()
                        setPlaying(false)
                    }
                }
                is Item.Chunk -> {
                    val gen = generation.get()
                    if (!streamStarted) {
                        preBufferRate = item.rate
                        preBuffer.write(item.pcm)
                        if (preBuffer.size() >= PREBUFFER_BYTES) {
                            val buffered = preBuffer.toByteArray()
                            preBuffer.reset()
                            streamStarted = true
                            writePcm(buffered, preBufferRate, gen)
                        }
                    } else {
                        writePcm(item.pcm, item.rate, gen)
                    }
                }
            }
        }
    }

    companion object {
        private const val TAG = "KakiPcmPlayer"
        // Local on-device Kokoro clauses arrive complete; play immediately with zero startup delay.
        private const val PREBUFFER_BYTES = 0
    }
}
