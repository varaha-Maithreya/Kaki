package com.kaki.agent

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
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
        object Clear : Item()
    }

    private val queue = LinkedBlockingQueue<Item>()
    private val playing = AtomicBoolean(false)
    private val released = AtomicBoolean(false)
    private val generation = AtomicInteger(0)
    private var track: AudioTrack? = null
    private var trackRate: Int = sampleRate
    @Volatile
    private var framesWritten: Long = 0L

    private val preBuffer = ByteArrayOutputStream(PREBUFFER_BYTES * 2)
    private var preBufferRate = sampleRate
    private var streamStarted = false

    private val worker = Thread({ loop() }, "KakiPcmPlayer").apply {
        isDaemon = true
        start()
    }

    val isPlaying: Boolean
        get() = playing.get()

    fun enqueue(pcm: ByteArray, rate: Int = sampleRate) {
        if (pcm.isEmpty() || released.get()) return
        queue.offer(Item.Chunk(pcm, if (rate > 0) rate else sampleRate))
    }

    fun markStreamDone() {
        if (!released.get()) queue.offer(Item.EndOfStream)
    }

    fun stop() {
        generation.incrementAndGet()
        queue.clear()
        queue.offer(Item.Clear)
        framesWritten = 0L
        val t = track
        if (t != null) {
            try {
                t.pause()
                t.flush()
            } catch (_: IllegalStateException) {
            }
        }
        setPlaying(false)
    }

    fun release() {
        if (released.compareAndSet(false, true)) {
            stop()
            worker.interrupt()
            try {
                track?.release()
            } catch (_: Exception) {
            }
            track = null
        }
    }

    private fun setPlaying(value: Boolean) {
        if (playing.getAndSet(value) != value) {
            onPlaybackStateChanged(value)
        }
    }

    private fun ensureTrack(rate: Int): AudioTrack? {
        val current = track
        if (current != null && trackRate == rate && current.state == AudioTrack.STATE_INITIALIZED) {
            return current
        }
        try {
            current?.release()
        } catch (_: Exception) {
        }
        val minBuf = AudioTrack.getMinBufferSize(
            rate,
            AudioFormat.CHANNEL_OUT_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
        ).coerceAtLeast(rate)
        val created = AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_ASSISTANT)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build(),
            )
            .setAudioFormat(
                AudioFormat.Builder()
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                    .setSampleRate(rate)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .build(),
            )
            .setBufferSizeInBytes((minBuf * 4).coerceAtLeast(rate * 2))
            .setTransferMode(AudioTrack.MODE_STREAM)
            .build()
        if (created.state != AudioTrack.STATE_INITIALIZED) {
            created.release()
            return null
        }
        track = created
        trackRate = rate
        framesWritten = 0L
        return created
    }

    private fun writePcm(pcm: ByteArray, rate: Int, gen: Int) {
        val t = ensureTrack(rate) ?: return
        try {
            if (t.playState != AudioTrack.PLAYSTATE_PLAYING) {
                t.play()
            }
            setPlaying(true)
            var offset = 0
            while (offset < pcm.size && generation.get() == gen && !released.get()) {
                val written = t.write(pcm, offset, pcm.size - offset)
                if (written <= 0) break
                framesWritten += (written / 2).toLong()
                offset += written
            }
        } catch (_: IllegalStateException) {
            setPlaying(false)
        }
    }

    private fun resetPrebuffer() {
        preBuffer.reset()
        streamStarted = false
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
                    framesWritten = 0L
                    resetPrebuffer()
                    setPlaying(false)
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
                        val t = track
                        val targetFrames = framesWritten
                        if (t != null && t.playState == AudioTrack.PLAYSTATE_PLAYING && targetFrames > 0L) {
                            val startMs = System.currentTimeMillis()
                            var head = t.playbackHeadPosition.toLong() and 0xFFFFFFFFL
                            val remaining = (targetFrames - head).coerceAtLeast(0L)
                            val maxWaitMs = ((remaining * 1000L) / trackRate.coerceAtLeast(8000) + 500L)
                                .coerceIn(300L, 4500L)
                            while (head < targetFrames &&
                                generation.get() == gen &&
                                !released.get() &&
                                System.currentTimeMillis() - startMs < maxWaitMs
                            ) {
                                Thread.sleep(30L)
                                head = t.playbackHeadPosition.toLong() and 0xFFFFFFFFL
                            }
                            if (generation.get() == gen && !released.get()) {
                                // Allow hardware DAC and room reverb to decay before releasing speaking state.
                                Thread.sleep(250L)
                            }
                        }
                    } catch (_: InterruptedException) {
                    } catch (_: IllegalStateException) {
                    }
                    if (queue.isEmpty() && generation.get() == gen) {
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
        // ~300ms pre-buffer at 24 kHz mono 16-bit PCM eliminates startup clicks & Tailscale underruns.
        private const val PREBUFFER_BYTES = 14400
    }
}
