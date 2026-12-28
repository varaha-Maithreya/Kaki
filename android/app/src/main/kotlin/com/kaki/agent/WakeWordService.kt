package com.kaki.agent

import android.Manifest
import android.annotation.SuppressLint
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.ArrayDeque
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.sqrt

/**
 * Always-on wake-word foreground service using a SINGLE steady AudioRecord loop + 480ms pre-roll
 * ring buffer so the start of "Hey <agent>" is never swallowed and the Android mic indicator
 * never spams on/off. Candidate speech utterances are checked server-side via /api/wake_check.
 */
class WakeWordService : Service() {

    private val mainHandler = Handler(Looper.getMainLooper())
    private lateinit var prefs: Prefs

    private val foregroundStarted = AtomicBoolean(false)
    private val isPaused = AtomicBoolean(false)
    private val isDestroyedFlag = AtomicBoolean(false)
    private val loopRunning = AtomicBoolean(false)
    private var captureThread: Thread? = null
    private var lastTriggerMs = 0L

    override fun onCreate() {
        super.onCreate()
        prefs = Prefs(this)
        ensureNotificationChannel()
        PhoneBridgeClient.ensureRunning(this)
        FloatingBubbleController.init(this)
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val action = intent?.action ?: ACTION_START

        if (action == ACTION_STOP) {
            isPaused.set(true)
            stopLoop()
            AgentUiBus.update(AgentVisualState.HIDDEN, "")
            FloatingBubbleController.sync(this)
            foregroundStarted.set(false)
            stopForeground(STOP_FOREGROUND_REMOVE)
            stopSelf()
            return START_NOT_STICKY
        }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
            != PackageManager.PERMISSION_GRANTED
        ) {
            stopSelf()
            return START_NOT_STICKY
        }

        when (action) {
            ACTION_PAUSE -> {
                ensureForeground("Paused during conversation")
                isPaused.set(true)
                stopLoop()
                updateNotification("Paused during conversation")
                return START_STICKY
            }
            ACTION_RESUME -> {
                ensureForeground("Listening for \"Hey ${prefs.agentName}\"")
                isPaused.set(false)
                updateNotification("Listening for \"Hey ${prefs.agentName}\"")
                AgentUiBus.update(AgentVisualState.HIDDEN, "")
                scheduleLoop(900L)
                return START_STICKY
            }
            ACTION_REFRESH -> {
                ensureForeground("Listening for \"Hey ${prefs.agentName}\"")
                updateNotification("Listening for \"Hey ${prefs.agentName}\"")
                if (!isPaused.get()) scheduleLoop(200L)
                return START_STICKY
            }
            else -> {
                ensureForeground("Listening for \"Hey ${prefs.agentName}\"")
                isPaused.set(false)
                AgentUiBus.update(AgentVisualState.HIDDEN, "")
                scheduleLoop(200L)
                return START_STICKY
            }
        }
    }

    override fun onDestroy() {
        isDestroyedFlag.set(true)
        isPaused.set(true)
        foregroundStarted.set(false)
        mainHandler.removeCallbacksAndMessages(null)
        stopLoop()
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    private fun ensureForeground(text: String) {
        if (foregroundStarted.get()) return
        val notif = buildNotification(text)
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                startForeground(
                    NOTIFICATION_ID,
                    notif,
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE,
                )
            } else {
                startForeground(NOTIFICATION_ID, notif)
            }
            foregroundStarted.set(true)
        } catch (e: Exception) {
            Log.w(TAG, "startForeground failed", e)
        }
    }

    private fun scheduleLoop(delayMs: Long) {
        mainHandler.removeCallbacks(startLoopRunnable)
        if (!isPaused.get() && !isDestroyedFlag.get()) {
            mainHandler.postDelayed(startLoopRunnable, delayMs)
        }
    }

    private val startLoopRunnable = Runnable {
        if (isPaused.get() || isDestroyedFlag.get()) return@Runnable
        startCaptureLoop()
    }

    @SuppressLint("MissingPermission")
    private fun startCaptureLoop() {
        if (!loopRunning.compareAndSet(false, true)) return
        captureThread = Thread({
            val minBuf = AudioRecord.getMinBufferSize(
                SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
            ).coerceAtLeast(FRAME_SAMPLES * 4)

            val recorder = try {
                AudioRecord(
                    MediaRecorder.AudioSource.MIC,
                    SAMPLE_RATE,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                    minBuf,
                )
            } catch (e: Exception) {
                Log.w(TAG, "AudioRecord create failed", e)
                loopRunning.set(false)
                scheduleLoop(1500L)
                return@Thread
            }

            if (recorder.state != AudioRecord.STATE_INITIALIZED) {
                try {
                    recorder.release()
                } catch (_: Exception) {
                }
                loopRunning.set(false)
                scheduleLoop(1500L)
                return@Thread
            }

            val buf = ShortArray(FRAME_SAMPLES)
            val preRoll = ArrayDeque<ByteArray>(PRE_ROLL_FRAMES + 1)
            val pcmOut = ByteArrayOutputStream(SAMPLE_RATE * 2 * 4)

            var noiseFloor = 180.0
            var speechRun = 0
            var capturing = false
            var quietRun = 0
            var capturedFrames = 0
            var activeFrames = 0
            var peakRms = 0.0
            var matchedPrompt: String? = null

            try {
                recorder.startRecording()
                while (loopRunning.get() && !isPaused.get() && !isDestroyedFlag.get()) {
                    val read = recorder.read(buf, 0, FRAME_SAMPLES)
                    if (read <= 0) {
                        Thread.sleep(20L)
                        continue
                    }

                    var sum = 0.0
                    for (i in 0 until read) {
                        val s = buf[i].toDouble()
                        sum += s * s
                    }
                    val rms = sqrt(sum / read)
                    val threshold = maxOf(420.0, noiseFloor * 3.0)
                    val frameBytes = shortsToLittleEndian(buf, read)

                    if (!capturing) {
                        if (preRoll.size >= PRE_ROLL_FRAMES) {
                            preRoll.removeFirst()
                        }
                        preRoll.addLast(frameBytes)

                        if (rms > threshold) {
                            speechRun++
                            if (rms > peakRms) peakRms = rms
                            if (speechRun >= TRIGGER_FRAMES) {
                                capturing = true
                                quietRun = 0
                                capturedFrames = preRoll.size
                                activeFrames = speechRun
                                pcmOut.reset()
                                for (prev in preRoll) {
                                    pcmOut.write(prev)
                                }
                                preRoll.clear()
                                speechRun = 0
                            }
                        } else {
                            noiseFloor = (noiseFloor * 0.96 + rms * 0.04).coerceIn(80.0, 500.0)
                            if (speechRun > 0) speechRun--
                            if (speechRun == 0) peakRms = 0.0
                        }
                    } else {
                        pcmOut.write(frameBytes)
                        capturedFrames++
                        if (rms > peakRms) peakRms = rms
                        if (rms > threshold) {
                            activeFrames++
                            quietRun = 0
                        } else {
                            quietRun++
                        }

                        if (quietRun >= END_SILENCE_FRAMES || capturedFrames >= MAX_CAPTURE_FRAMES) {
                            val pcm = pcmOut.toByteArray()
                            pcmOut.reset()
                            capturing = false
                            quietRun = 0
                            capturedFrames = 0
                            val hadEnoughSpeech = activeFrames >= MIN_ACTIVE_FRAMES && peakRms >= 550.0
                            activeFrames = 0
                            peakRms = 0.0

                            if (!hadEnoughSpeech || isPaused.get() || isDestroyedFlag.get()) {
                                continue
                            }

                            val now = System.currentTimeMillis()
                            if (now - lastTriggerMs < 2500L) {
                                continue
                            }

                            val wav = wrapWav(pcm, SAMPLE_RATE, 1, 16)
                            val result = KakiClient.checkWakeWordSync(
                                serverUrl = prefs.serverUrl,
                                wavBytes = wav,
                                agentName = prefs.agentName,
                                aliases = prefs.wakeAliases,
                            )
                            if (result.matched && !isPaused.get() && !isDestroyedFlag.get()) {
                                lastTriggerMs = System.currentTimeMillis()
                                matchedPrompt = result.prompt
                                isPaused.set(true)
                                break
                            }
                        }
                    }
                }
            } catch (e: Exception) {
                Log.w(TAG, "capture loop error", e)
            } finally {
                try {
                    recorder.stop()
                } catch (_: Exception) {
                }
                try {
                    recorder.release()
                } catch (_: Exception) {
                }
                loopRunning.set(false)
            }

            val promptToLaunch = matchedPrompt
            if (promptToLaunch != null && !isDestroyedFlag.get()) {
                mainHandler.post {
                    vibrateBriefly()
                    launchAssistant(promptToLaunch)
                }
            }
        }, "KakiWakeAudio").apply {
            isDaemon = true
            start()
        }
    }

    private fun stopLoop() {
        loopRunning.set(false)
        val t = captureThread
        captureThread = null
        if (t != null && t !== Thread.currentThread()) {
            try {
                t.join(600L)
            } catch (_: InterruptedException) {
            }
        }
    }

    private fun launchAssistant(initialPrompt: String) {
        if (KakiAccessibilityService.isConnected) {
            OverlayVoiceController.startVoiceTurn(this, initialPrompt)
            updateNotification("Active — ${prefs.agentName}")
            return
        }
        val intent = Intent(this, MainActivity::class.java).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP)
            putExtra(MainActivity.EXTRA_AUTO_LISTEN, initialPrompt.isEmpty())
            if (initialPrompt.isNotEmpty()) {
                putExtra(MainActivity.EXTRA_INITIAL_PROMPT, initialPrompt)
            }
        }
        try {
            startActivity(intent)
        } catch (_: Exception) {
        }
        updateNotification("Active — tap to open ${prefs.agentName}")
    }

    private fun vibrateBriefly() {
        try {
            val vibrator = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                (getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as VibratorManager).defaultVibrator
            } else {
                @Suppress("DEPRECATION")
                getSystemService(Context.VIBRATOR_SERVICE) as Vibrator
            }
            vibrator.vibrate(VibrationEffect.createOneShot(90, VibrationEffect.DEFAULT_AMPLITUDE))
        } catch (_: Exception) {
        }
    }

    private fun ensureNotificationChannel() {
        val nm = getSystemService(NotificationManager::class.java) ?: return
        try {
            nm.deleteNotificationChannel(LEGACY_CHANNEL_ID)
        } catch (_: Exception) {
        }
        val channel = NotificationChannel(
            CHANNEL_ID,
            "Wake Word Listener",
            NotificationManager.IMPORTANCE_MIN,
        ).apply {
            description = "Quiet background wake-word service."
            setShowBadge(false)
            setSound(null, null)
            enableVibration(false)
        }
        nm.createNotificationChannel(channel)
    }

    private fun buildNotification(text: String): Notification {
        val openIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
        val stopIntent = PendingIntent.getService(
            this,
            1,
            Intent(this, WakeWordService::class.java).setAction(ACTION_STOP),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setContentTitle(prefs.agentName)
            .setContentText(text)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setSilent(true)
            .setForegroundServiceBehavior(NotificationCompat.FOREGROUND_SERVICE_DEFERRED)
            .setContentIntent(openIntent)
            .addAction(0, "Stop", stopIntent)
            .setPriority(NotificationCompat.PRIORITY_MIN)
            .build()
    }

    private fun updateNotification(text: String) {
        val nm = getSystemService(NotificationManager::class.java) ?: return
        nm.notify(NOTIFICATION_ID, buildNotification(text))
    }

    private fun shortsToLittleEndian(samples: ShortArray, count: Int): ByteArray {
        val out = ByteArray(count * 2)
        var j = 0
        for (i in 0 until count) {
            val s = samples[i].toInt()
            out[j++] = (s and 0xFF).toByte()
            out[j++] = ((s ushr 8) and 0xFF).toByte()
        }
        return out
    }

    private fun wrapWav(pcm: ByteArray, sampleRate: Int, channels: Int, bitsPerSample: Int): ByteArray {
        val byteRate = sampleRate * channels * bitsPerSample / 8
        val blockAlign = channels * bitsPerSample / 8
        val buf = ByteBuffer.allocate(44 + pcm.size).order(ByteOrder.LITTLE_ENDIAN)
        buf.put("RIFF".toByteArray(Charsets.US_ASCII))
        buf.putInt(36 + pcm.size)
        buf.put("WAVE".toByteArray(Charsets.US_ASCII))
        buf.put("fmt ".toByteArray(Charsets.US_ASCII))
        buf.putInt(16)
        buf.putShort(1) // PCM
        buf.putShort(channels.toShort())
        buf.putInt(sampleRate)
        buf.putInt(byteRate)
        buf.putShort(blockAlign.toShort())
        buf.putShort(bitsPerSample.toShort())
        buf.put("data".toByteArray(Charsets.US_ASCII))
        buf.putInt(pcm.size)
        buf.put(pcm)
        return buf.array()
    }

    companion object {
        private const val TAG = "KakiWake"
        private const val LEGACY_CHANNEL_ID = "kaki_wake_word"
        const val CHANNEL_ID = "kaki_wake_word_min"
        const val NOTIFICATION_ID = 1001

        private const val SAMPLE_RATE = 16000
        private const val FRAME_SAMPLES = 640          // 40ms frames
        private const val PRE_ROLL_FRAMES = 12         // 480ms pre-roll
        private const val TRIGGER_FRAMES = 3           // 120ms speech trigger
        private const val END_SILENCE_FRAMES = 15      // 600ms end-of-utterance silence
        private const val MAX_CAPTURE_FRAMES = 90      // 3.6s max wake utterance
        private const val MIN_ACTIVE_FRAMES = 9        // 360ms minimum active speech

        const val ACTION_START = "com.kaki.agent.WAKE_START"
        const val ACTION_STOP = "com.kaki.agent.WAKE_STOP"
        const val ACTION_PAUSE = "com.kaki.agent.WAKE_PAUSE"
        const val ACTION_RESUME = "com.kaki.agent.WAKE_RESUME"
        const val ACTION_REFRESH = "com.kaki.agent.WAKE_REFRESH"

        fun start(context: Context, action: String = ACTION_START) {
            val intent = Intent(context, WakeWordService::class.java).setAction(action)
            try {
                ContextCompat.startForegroundService(context, intent)
            } catch (_: Exception) {
            }
        }

        fun sendAction(context: Context, action: String) {
            val intent = Intent(context, WakeWordService::class.java).setAction(action)
            try {
                if (action == ACTION_STOP) {
                    context.startService(intent)
                } else {
                    ContextCompat.startForegroundService(context, intent)
                }
            } catch (_: Exception) {
            }
        }
    }
}
