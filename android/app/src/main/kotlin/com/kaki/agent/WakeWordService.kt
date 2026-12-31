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
import com.k2fsa.sherpa.onnx.SileroVadModelConfig
import com.k2fsa.sherpa.onnx.Vad
import com.k2fsa.sherpa.onnx.VadModelConfig
import kotlinx.coroutines.runBlocking
import java.util.ArrayDeque
import java.util.concurrent.atomic.AtomicBoolean

data class WakeMatchResult(val matched: Boolean, val remainingPrompt: String)

object WakeWordMatcher {
    private val NON_ALNUM_REGEX = Regex("[^a-z0-9\\s]+")
    private val WHITESPACE_REGEX = Regex("\\s+")

    private fun normalize(text: String): String {
        return text.lowercase()
            .replace(NON_ALNUM_REGEX, " ")
            .replace(WHITESPACE_REGEX, " ")
            .trim()
    }

    private fun buildTriggers(agentName: String, aliasesCsv: String): List<String> {
        val baseTerms = LinkedHashSet<String>()
        val main = normalize(agentName)
        if (main.isNotEmpty()) baseTerms.add(main)
        for (raw in aliasesCsv.split(",")) {
            val clean = normalize(raw)
            if (clean.isNotEmpty()) baseTerms.add(clean)
        }
        val triggers = LinkedHashSet<String>()
        for (term in baseTerms) {
            triggers.add("hey $term")
            triggers.add("hi $term")
            triggers.add("ok $term")
            triggers.add("okay $term")
            triggers.add(term)
        }
        return triggers.sortedWith(compareByDescending<String> { it.length }.thenBy { it })
    }

    fun match(transcript: String, agentName: String, aliasesCsv: String): WakeMatchResult {
        val clean = normalize(transcript)
        if (clean.isEmpty()) return WakeMatchResult(false, "")
        val triggers = buildTriggers(agentName, aliasesCsv)
        if (triggers.isEmpty()) return WakeMatchResult(false, "")

        for (trigger in triggers) {
            val pattern = Regex("\\b${Regex.escape(trigger)}\\b")
            val hit = pattern.find(clean)
            if (hit != null) {
                val after = clean.substring(hit.range.last + 1).trim()
                val before = clean.substring(0, hit.range.first).trim()
                val remaining = if (after.isNotEmpty()) after else before
                return WakeMatchResult(true, remaining)
            }
        }
        return WakeMatchResult(false, "")
    }
}

/**
 * Always-on wake-word foreground service using a SINGLE steady AudioRecord loop + 480ms float
 * pre-roll ring buffer, dedicated on-device Silero VAD, and local Parakeet-TDT transcription
 * via [KakiVoiceStack]. Zero server wake-word fallback and zero Android SpeechRecognizer fallback.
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
            val initResult = try {
                runBlocking { KakiVoiceStack.ensureInitialized(applicationContext) }
            } catch (e: InterruptedException) {
                Thread.currentThread().interrupt()
                loopRunning.set(false)
                return@Thread
            } catch (e: Throwable) {
                Result.failure(e)
            }

            if (initResult.isFailure || KakiVoiceStack.vadModelPath.isBlank()) {
                Log.w(TAG, "Voice stack unavailable for wake word: ${initResult.exceptionOrNull()?.message ?: "missing VAD path"}")
                loopRunning.set(false)
                if (!isPaused.get() && !isDestroyedFlag.get()) {
                    scheduleLoop(3000L)
                }
                return@Thread
            }

            if (isPaused.get() || isDestroyedFlag.get()) {
                loopRunning.set(false)
                return@Thread
            }

            val vadCfg = VadModelConfig().apply {
                sileroVadModelConfig = SileroVadModelConfig().apply {
                    model = KakiVoiceStack.vadModelPath
                    threshold = 0.35f
                    minSpeechDuration = 0.14f
                    minSilenceDuration = 0.30f
                    windowSize = FRAME_SAMPLES
                    maxSpeechDuration = 10f
                }
                sampleRate = SAMPLE_RATE
                numThreads = 1
                provider = "cpu"
                debug = false
            }
            val vad = try {
                Vad(assetManager = null, config = vadCfg)
            } catch (e: Exception) {
                Log.w(TAG, "Silero VAD init failed", e)
                loopRunning.set(false)
                if (!isPaused.get() && !isDestroyedFlag.get()) {
                    scheduleLoop(3000L)
                }
                return@Thread
            }

            val minBuf = AudioRecord.getMinBufferSize(
                SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
            ).coerceAtLeast(FRAME_SAMPLES * 2 * 4)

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
                try {
                    vad.release()
                } catch (_: Exception) {
                }
                loopRunning.set(false)
                if (!isPaused.get() && !isDestroyedFlag.get()) {
                    scheduleLoop(1500L)
                }
                return@Thread
            }

            if (recorder.state != AudioRecord.STATE_INITIALIZED) {
                try {
                    recorder.release()
                } catch (_: Exception) {
                }
                try {
                    vad.release()
                } catch (_: Exception) {
                }
                loopRunning.set(false)
                if (!isPaused.get() && !isDestroyedFlag.get()) {
                    scheduleLoop(1500L)
                }
                return@Thread
            }

            val shortBuf = ShortArray(FRAME_SAMPLES)
            val floatBuf = FloatArray(FRAME_SAMPLES)
            val preRoll = ArrayDeque<FloatArray>(PRE_ROLL_FRAMES + 1)
            val utteranceChunks = ArrayList<FloatArray>()
            var utteranceSamples = 0
            var capturing = false
            var quietFrames = 0
            var matchedPrompt: String? = null
            vad.reset()

            try {
                recorder.startRecording()
                while (loopRunning.get() && !isPaused.get() && !isDestroyedFlag.get()) {
                    val read = recorder.read(shortBuf, 0, FRAME_SAMPLES)
                    if (read <= 0) {
                        if (read < 0) {
                            Log.w(TAG, "AudioRecord.read returned $read; exiting wake loop")
                            break
                        }
                        Thread.sleep(16L)
                        continue
                    }

                    if (KakiVoiceStack.duplexAudio.isActive || KakiVoiceStack.audioPlayer.isPlaying) {
                        if (capturing || preRoll.isNotEmpty()) {
                            capturing = false
                            quietFrames = 0
                            utteranceChunks.clear()
                            utteranceSamples = 0
                            preRoll.clear()
                            vad.reset()
                        }
                        continue
                    }

                    for (i in 0 until read) {
                        floatBuf[i] = shortBuf[i] / 32768f
                    }
                    val chunk = if (read == FRAME_SAMPLES) floatBuf else floatBuf.copyOf(read)

                    vad.acceptWaveform(chunk)
                    while (!vad.empty()) {
                        vad.pop()
                    }
                    val isSpeech = vad.isSpeechDetected()

                    if (!capturing) {
                        val copy = chunk.copyOf()
                        if (isSpeech) {
                            capturing = true
                            quietFrames = 0
                            utteranceChunks.clear()
                            utteranceSamples = 0
                            while (preRoll.isNotEmpty()) {
                                val pre = preRoll.removeFirst()
                                utteranceChunks.add(pre)
                                utteranceSamples += pre.size
                            }
                            utteranceChunks.add(copy)
                            utteranceSamples += copy.size
                        } else {
                            if (preRoll.size >= PRE_ROLL_FRAMES) {
                                preRoll.removeFirst()
                            }
                            preRoll.addLast(copy)
                        }
                    } else {
                        val copy = chunk.copyOf()
                        if (utteranceSamples + copy.size <= MAX_UTTERANCE_SAMPLES) {
                            utteranceChunks.add(copy)
                            utteranceSamples += copy.size
                        }
                        if (isSpeech) {
                            quietFrames = 0
                        } else {
                            quietFrames++
                        }

                        if (quietFrames >= END_SILENCE_FRAMES || utteranceSamples >= MAX_UTTERANCE_SAMPLES) {
                            val totalSamples = utteranceSamples
                            val allSamples = FloatArray(totalSamples)
                            var pos = 0
                            for (part in utteranceChunks) {
                                val toCopy = (part.size).coerceAtMost(totalSamples - pos)
                                if (toCopy <= 0) break
                                System.arraycopy(part, 0, allSamples, pos, toCopy)
                                pos += toCopy
                            }

                            capturing = false
                            quietFrames = 0
                            utteranceChunks.clear()
                            utteranceSamples = 0
                            preRoll.clear()
                            vad.reset()

                            if (allSamples.size < MIN_SPEECH_SAMPLES ||
                                isPaused.get() ||
                                isDestroyedFlag.get() ||
                                KakiVoiceStack.duplexAudio.isActive ||
                                KakiVoiceStack.audioPlayer.isPlaying
                            ) {
                                continue
                            }

                            val now = System.currentTimeMillis()
                            if (now - lastTriggerMs < 2500L) {
                                continue
                            }

                            val transcript = KakiVoiceStack.duplexAudio.transcribeBuffer(allSamples, SAMPLE_RATE)
                            val res = WakeWordMatcher.match(transcript, prefs.agentName, prefs.wakeAliases)
                            Log.i(TAG, "[KakiWake] Heard=\"$transcript\" matched=${res.matched} prompt=\"${res.remainingPrompt}\"")

                            if (res.matched &&
                                !isPaused.get() &&
                                !isDestroyedFlag.get() &&
                                !KakiVoiceStack.duplexAudio.isActive &&
                                !KakiVoiceStack.audioPlayer.isPlaying
                            ) {
                                lastTriggerMs = System.currentTimeMillis()
                                matchedPrompt = res.remainingPrompt
                                isPaused.set(true)
                                break
                            }
                        }
                    }
                }
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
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
                try {
                    vad.release()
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
        t?.interrupt()
        if (t != null && t !== Thread.currentThread()) {
            try {
                t.join(600L)
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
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

    companion object {
        private const val TAG = "KakiWake"
        private const val LEGACY_CHANNEL_ID = "kaki_wake_word"
        const val CHANNEL_ID = "kaki_wake_word_min"
        const val NOTIFICATION_ID = 1001

        private const val SAMPLE_RATE = 16000
        private const val FRAME_SAMPLES = 512                              // 32ms frames (Silero VAD window)
        private const val PRE_ROLL_FRAMES = 15                             // 480ms pre-roll
        private const val END_SILENCE_FRAMES = 20                          // 640ms end-of-utterance silence
        private const val MAX_UTTERANCE_SAMPLES = (SAMPLE_RATE * 45) / 10  // 4.5s max wake utterance
        private const val MIN_SPEECH_SAMPLES = SAMPLE_RATE / 4             // 250ms minimum utterance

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
