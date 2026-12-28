package com.kaki.agent

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.media.AudioManager
import android.media.ToneGenerator
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import androidx.core.content.ContextCompat
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import java.util.Locale
import java.util.UUID

/**
 * Runs a persistent multi-turn voice conversation (listen -> think -> speak -> standby/follow-up)
 * directly inside the bottom accessibility overlay over ANY app. Stays alive across turns and
 * errors until the user taps ✕ (or after 20s idle in standby).
 */
object OverlayVoiceController {

    private const val IDLE_CLOSE_MS = 20000L
    private const val MAX_AUTO_FOLLOWUPS = 8
    private const val ECHO_GUARD_MS = 1800L
    private const val FOLLOW_UP_DELAY_MS = 350L

    private val mainHandler = Handler(Looper.getMainLooper())
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private val sessionId = UUID.randomUUID().toString().replace("-", "")

    @Volatile
    private var active = false
    @Volatile
    private var isGenerating = false
    @Volatile
    private var isSpeaking = false
    @Volatile
    private var isListening = false

    private var appContext: Context? = null
    private var recognizer: SpeechRecognizer? = null
    private val smartRecorder = SmartVoiceRecorder()
    private var transcribeJob: Job? = null
    private var audioPlayer: PcmAudioPlayer? = null
    private var streamJob: Job? = null
    private var lastPartial = ""
    private var lastReplyText = ""
    private var lastSpeechEndedMs = 0L
    private var lastUserWasGoodbye = false
    private var followUpCount = 0
    private var bareWakeRetries = 0
    private var idleCloseRunnable: Runnable? = null

    fun isActive(): Boolean = active

    fun startVoiceTurn(context: Context, initialPrompt: String = "") {
        val ctx = context.applicationContext
        appContext = ctx
        mainHandler.post {
            cleanupLocked(ctx, resumeWake = false, hidePill = false)
            active = true
            lastPartial = ""
            lastReplyText = ""
            lastSpeechEndedMs = 0L
            lastUserWasGoodbye = false
            followUpCount = 0
            bareWakeRetries = 0
            FloatingBubbleController.init(ctx)

            if (Prefs(ctx).wakeWordEnabled) {
                WakeWordService.sendAction(ctx, WakeWordService.ACTION_PAUSE)
            }

            AgentUiBus.onBubbleDismiss = { cancel(ctx) }
            AgentUiBus.onBubbleTap = {
                mainHandler.post {
                    cancelIdleClose()
                    when {
                        isSpeaking || isGenerating -> {
                            stopPlaybackAndStreamLocked()
                            enterStandbyLocked(ctx, "Stopped · tap to speak")
                        }
                        isListening && (smartRecorder.isRecording || lastPartial.isNotBlank()) -> finishListeningEarly(ctx)
                        isListening -> {
                            stopRecognizerLocked()
                            isListening = false
                            enterStandbyLocked(ctx, "Paused · tap to speak")
                        }
                        else -> startListeningLocked(ctx)
                    }
                }
            }

            val cleanInitial = initialPrompt.trim()
            if (cleanInitial.isNotEmpty()) {
                sendPromptLocked(ctx, cleanInitial)
                return@post
            }

            if (ContextCompat.checkSelfPermission(ctx, Manifest.permission.RECORD_AUDIO)
                != PackageManager.PERMISSION_GRANTED
            ) {
                AgentUiBus.update(AgentVisualState.STANDBY, "Mic permission needed")
                scheduleIdleClose(ctx, 4000L)
                return@post
            }

            if (!SpeechRecognizer.isRecognitionAvailable(ctx)) {
                AgentUiBus.update(AgentVisualState.STANDBY, "Speech unavailable")
                scheduleIdleClose(ctx, 4000L)
                return@post
            }

            playWakeTone()
            // Give any just-stopped wake-word AudioRecord time to release cleanly.
            AgentUiBus.update(AgentVisualState.LISTENING, "Listening...")
            mainHandler.postDelayed({
                if (active && !isGenerating && !isSpeaking) {
                    startListeningLocked(ctx)
                }
            }, 220L)
        }
    }

    fun cancel(context: Context) {
        val ctx = context.applicationContext
        mainHandler.post {
            cleanupLocked(ctx, resumeWake = true, hidePill = true)
        }
    }

    private fun finish(context: Context) {
        val ctx = context.applicationContext
        mainHandler.post {
            cleanupLocked(ctx, resumeWake = true, hidePill = true)
        }
    }

    private fun scheduleIdleClose(ctx: Context, delayMs: Long = IDLE_CLOSE_MS) {
        cancelIdleClose()
        val r = Runnable {
            if (active && !isListening && !isGenerating && !isSpeaking) {
                finish(ctx)
            }
        }
        idleCloseRunnable = r
        mainHandler.postDelayed(r, delayMs)
    }

    private fun cancelIdleClose() {
        idleCloseRunnable?.let { mainHandler.removeCallbacks(it) }
        idleCloseRunnable = null
    }

    private fun enterStandbyLocked(ctx: Context, status: String) {
        AgentUiBus.update(AgentVisualState.STANDBY, status)
        scheduleIdleClose(ctx, IDLE_CLOSE_MS)
    }

    private fun playWakeTone() {
        try {
            val tone = ToneGenerator(AudioManager.STREAM_NOTIFICATION, 75)
            tone.startTone(ToneGenerator.TONE_PROP_BEEP, 100)
            mainHandler.postDelayed({
                try {
                    tone.release()
                } catch (_: Exception) {
                }
            }, 220L)
        } catch (_: Exception) {
        }
    }

    private fun isBareWakePhrase(ctx: Context, text: String): Boolean {
        val cleaned = text.lowercase().trim(' ', ',', '.', '?', '!')
        if (cleaned.isEmpty()) return false
        return Prefs(ctx).wakeTriggers().any { it.lowercase().trim() == cleaned }
    }

    private fun isGoodbyePhrase(text: String): Boolean {
        val cleaned = text.lowercase().trim(' ', ',', '.', '?', '!')
        if (cleaned.isEmpty()) return false
        val endings = listOf(
            "thanks", "thank you", "stop", "bye", "goodbye", "close",
            "done", "never mind", "nevermind", "that's all", "thats all", "cancel",
        )
        return endings.any { cleaned == it || cleaned.endsWith(" $it") }
    }

    private fun isLikelySelfEcho(text: String): Boolean {
        val elapsed = System.currentTimeMillis() - lastSpeechEndedMs
        if (lastSpeechEndedMs == 0L || elapsed >= ECHO_GUARD_MS) return false
        val cleanText = text.lowercase().replace(Regex("[^a-z0-9\\s]"), " ")
            .replace(Regex("\\s+"), " ").trim()
        if (cleanText.isEmpty() || cleanText.length > 40) return false
        val cleanReply = lastReplyText.lowercase().replace(Regex("[^a-z0-9\\s]"), " ")
            .replace(Regex("\\s+"), " ").trim().takeLast(100)
        return cleanReply.isNotEmpty() && cleanReply.contains(cleanText)
    }

    private fun finishListeningEarly(ctx: Context) {
        if (smartRecorder.isRecording) {
            AgentUiBus.update(AgentVisualState.THINKING, "Transcribing...")
            smartRecorder.stopAndFinalize()
            return
        }
        val pending = lastPartial.trim()
        stopRecognizerLocked()
        isListening = false
        lastPartial = ""
        if (pending.isEmpty()) {
            enterStandbyLocked(ctx, "Tap to speak · ✕ to close")
        } else if (isLikelySelfEcho(pending)) {
            enterStandbyLocked(ctx, "Tap to speak · ✕ to close")
        } else if (isBareWakePhrase(ctx, pending) && bareWakeRetries < 1) {
            bareWakeRetries++
            startListeningLocked(ctx)
        } else {
            lastUserWasGoodbye = isGoodbyePhrase(pending)
            followUpCount = 0
            sendPromptLocked(ctx, pending)
        }
    }

    private fun startListeningLocked(ctx: Context) {
        cancelIdleClose()
        stopPlaybackAndStreamLocked()
        stopRecognizerLocked()
        isListening = true
        lastPartial = ""
        AgentUiBus.update(AgentVisualState.LISTENING, "Listening...")
        AgentUiBus.updatePartial("")

        smartRecorder.start(
            onLevel = { lvl ->
                if (active && isListening) AgentUiBus.updateVoiceLevel(lvl)
            },
            onHearingSpeech = {
                if (active && isListening) {
                    AgentUiBus.update(AgentVisualState.LISTENING, "Hearing voice...")
                }
            },
            onFinished = { wavBytes ->
                AgentUiBus.updateVoiceLevel(0f)
                if (!active) return@start
                isListening = false
                if (wavBytes == null || wavBytes.isEmpty()) {
                    enterStandbyLocked(ctx, "Tap to speak · ✕ to close")
                    return@start
                }
                AgentUiBus.update(AgentVisualState.THINKING, "Transcribing...")
                transcribeJob = scope.launch {
                    val res = KakiClient.transcribeAudio(Prefs(ctx).serverUrl, wavBytes)
                    transcribeJob = null
                    if (!active) return@launch
                    val text = res.getOrNull()?.trim().orEmpty()
                    if (res.isFailure) {
                        enterStandbyLocked(ctx, "Transcribe failed · tap to retry")
                    } else if (text.isEmpty() || isLikelySelfEcho(text)) {
                        enterStandbyLocked(ctx, "Tap to speak · ✕ to close")
                    } else if (isBareWakePhrase(ctx, text) && bareWakeRetries < 1) {
                        bareWakeRetries++
                        startListeningLocked(ctx)
                    } else {
                        lastUserWasGoodbye = isGoodbyePhrase(text)
                        followUpCount = 0
                        sendPromptLocked(ctx, text)
                    }
                }
            },
            onInitFailed = {
                startFallbackRecognizerLocked(ctx)
            },
        )
    }

    private fun startFallbackRecognizerLocked(ctx: Context) {
        try {
            val sr = SpeechRecognizer.createSpeechRecognizer(ctx)
            sr.setRecognitionListener(createListener(ctx))
            recognizer = sr

            val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
                putExtra(
                    RecognizerIntent.EXTRA_LANGUAGE_MODEL,
                    RecognizerIntent.LANGUAGE_MODEL_FREE_FORM,
                )
                putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
                putExtra(RecognizerIntent.EXTRA_LANGUAGE, Locale.getDefault().toLanguageTag())
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                    putExtra(
                        RecognizerIntent.EXTRA_BIASING_STRINGS,
                        arrayListOf(
                            "podman", "sudo", "passwordless", "backend", "frontend",
                            "dashboard.js", "xdotool", "Tailscale", "Playwright",
                            "GitHub", "APK", "Kaki", "jasmine",
                        ),
                    )
                    putExtra(RecognizerIntent.EXTRA_ENABLE_LANGUAGE_DETECTION, true)
                    putExtra(
                        RecognizerIntent.EXTRA_ENABLE_LANGUAGE_SWITCH,
                        RecognizerIntent.LANGUAGE_SWITCH_BALANCED,
                    )
                    putExtra(
                        RecognizerIntent.EXTRA_LANGUAGE_SWITCH_ALLOWED_LANGUAGES,
                        arrayListOf("en-US", "en-IN", "te-IN", "hi-IN"),
                    )
                }
                putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS, 1150L)
                putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_POSSIBLY_COMPLETE_SILENCE_LENGTH_MILLIS, 950L)
                putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_MINIMUM_LENGTH_MILLIS, 2200L)
                putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 1)
            }
            sr.startListening(intent)
        } catch (e: Exception) {
            isListening = false
            stopRecognizerLocked()
            enterStandbyLocked(ctx, "Mic error — tap to retry")
        }
    }

    private fun createListener(ctx: Context) = object : RecognitionListener {
        override fun onReadyForSpeech(params: Bundle?) {
            if (active && !isGenerating && !isSpeaking) {
                AgentUiBus.update(AgentVisualState.LISTENING, "Listening...")
            }
        }

        override fun onBeginningOfSpeech() {}

        override fun onRmsChanged(rmsdB: Float) {
            if (active && isListening) {
                AgentUiBus.updateVoiceLevel(((rmsdB + 2f) / 12f).coerceIn(0f, 1f))
            }
        }

        override fun onBufferReceived(buffer: ByteArray?) {}

        override fun onEndOfSpeech() {
            AgentUiBus.updateVoiceLevel(0f)
        }

        override fun onError(error: Int) {
            AgentUiBus.updateVoiceLevel(0f)
            if (!active) return
            val pending = lastPartial.trim()
            stopRecognizerLocked()
            isListening = false
            lastPartial = ""
            if (pending.isNotEmpty() &&
                (error == SpeechRecognizer.ERROR_NO_MATCH || error == SpeechRecognizer.ERROR_SPEECH_TIMEOUT)
            ) {
                if (isLikelySelfEcho(pending)) {
                    enterStandbyLocked(ctx, "Tap to speak · ✕ to close")
                } else if (isBareWakePhrase(ctx, pending) && bareWakeRetries < 1) {
                    bareWakeRetries++
                    startListeningLocked(ctx)
                } else {
                    lastUserWasGoodbye = isGoodbyePhrase(pending)
                    followUpCount = 0
                    sendPromptLocked(ctx, pending)
                }
            } else {
                val msg = when (error) {
                    SpeechRecognizer.ERROR_NO_MATCH,
                    SpeechRecognizer.ERROR_SPEECH_TIMEOUT,
                    -> "Tap to speak · ✕ to close"
                    SpeechRecognizer.ERROR_RECOGNIZER_BUSY -> "Mic busy — tap to retry"
                    else -> "Mic error ($error) — tap to retry"
                }
                enterStandbyLocked(ctx, msg)
            }
        }

        override fun onResults(results: Bundle?) {
            AgentUiBus.updateVoiceLevel(0f)
            if (!active) return
            val text = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                ?.firstOrNull()?.trim().orEmpty()
                .ifEmpty { lastPartial.trim() }
            stopRecognizerLocked()
            isListening = false
            lastPartial = ""
            if (text.isEmpty() || isLikelySelfEcho(text)) {
                enterStandbyLocked(ctx, "Tap to speak · ✕ to close")
            } else if (isBareWakePhrase(ctx, text) && bareWakeRetries < 1) {
                bareWakeRetries++
                startListeningLocked(ctx)
            } else {
                lastUserWasGoodbye = isGoodbyePhrase(text)
                followUpCount = 0
                sendPromptLocked(ctx, text)
            }
        }

        override fun onPartialResults(partialResults: Bundle?) {
            if (!active || isGenerating || isSpeaking) return
            val partial = partialResults?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                ?.firstOrNull()?.trim().orEmpty()
            if (partial.isNotEmpty()) {
                lastPartial = partial
                AgentUiBus.updatePartial(partial)
            }
        }

        override fun onEvent(eventType: Int, params: Bundle?) {}
    }

    private fun afterReplyFinishedLocked(ctx: Context) {
        if (!active) return
        lastSpeechEndedMs = System.currentTimeMillis()
        if (!lastUserWasGoodbye && followUpCount < MAX_AUTO_FOLLOWUPS) {
            followUpCount++
            AgentUiBus.update(AgentVisualState.STANDBY, "Listening next...")
            mainHandler.postDelayed({
                if (active && !isGenerating && !isSpeaking && !isListening) {
                    startListeningLocked(ctx)
                }
            }, FOLLOW_UP_DELAY_MS)
        } else {
            enterStandbyLocked(ctx, "Tap to speak · ✕ to close")
        }
    }

    private fun sendPromptLocked(ctx: Context, prompt: String) {
        cancelIdleClose()
        stopRecognizerLocked()
        stopPlaybackAndStreamLocked()
        isListening = false
        lastReplyText = ""

        val player = PcmAudioPlayer(24000) { playing ->
            mainHandler.post {
                if (!active) return@post
                isSpeaking = playing
                if (playing) {
                    AgentUiBus.update(AgentVisualState.SPEAKING, "Speaking...")
                } else if (!isGenerating) {
                    afterReplyFinishedLocked(ctx)
                }
            }
        }
        audioPlayer = player

        isGenerating = true
        AgentUiBus.update(AgentVisualState.THINKING, "Thinking...")
        AgentUiBus.updatePartial(prompt)

        val replyBuilder = StringBuilder()
        val prefs = Prefs(ctx)

        streamJob = scope.launch {
            KakiClient.streamChat(
                serverUrl = prefs.serverUrl,
                text = prompt,
                sessionId = sessionId,
                onText = { chunk ->
                    mainHandler.post {
                        if (!active) return@post
                        if (replyBuilder.isNotEmpty()) replyBuilder.append(' ')
                        replyBuilder.append(chunk)
                        val full = replyBuilder.toString().trim()
                        lastReplyText = full
                        AgentUiBus.updatePartial(
                            if (full.length > 180) "..." + full.takeLast(177) else full,
                        )
                    }
                },
                onAudio = { pcm, sr ->
                    if (active) player.enqueue(pcm, sr)
                },
                onError = { msg ->
                    mainHandler.post {
                        if (!active) return@post
                        isGenerating = false
                        player.markStreamDone()
                        AgentUiBus.updatePartial(msg.ifBlank { "Request failed" })
                        enterStandbyLocked(ctx, "Error · tap to retry")
                    }
                },
                onDone = {
                    mainHandler.post {
                        if (!active) return@post
                        isGenerating = false
                        player.markStreamDone()
                        if (!isSpeaking) {
                            afterReplyFinishedLocked(ctx)
                        }
                    }
                },
                onStatus = { status ->
                    mainHandler.post {
                        if (active && isGenerating && !isSpeaking) {
                            AgentUiBus.update(AgentVisualState.ACTING, status)
                        }
                    }
                },
            )
        }
    }

    private fun stopRecognizerLocked() {
        transcribeJob?.cancel()
        transcribeJob = null
        smartRecorder.cancel()
        try {
            recognizer?.stopListening()
            recognizer?.cancel()
            recognizer?.destroy()
        } catch (_: Exception) {
        }
        recognizer = null
    }

    private fun stopPlaybackAndStreamLocked() {
        streamJob?.cancel()
        streamJob = null
        isGenerating = false
        isSpeaking = false
        audioPlayer?.stop()
        audioPlayer?.release()
        audioPlayer = null
    }

    private fun cleanupLocked(ctx: Context, resumeWake: Boolean, hidePill: Boolean) {
        active = false
        cancelIdleClose()
        isListening = false
        lastPartial = ""
        lastReplyText = ""
        followUpCount = 0
        bareWakeRetries = 0

        stopRecognizerLocked()
        stopPlaybackAndStreamLocked()

        if (hidePill) {
            AgentUiBus.onBubbleTap = null
            AgentUiBus.onBubbleDismiss = null
            AgentUiBus.update(AgentVisualState.HIDDEN, "")
        }

        if (resumeWake && Prefs(ctx).wakeWordEnabled && !AgentUiBus.appInForeground) {
            WakeWordService.sendAction(ctx, WakeWordService.ACTION_RESUME)
        }
    }
}
