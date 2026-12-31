package com.kaki.agent

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioManager
import android.media.ToneGenerator
import android.os.Handler
import android.os.Looper
import androidx.core.content.ContextCompat
import com.kaki.agent.audio.DuplexAudioEngine
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch

/**
 * Persistent multi-turn overlay voice controller powered by on-device [KakiVoiceStack]
 * and routed directly through [KakiAgentService].
 */
object OverlayVoiceController {

    private const val IDLE_CLOSE_MS = 20000L
    private const val MAX_AUTO_FOLLOWUPS = 8
    private const val FOLLOW_UP_DELAY_MS = 220L

    private val mainHandler = Handler(Looper.getMainLooper())
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)

    @Volatile
    private var active = false
    @Volatile
    private var isGenerating = false
    @Volatile
    private var isListening = false
    @Volatile
    private var awaitingServiceTurn = false
    @Volatile
    private var pendingBargeIn = false

    private var initJob: Job? = null
    private var followUpWatchJob: Job? = null
    private var lastPartial = ""
    private var lastUserWasGoodbye = false
    private var followUpCount = 0
    private var idleCloseRunnable: Runnable? = null
    private var snapshotListenerRegistered = false

    private val snapshotListener: (AgentRunSnapshot) -> Unit = { snap ->
        if (active && awaitingServiceTurn && !isListening) {
            when {
                snap.isSpeaking -> {
                    AgentUiBus.update(
                        AgentVisualState.SPEAKING,
                        if (snap.stepCount > 0) "Speaking · Step ${snap.stepCount}" else "Speaking...",
                    )
                }
                snap.isRunning -> {
                    val label = if (snap.stepCount > 0 && !snap.statusLabel.contains("step", ignoreCase = true)) {
                        "Step ${snap.stepCount} · ${snap.statusLabel.ifBlank { "Working..." }}"
                    } else {
                        snap.statusLabel.ifBlank { "Thinking..." }
                    }
                    AgentUiBus.update(AgentVisualState.THINKING, label)
                }
            }
            val latestAssistant = snap.turns.lastOrNull { !it.isUser }?.text.orEmpty()
            if (latestAssistant.isNotBlank() && (snap.isRunning || snap.isSpeaking)) {
                AgentUiBus.updatePartial(
                    if (latestAssistant.length > 180) "..." + latestAssistant.takeLast(177) else latestAssistant,
                )
            }
        }
    }

    private fun registerSnapshotListener() {
        if (!snapshotListenerRegistered) {
            snapshotListenerRegistered = true
            KakiAgentService.addSnapshotListener(snapshotListener)
        }
    }

    private fun unregisterSnapshotListener() {
        if (snapshotListenerRegistered) {
            snapshotListenerRegistered = false
            KakiAgentService.removeSnapshotListener(snapshotListener)
        }
    }

    fun isActive(): Boolean = active

    fun startVoiceTurn(context: Context, initialPrompt: String = "") {
        val ctx = context.applicationContext
        mainHandler.post {
            cleanupLocked(ctx, resumeWake = false, hidePill = false)
            active = true
            lastPartial = ""
            lastUserWasGoodbye = false
            followUpCount = 0
            awaitingServiceTurn = false
            FloatingBubbleController.init(ctx)
            registerSnapshotListener()

            if (Prefs(ctx).wakeWordEnabled) {
                WakeWordService.sendAction(ctx, WakeWordService.ACTION_PAUSE)
            }

            AgentUiBus.onBubbleDismiss = { cancel(ctx) }
            AgentUiBus.onBubbleTap = {
                mainHandler.post {
                    cancelIdleClose()
                    val snap = KakiAgentService.currentSnapshot()
                    when {
                        isGenerating || snap.isRunning || snap.isSpeaking ||
                            (KakiVoiceStack.ready && KakiVoiceStack.audioPlayer.isPlaying) -> {
                            stopPlaybackAndStreamLocked(ctx)
                            enterStandbyLocked(ctx, "Stopped · tap to speak")
                        }
                        isListening && lastPartial.isNotBlank() && KakiVoiceStack.ready -> {
                            KakiVoiceStack.duplexAudio.finishTurnEarly()
                        }
                        isListening -> {
                            if (KakiVoiceStack.ready) KakiVoiceStack.duplexAudio.stop()
                            isListening = false
                            enterStandbyLocked(ctx, "Paused · tap to speak")
                        }
                        else -> startListeningLocked(ctx)
                    }
                }
            }

            if (ContextCompat.checkSelfPermission(ctx, Manifest.permission.RECORD_AUDIO)
                != PackageManager.PERMISSION_GRANTED
            ) {
                AgentUiBus.update(AgentVisualState.STANDBY, "Mic permission needed")
                scheduleIdleClose(ctx, 4000L)
                return@post
            }

            AgentUiBus.update(AgentVisualState.THINKING, "Loading on-device voice...")
            initJob = scope.launch {
                val res = KakiVoiceStack.ensureInitialized(ctx)
                if (!active) return@launch
                if (res.isFailure) {
                    enterStandbyLocked(ctx, "Voice init failed")
                    AgentUiBus.updatePartial(res.exceptionOrNull()?.message.orEmpty())
                    return@launch
                }
                val cleanInitial = initialPrompt.trim()
                if (cleanInitial.isNotEmpty()) {
                    sendPromptLocked(ctx, cleanInitial, bargedIn = false, pauseMs = 0L)
                } else {
                    playWakeTone()
                    startListeningLocked(ctx)
                }
            }
        }
    }

    fun cancel(context: Context) {
        val ctx = context.applicationContext
        mainHandler.post {
            cleanupLocked(ctx, resumeWake = true, hidePill = true)
        }
    }

    private fun scheduleIdleClose(ctx: Context, delayMs: Long = IDLE_CLOSE_MS) {
        cancelIdleClose()
        val r = Runnable {
            if (active && !isListening && !isGenerating &&
                (!KakiVoiceStack.ready || !KakiVoiceStack.audioPlayer.isPlaying)
            ) {
                cleanupLocked(ctx, resumeWake = true, hidePill = true)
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
            val tone = ToneGenerator(AudioManager.STREAM_NOTIFICATION, 70)
            tone.startTone(ToneGenerator.TONE_PROP_BEEP, 90)
            mainHandler.postDelayed({
                try {
                    tone.release()
                } catch (_: Exception) {
                }
            }, 200L)
        } catch (_: Exception) {
        }
    }

    private fun isGoodbyePhrase(text: String): Boolean {
        val cleaned = text.lowercase().trim(' ', ',', '.', '?', '!')
        if (cleaned.isEmpty()) return false
        val endings = listOf("thanks", "thank you", "stop", "bye", "goodbye", "close", "done", "cancel")
        return endings.any { cleaned == it || cleaned.endsWith(" $it") }
    }

    private fun startListeningLocked(ctx: Context) {
        if (!KakiVoiceStack.ready) return
        cancelIdleClose()
        isListening = true
        lastPartial = ""
        AgentUiBus.update(AgentVisualState.LISTENING, "Listening...")
        AgentUiBus.updatePartial("")
        val prefs = Prefs(ctx)

        KakiVoiceStack.duplexAudio.startListening(
            isAssistantSpeaking = {
                KakiVoiceStack.audioPlayer.isPlaying
            },
            bargeInEnabled = { prefs.bargeInEnabled },
            callbacks = object : DuplexAudioEngine.Callbacks {
                override fun onLevel(level: Float) {
                    if (active && isListening) AgentUiBus.updateVoiceLevel(level)
                }

                override fun onPartial(text: String) {
                    if (!active) return
                    lastPartial = text
                    AgentUiBus.updatePartial(text)
                }

                override fun onBargeIn() {
                    if (!active) return
                    pendingBargeIn = true
                    stopPlaybackAndStreamLocked(ctx)
                    AgentUiBus.update(AgentVisualState.LISTENING, "Listening...")
                }

                override fun onFinalTurn(text: String, bargedIn: Boolean, pauseBeforeSpeakMs: Long) {
                    if (!active) return
                    isListening = false
                    AgentUiBus.updateVoiceLevel(0f)
                    val clean = text.trim()
                    if (clean.isEmpty()) {
                        enterStandbyLocked(ctx, "Tap to speak · ✕ to close")
                        return
                    }
                    lastUserWasGoodbye = isGoodbyePhrase(clean)
                    val wasBarge = bargedIn || pendingBargeIn
                    pendingBargeIn = false
                    sendPromptLocked(ctx, clean, wasBarge, pauseBeforeSpeakMs)
                }

                override fun onError(message: String) {
                    if (!active) return
                    isListening = false
                    enterStandbyLocked(ctx, message.take(40))
                }
            },
        )
    }

    private fun sendPromptLocked(ctx: Context, prompt: String, bargedIn: Boolean, pauseMs: Long) {
        cancelIdleClose()
        followUpWatchJob?.cancel()
        followUpWatchJob = null
        isListening = false
        isGenerating = true
        awaitingServiceTurn = true
        AgentUiBus.update(AgentVisualState.THINKING, "Thinking...")
        AgentUiBus.updatePartial(prompt)

        val prefs = Prefs(ctx)
        if (prefs.standaloneMode && prefs.geminiApiKey.isBlank()) {
            isGenerating = false
            awaitingServiceTurn = false
            enterStandbyLocked(ctx, "Add Gemini API Key in Settings")
            return
        }

        // Keep duplex mic armed only when opt-in AEC barge-in is enabled.
        if (prefs.bargeInEnabled) {
            startListeningLocked(ctx)
        }

        KakiAgentService.submitPrompt(
            context = ctx,
            prompt = prompt,
            source = PromptSource.OVERLAY,
            bargedIn = bargedIn,
            pauseBeforeSpeakMs = pauseMs,
            onCompleted = { info ->
                mainHandler.post {
                    if (!active) return@post
                    isGenerating = false
                    awaitingServiceTurn = false
                    if (info.lastError.isNotBlank()) {
                        AgentUiBus.updatePartial(info.lastError)
                        enterStandbyLocked(ctx, "Error · tap to retry")
                        return@post
                    }
                    if (!lastUserWasGoodbye && !info.lastUserWasGoodbye && followUpCount < MAX_AUTO_FOLLOWUPS) {
                        watchForFollowUpAfterTts(ctx)
                    } else {
                        enterStandbyLocked(ctx, "Tap to speak · ✕ to close")
                    }
                }
            },
        )
    }

    private fun watchForFollowUpAfterTts(ctx: Context) {
        followUpWatchJob?.cancel()
        followUpWatchJob = scope.launch {
            while (isActive && active) {
                val snap = KakiAgentService.currentSnapshot()
                val audioBusy = KakiVoiceStack.ready && (
                    KakiVoiceStack.kokoroTts.isBusy ||
                        KakiVoiceStack.audioPlayer.hasPendingWork ||
                        KakiVoiceStack.audioPlayer.isPlaying
                    )
                if (!snap.isRunning && !snap.isSpeaking && !audioBusy) {
                    break
                }
                delay(60L)
            }
            if (!active) return@launch
            if (!isListening && !lastUserWasGoodbye && followUpCount < MAX_AUTO_FOLLOWUPS) {
                followUpCount++
                mainHandler.postDelayed({
                    if (active && !isListening) startListeningLocked(ctx)
                }, FOLLOW_UP_DELAY_MS)
            } else if (!isListening) {
                enterStandbyLocked(ctx, "Tap to speak · ✕ to close")
            }
        }
    }

    private fun stopPlaybackAndStreamLocked(ctx: Context) {
        followUpWatchJob?.cancel()
        followUpWatchJob = null
        isGenerating = false
        awaitingServiceTurn = false
        KakiAgentService.stopActiveTask(ctx)
    }

    private fun cleanupLocked(ctx: Context, resumeWake: Boolean, hidePill: Boolean) {
        active = false
        initJob?.cancel()
        initJob = null
        followUpWatchJob?.cancel()
        followUpWatchJob = null
        cancelIdleClose()
        unregisterSnapshotListener()
        isListening = false
        isGenerating = false
        awaitingServiceTurn = false
        lastPartial = ""
        followUpCount = 0
        pendingBargeIn = false

        if (KakiVoiceStack.ready) {
            KakiVoiceStack.duplexAudio.stop()
        }

        if (hidePill) {
            AgentUiBus.onBubbleTap = null
            AgentUiBus.onBubbleDismiss = null
            val snap = KakiAgentService.currentSnapshot()
            if (!snap.isRunning && !snap.isSpeaking) {
                AgentUiBus.update(AgentVisualState.HIDDEN, "")
            }
        }
        if (resumeWake && Prefs(ctx).wakeWordEnabled && !AgentUiBus.appInForeground) {
            WakeWordService.sendAction(ctx, WakeWordService.ACTION_RESUME)
        }
    }
}
