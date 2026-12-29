package com.kaki.agent

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioManager
import android.media.ToneGenerator
import android.os.Handler
import android.os.Looper
import androidx.core.content.ContextCompat
import com.kaki.agent.audio.ClauseChunker
import com.kaki.agent.audio.DuplexAudioEngine
import com.kaki.agent.cognition.AppraisalEngine
import com.kaki.agent.cognition.BehavioralSignals
import com.kaki.agent.llm.DirectGeminiClient
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import java.util.UUID

/**
 * Persistent multi-turn overlay voice controller powered exclusively by on-device
 * [KakiVoiceStack] (Silero VAD v5 + Streaming Zipformer-20M INT8 + Kokoro-82M INT8
 * + expectation-vs-outcome EMA/OCC appraisal engine). Zero fallbacks.
 */
object OverlayVoiceController {

    private const val IDLE_CLOSE_MS = 20000L
    private const val MAX_AUTO_FOLLOWUPS = 8
    private const val FOLLOW_UP_DELAY_MS = 220L

    private val mainHandler = Handler(Looper.getMainLooper())
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private val sessionId = UUID.randomUUID().toString().replace("-", "")

    @Volatile
    private var active = false
    @Volatile
    private var isGenerating = false
    @Volatile
    private var isListening = false
    @Volatile
    private var pendingBargeIn = false
    @Volatile
    private var pendingBargeInRatio = 1.0f

    private var streamJob: Job? = null
    private var initJob: Job? = null
    private var lastPartial = ""
    private var lastUserWasGoodbye = false
    private var followUpCount = 0
    private var idleCloseRunnable: Runnable? = null

    fun isActive(): Boolean = active

    fun startVoiceTurn(context: Context, initialPrompt: String = "") {
        val ctx = context.applicationContext
        mainHandler.post {
            cleanupLocked(ctx, resumeWake = false, hidePill = false)
            active = true
            lastPartial = ""
            lastUserWasGoodbye = false
            followUpCount = 0
            FloatingBubbleController.init(ctx)

            if (Prefs(ctx).wakeWordEnabled) {
                WakeWordService.sendAction(ctx, WakeWordService.ACTION_PAUSE)
            }

            AgentUiBus.onBubbleDismiss = { cancel(ctx) }
            AgentUiBus.onBubbleTap = {
                mainHandler.post {
                    cancelIdleClose()
                    when {
                        isGenerating || (KakiVoiceStack.ready && KakiVoiceStack.audioPlayer.isPlaying) -> {
                            stopPlaybackAndStreamLocked()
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
                    pendingBargeInRatio = KakiVoiceStack.kokoroTts.playbackProgressRatio()
                    stopPlaybackAndStreamLocked()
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
        stopPlaybackAndStreamLocked()
        isListening = false
        isGenerating = true
        AgentUiBus.update(AgentVisualState.THINKING, "Thinking...")
        AgentUiBus.updatePartial(prompt)

        val prefs = Prefs(ctx)
        val turnGen = KakiVoiceStack.kokoroTts.startNewTurn()
        val prosody = KakiVoiceStack.appraisalEngine.toKokoroProsody(
            prefs.kokoroBaseSpeed,
            prefs.kokoroSpeakerId,
        )
        val appraisalBlock = KakiVoiceStack.appraisalEngine.buildSystemContextBlock()
        val history = KakiVoiceStack.cognitionStore.recentTurns(12)
        KakiVoiceStack.cognitionStore.appendTurn(isUser = true, text = prompt)

        if (prefs.standaloneMode && prefs.geminiApiKey.isBlank()) {
            isGenerating = false
            enterStandbyLocked(ctx, "Add Gemini API Key in Settings")
            return
        }

        // Keep duplex mic armed only when opt-in AEC barge-in is enabled.
        if (prefs.bargeInEnabled) {
            startListeningLocked(ctx)
        }

        val useLaptop = !prefs.standaloneMode || prefs.laptopBridgeEnabled
        if (!useLaptop || prefs.standaloneMode) {
            streamJob = scope.launch {
                DirectGeminiClient.streamReply(
                    apiKey = prefs.geminiApiKey,
                    model = prefs.geminiModel,
                    agentName = prefs.agentName,
                    userText = prompt,
                    history = history,
                    appraisalBlock = appraisalBlock,
                    onVisibleText = { text ->
                        mainHandler.post {
                            if (active) {
                                AgentUiBus.updatePartial(
                                    if (text.length > 180) "..." + text.takeLast(177) else text,
                                )
                            }
                        }
                    },
                    onSpeakClause = { clause ->
                        if (active) {
                            mainHandler.post {
                                if (active) AgentUiBus.update(AgentVisualState.SPEAKING, "Speaking...")
                            }
                            KakiVoiceStack.kokoroTts.enqueueClause(clause, prosody, turnGen)
                        }
                    },
                    onError = { msg ->
                        mainHandler.post {
                            if (!active) return@post
                            isGenerating = false
                            KakiVoiceStack.kokoroTts.finishTurn(turnGen)
                            val rep = KakiVoiceStack.appraisalEngine.evaluateTurn(
                                BehavioralSignals(bargedIn = bargedIn, toolOrApiError = true),
                                null,
                                System.currentTimeMillis(),
                            )
                            KakiVoiceStack.cognitionStore.saveState(rep.updatedState)
                            AgentUiBus.updatePartial(msg)
                            enterStandbyLocked(ctx, "Error · tap to retry")
                        }
                    },
                    onComplete = { result ->
                        mainHandler.post {
                            if (!active) return@post
                            isGenerating = false
                            KakiVoiceStack.kokoroTts.finishTurn(turnGen)
                            KakiVoiceStack.cognitionStore.appendTurn(isUser = false, text = result.spokenText)
                            val rep = KakiVoiceStack.appraisalEngine.evaluateTurn(
                                BehavioralSignals(
                                    bargedIn = bargedIn,
                                    bargeInProgressRatio = pendingBargeInRatio,
                                    turnLatencyMs = result.latencyMs,
                                    userPauseBeforeSpeakMs = pauseMs,
                                ),
                                result.evaluation,
                                System.currentTimeMillis(),
                            )
                            KakiVoiceStack.cognitionStore.saveState(rep.updatedState)
                            KakiVoiceStack.cognitionStore.recordTrace(
                                System.currentTimeMillis(), prompt, result.spokenText, rep, bargedIn,
                            )
                            if (!lastUserWasGoodbye && followUpCount < MAX_AUTO_FOLLOWUPS) {
                                followUpCount++
                                if (!isListening) {
                                    mainHandler.postDelayed({
                                        if (active && !isListening) startListeningLocked(ctx)
                                    }, FOLLOW_UP_DELAY_MS)
                                }
                            } else {
                                enterStandbyLocked(ctx, "Tap to speak · ✕ to close")
                            }
                        }
                    },
                )
            }
        } else {
            // Optional laptop bridge: text streamed from laptop, spoken locally via Kokoro.
            val chunker = ClauseChunker()
            val fullRaw = StringBuilder()
            streamJob = scope.launch {
                KakiClient.streamChat(
                    serverUrl = prefs.serverUrl,
                    text = prompt,
                    sessionId = sessionId,
                    onText = { chunk ->
                        val delta = if (fullRaw.isEmpty()) chunk else " $chunk"
                        fullRaw.append(delta)
                        val clauses = chunker.push(delta)
                        for (c in clauses) {
                            KakiVoiceStack.kokoroTts.enqueueClause(c, prosody, turnGen)
                        }
                        mainHandler.post {
                            if (active) {
                                val vis = fullRaw.toString()
                                AgentUiBus.update(AgentVisualState.SPEAKING, "Speaking...")
                                AgentUiBus.updatePartial(if (vis.length > 180) "..." + vis.takeLast(177) else vis)
                            }
                        }
                    },
                    onAudio = { _, _ -> /* Ignored: TTS runs strictly on-device via Kokoro-82M */ },
                    onError = { msg ->
                        mainHandler.post {
                            if (!active) return@post
                            isGenerating = false
                            KakiVoiceStack.kokoroTts.finishTurn(turnGen)
                            AgentUiBus.updatePartial(msg)
                            enterStandbyLocked(ctx, "Bridge error")
                        }
                    },
                    onDone = {
                        for (c in chunker.finish()) {
                            KakiVoiceStack.kokoroTts.enqueueClause(c, prosody, turnGen)
                        }
                        mainHandler.post {
                            if (!active) return@post
                            isGenerating = false
                            KakiVoiceStack.kokoroTts.finishTurn(turnGen)
                            val (spoken, eval) = AppraisalEngine.parseAndStripAppraisalTrailer(fullRaw.toString())
                            KakiVoiceStack.cognitionStore.appendTurn(isUser = false, text = spoken)
                            val rep = KakiVoiceStack.appraisalEngine.evaluateTurn(
                                BehavioralSignals(bargedIn = bargedIn, userPauseBeforeSpeakMs = pauseMs),
                                eval,
                                System.currentTimeMillis(),
                            )
                            KakiVoiceStack.cognitionStore.saveState(rep.updatedState)
                            if (!isListening && !lastUserWasGoodbye && followUpCount < MAX_AUTO_FOLLOWUPS) {
                                followUpCount++
                                startListeningLocked(ctx)
                            }
                        }
                    },
                )
            }
        }
    }

    private fun stopPlaybackAndStreamLocked() {
        streamJob?.cancel()
        streamJob = null
        isGenerating = false
        if (KakiVoiceStack.ready) {
            KakiVoiceStack.kokoroTts.cancel()
        }
    }

    private fun cleanupLocked(ctx: Context, resumeWake: Boolean, hidePill: Boolean) {
        active = false
        initJob?.cancel()
        initJob = null
        cancelIdleClose()
        isListening = false
        lastPartial = ""
        followUpCount = 0
        pendingBargeIn = false

        if (KakiVoiceStack.ready) {
            KakiVoiceStack.duplexAudio.stop()
        }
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
