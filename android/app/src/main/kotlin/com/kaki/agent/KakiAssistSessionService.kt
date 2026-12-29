package com.kaki.agent

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.text.TextUtils
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.view.WindowInsets
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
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

class KakiAssistSessionService : android.service.voice.VoiceInteractionSessionService() {
    override fun onNewSession(args: Bundle?): android.service.voice.VoiceInteractionSession {
        return KakiAssistSession(this)
    }
}

private enum class SheetState { IDLE, LISTENING, THINKING, SPEAKING, ERROR }

/**
 * Native Android VoiceInteractionSession bottom sheet powered exclusively by on-device
 * [KakiVoiceStack] (Silero VAD v5 + Streaming Zipformer-20M INT8 + Kokoro-82M INT8
 * + EMA/OCC appraisal engine). Zero fallbacks.
 */
private class KakiAssistSession(
    private val ctx: Context,
) : android.service.voice.VoiceInteractionSession(ctx) {

    private val mainHandler = Handler(Looper.getMainLooper())
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private val sessionId = UUID.randomUUID().toString().replace("-", "")

    private var initJob: Job? = null
    private var streamJob: Job? = null

    private var isListening = false
    private var isGenerating = false
    private var isShown = false
    private var lastPartial = ""
    private var pendingBargeIn = false
    private var pendingBargeInRatio = 1.0f
    private var currentState = SheetState.IDLE

    private var cardBg: GradientDrawable? = null
    private var actionBg: GradientDrawable? = null
    private var orbView: MiniOrbView? = null
    private var titleView: TextView? = null
    private var bodyView: TextView? = null
    private var actionBtn: TextView? = null

    private val autoHideRunnable = Runnable {
        if (isShown && !isListening && !isGenerating &&
            (!KakiVoiceStack.ready || !KakiVoiceStack.audioPlayer.isPlaying)
        ) {
            hide()
        }
    }

    override fun onCreateContentView(): View {
        val root = FrameLayout(context).apply {
            layoutParams = FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.MATCH_PARENT,
            )
            setBackgroundColor(Color.TRANSPARENT)
            setOnClickListener {
                cancelTurn()
                hide()
            }
        }

        val bg = GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = dp(24f)
            setColor(Color.argb(242, 17, 18, 34))
            setStroke(dp(1.5f).toInt().coerceAtLeast(1), Color.argb(190, 0, 229, 255))
        }
        cardBg = bg

        val card = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            background = bg
            elevation = dp(12f)
            isClickable = true
            isFocusable = true
            setPadding(dp(18f).toInt(), dp(16f).toInt(), dp(18f).toInt(), dp(16f).toInt())
        }

        val header = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }

        val orb = MiniOrbView(context)
        orbView = orb
        val orbSize = dp(28f).toInt()
        header.addView(
            orb,
            LinearLayout.LayoutParams(orbSize, orbSize).apply { rightMargin = dp(10f).toInt() },
        )

        val title = TextView(context).apply {
            setTextColor(Color.WHITE)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
            setTypeface(typeface, Typeface.BOLD)
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
        }
        titleView = title
        header.addView(title, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))

        val openBtn = TextView(context).apply {
            text = "↗"
            gravity = Gravity.CENTER
            setTextColor(Color.argb(215, 255, 255, 255))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 17f)
            contentDescription = "Open app"
            val sz = dp(32f).toInt()
            minimumWidth = sz
            minimumHeight = sz
            setOnClickListener { openFullApp() }
        }
        header.addView(openBtn)

        val closeBtn = TextView(context).apply {
            text = "✕"
            gravity = Gravity.CENTER
            setTextColor(Color.argb(215, 255, 255, 255))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f)
            contentDescription = "Close"
            val sz = dp(32f).toInt()
            minimumWidth = sz
            minimumHeight = sz
            setOnClickListener {
                cancelTurn()
                hide()
            }
        }
        header.addView(closeBtn)
        card.addView(header)

        val body = TextView(context).apply {
            setTextColor(Color.WHITE)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f)
            maxLines = 6
            minLines = 1
            ellipsize = TextUtils.TruncateAt.END
            setLineSpacing(dp(2f), 1.0f)
            setPadding(0, dp(12f).toInt(), 0, dp(14f).toInt())
        }
        bodyView = body
        card.addView(body)

        val footer = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.END or Gravity.CENTER_VERTICAL
        }

        val btnBg = GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = dp(999f)
            setColor(Color.parseColor("#2A2C46"))
        }
        actionBg = btnBg

        val btn = TextView(context).apply {
            background = btnBg
            setTextColor(Color.WHITE)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            setTypeface(typeface, Typeface.BOLD)
            gravity = Gravity.CENTER
            setPadding(dp(16f).toInt(), dp(8f).toInt(), dp(16f).toInt(), dp(8f).toInt())
            setOnClickListener { onActionClicked() }
        }
        actionBtn = btn
        footer.addView(btn)
        card.addView(footer)

        val cardLp = FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT,
            FrameLayout.LayoutParams.WRAP_CONTENT,
            Gravity.BOTTOM,
        ).apply {
            leftMargin = dp(14f).toInt()
            rightMargin = dp(14f).toInt()
            bottomMargin = dp(28f).toInt()
        }
        root.addView(card, cardLp)

        root.setOnApplyWindowInsetsListener { _, insets ->
            val bottomInset = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                insets.getInsets(WindowInsets.Type.systemBars()).bottom
            } else {
                @Suppress("DEPRECATION")
                insets.systemWindowInsetBottom
            }
            val lp = card.layoutParams as FrameLayout.LayoutParams
            lp.bottomMargin = bottomInset + dp(16f).toInt()
            card.layoutParams = lp
            insets
        }

        renderState(SheetState.IDLE, "Ready", "")
        return root
    }

    override fun onShow(args: Bundle?, showFlags: Int) {
        super.onShow(args, showFlags)
        isShown = true
        mainHandler.removeCallbacks(autoHideRunnable)
        window?.window?.apply {
            setBackgroundDrawableResource(android.R.color.transparent)
            setDimAmount(0.22f)
        }
        if (OverlayVoiceController.isActive()) OverlayVoiceController.cancel(ctx)
        FloatingBubbleController.hide()
        if (Prefs(ctx).wakeWordEnabled) {
            WakeWordService.sendAction(ctx, WakeWordService.ACTION_PAUSE)
        }
        ensureAndListen()
    }

    override fun onHide() {
        isShown = false
        mainHandler.removeCallbacks(autoHideRunnable)
        cancelTurn()
        if (Prefs(ctx).wakeWordEnabled && !AgentUiBus.appInForeground) {
            WakeWordService.sendAction(ctx, WakeWordService.ACTION_RESUME)
        }
        super.onHide()
    }

    override fun onDestroy() {
        isShown = false
        mainHandler.removeCallbacksAndMessages(null)
        cancelTurn()
        super.onDestroy()
    }

    private fun ensureAndListen() {
        if (!hasMicPermission()) {
            renderState(
                SheetState.ERROR,
                "Mic permission needed",
                "Open the app once to grant microphone permission.",
                actionLabel = "Open App",
            )
            return
        }
        renderState(SheetState.THINKING, "Loading...", "Initializing on-device speech...")
        initJob = scope.launch {
            val res = KakiVoiceStack.ensureInitialized(ctx)
            if (!isShown) return@launch
            if (res.isFailure) {
                renderState(SheetState.ERROR, "Init error", res.exceptionOrNull()?.message.orEmpty())
                return@launch
            }
            startListening()
        }
    }

    private fun onActionClicked() {
        mainHandler.removeCallbacks(autoHideRunnable)
        if (!hasMicPermission()) {
            openFullApp()
            return
        }
        when (currentState) {
            SheetState.LISTENING -> {
                if (lastPartial.isNotBlank() && KakiVoiceStack.ready) {
                    KakiVoiceStack.duplexAudio.finishTurnEarly()
                } else {
                    if (KakiVoiceStack.ready) KakiVoiceStack.duplexAudio.stop()
                    isListening = false
                    renderState(SheetState.IDLE, "Paused", "Tap below when you're ready.")
                }
            }
            SheetState.THINKING, SheetState.SPEAKING -> {
                stopPlaybackAndStream()
                renderState(SheetState.IDLE, "Stopped", bodyView?.text?.toString().orEmpty())
            }
            SheetState.IDLE, SheetState.ERROR -> ensureAndListen()
        }
    }

    private fun openFullApp() {
        cancelTurn()
        val launch = Intent(ctx, MainActivity::class.java).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP)
        }
        try {
            ctx.startActivity(launch)
        } catch (_: Exception) {
        }
        hide()
    }

    private fun hasMicPermission(): Boolean =
        ContextCompat.checkSelfPermission(ctx, Manifest.permission.RECORD_AUDIO) ==
            PackageManager.PERMISSION_GRANTED

    private fun startListening() {
        if (!KakiVoiceStack.ready) return
        mainHandler.removeCallbacks(autoHideRunnable)
        isListening = true
        lastPartial = ""
        renderState(SheetState.LISTENING, "Listening...", "Speak now...")
        val prefs = Prefs(ctx)

        KakiVoiceStack.duplexAudio.startListening(
            isAssistantSpeaking = {
                KakiVoiceStack.audioPlayer.isPlaying
            },
            bargeInEnabled = { prefs.bargeInEnabled },
            callbacks = object : DuplexAudioEngine.Callbacks {
                override fun onLevel(level: Float) {
                    if (isShown && isListening) orbView?.setVoiceLevel(level)
                }

                override fun onPartial(text: String) {
                    if (!isShown) return
                    lastPartial = text
                    renderState(SheetState.LISTENING, "Listening...", text)
                }

                override fun onBargeIn() {
                    if (!isShown) return
                    pendingBargeIn = true
                    pendingBargeInRatio = KakiVoiceStack.kokoroTts.playbackProgressRatio()
                    stopPlaybackAndStream()
                    renderState(SheetState.LISTENING, "Listening...", "")
                }

                override fun onFinalTurn(text: String, bargedIn: Boolean, pauseBeforeSpeakMs: Long) {
                    if (!isShown) return
                    isListening = false
                    orbView?.setVoiceLevel(0f)
                    val clean = text.trim()
                    if (clean.isEmpty()) {
                        renderState(SheetState.IDLE, "Ready", "Didn't catch anything — tap to speak.")
                        return
                    }
                    val wasBarge = bargedIn || pendingBargeIn
                    pendingBargeIn = false
                    sendPrompt(clean, wasBarge, pauseBeforeSpeakMs)
                }

                override fun onError(message: String) {
                    if (!isShown) return
                    isListening = false
                    renderState(SheetState.ERROR, "Mic error", message)
                }
            },
        )
    }

    private fun sendPrompt(prompt: String, bargedIn: Boolean, pauseMs: Long) {
        mainHandler.removeCallbacks(autoHideRunnable)
        stopPlaybackAndStream()
        isListening = false
        isGenerating = true
        renderState(SheetState.THINKING, "Thinking...", prompt)

        val prefs = Prefs(ctx)
        val turnGen = KakiVoiceStack.kokoroTts.startNewTurn()
        val prosody = KakiVoiceStack.appraisalEngine.toKokoroProsody(
            prefs.kokoroBaseSpeed,
            prefs.kokoroSpeakerId,
        )
        val appraisalBlock = KakiVoiceStack.appraisalEngine.buildSystemContextBlock()
        val history = KakiVoiceStack.cognitionStore.recentTurns(12)
        KakiVoiceStack.cognitionStore.appendTurn(isUser = true, text = prompt)

        if (prefs.standaloneMode) {
            if (prefs.geminiApiKey.isBlank()) {
                isGenerating = false
                renderState(SheetState.ERROR, "API Key needed", "Add Gemini API Key in Settings or enable Laptop Bridge.")
                return
            }
            streamJob = scope.launch {
                DirectGeminiClient.streamReply(
                    apiKey = prefs.geminiApiKey,
                    model = prefs.geminiModel,
                    agentName = prefs.agentName,
                    userText = prompt,
                    history = history,
                    appraisalBlock = appraisalBlock,
                    onVisibleText = { vis ->
                        mainHandler.post {
                            if (isShown) {
                                renderState(
                                    if (KakiVoiceStack.audioPlayer.isPlaying) SheetState.SPEAKING else SheetState.THINKING,
                                    if (KakiVoiceStack.audioPlayer.isPlaying) "Speaking..." else "Thinking...",
                                    vis,
                                )
                            }
                        }
                    },
                    onSpeakClause = { clause ->
                        if (isShown) {
                            mainHandler.post {
                                if (isShown) renderState(SheetState.SPEAKING, "Speaking...", bodyView?.text?.toString().orEmpty())
                            }
                            KakiVoiceStack.kokoroTts.enqueueClause(clause, prosody, turnGen)
                        }
                    },
                    onError = { msg ->
                        mainHandler.post {
                            if (!isShown) return@post
                            isGenerating = false
                            KakiVoiceStack.kokoroTts.finishTurn(turnGen)
                            renderState(SheetState.ERROR, "Error", msg)
                        }
                    },
                    onComplete = { result ->
                        mainHandler.post {
                            if (!isShown) return@post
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
                            scheduleAutoHide()
                        }
                    },
                )
            }
        } else {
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
                        for (c in chunker.push(delta)) {
                            KakiVoiceStack.kokoroTts.enqueueClause(c, prosody, turnGen)
                        }
                        mainHandler.post {
                            if (isShown) renderState(SheetState.SPEAKING, "Speaking...", fullRaw.toString())
                        }
                    },
                    onAudio = { _, _ -> },
                    onError = { msg ->
                        mainHandler.post {
                            if (!isShown) return@post
                            isGenerating = false
                            KakiVoiceStack.kokoroTts.finishTurn(turnGen)
                            renderState(SheetState.ERROR, "Bridge error", msg)
                        }
                    },
                    onDone = {
                        for (c in chunker.finish()) {
                            KakiVoiceStack.kokoroTts.enqueueClause(c, prosody, turnGen)
                        }
                        mainHandler.post {
                            if (!isShown) return@post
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
                            scheduleAutoHide()
                        }
                    },
                )
            }
        }
    }

    private fun scheduleAutoHide() {
        mainHandler.removeCallbacks(autoHideRunnable)
        mainHandler.postDelayed(autoHideRunnable, 5500L)
    }

    private fun renderState(
        state: SheetState,
        status: String,
        bodyText: String,
        actionLabel: String? = null,
    ) {
        currentState = state
        titleView?.text = "${Prefs(ctx).agentName} · $status"
        val strokeColor = when (state) {
            SheetState.LISTENING -> Color.argb(200, 0, 229, 255)
            SheetState.THINKING -> Color.argb(200, 225, 110, 255)
            SheetState.SPEAKING -> Color.argb(200, 35, 224, 138)
            SheetState.ERROR -> Color.argb(200, 255, 107, 122)
            SheetState.IDLE -> Color.argb(150, 155, 92, 255)
        }
        cardBg?.setStroke(dp(1.5f).toInt().coerceAtLeast(1), strokeColor)
        orbView?.setState(
            when (state) {
                SheetState.LISTENING -> AgentVisualState.LISTENING
                SheetState.THINKING -> AgentVisualState.THINKING
                SheetState.SPEAKING -> AgentVisualState.SPEAKING
                else -> AgentVisualState.STANDBY
            },
        )
        bodyView?.apply {
            text = bodyText
            setTextColor(
                when {
                    state == SheetState.LISTENING && lastPartial.isNotBlank() -> Color.parseColor("#B8ECFF")
                    state == SheetState.LISTENING -> Color.parseColor("#9EA4BA")
                    state == SheetState.ERROR -> Color.parseColor("#FFB4BC")
                    else -> Color.WHITE
                },
            )
        }
        actionBtn?.text = actionLabel ?: when {
            state == SheetState.LISTENING && lastPartial.isNotBlank() -> "Send"
            state == SheetState.LISTENING -> "Listening..."
            state == SheetState.THINKING || state == SheetState.SPEAKING -> "Stop"
            else -> "Tap to speak"
        }
    }

    private fun stopPlaybackAndStream() {
        streamJob?.cancel()
        streamJob = null
        isGenerating = false
        if (KakiVoiceStack.ready) {
            KakiVoiceStack.kokoroTts.cancel()
        }
    }

    private fun cancelTurn() {
        initJob?.cancel()
        initJob = null
        mainHandler.removeCallbacks(autoHideRunnable)
        isListening = false
        lastPartial = ""
        if (KakiVoiceStack.ready) KakiVoiceStack.duplexAudio.stop()
        stopPlaybackAndStream()
    }

    private fun dp(value: Float): Float = TypedValue.applyDimension(
        TypedValue.COMPLEX_UNIT_DIP,
        value,
        context.resources.displayMetrics,
    )
}
