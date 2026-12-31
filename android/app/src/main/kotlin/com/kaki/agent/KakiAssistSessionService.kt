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
import com.kaki.agent.audio.DuplexAudioEngine
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch

class KakiAssistSessionService : android.service.voice.VoiceInteractionSessionService() {
    override fun onNewSession(args: Bundle?): android.service.voice.VoiceInteractionSession {
        return KakiAssistSession(this)
    }
}

private enum class SheetState { IDLE, LISTENING, THINKING, SPEAKING, ERROR }

/**
 * Native Android VoiceInteractionSession bottom sheet powered by on-device [KakiVoiceStack]
 * and routed directly through [KakiAgentService].
 */
private class KakiAssistSession(
    private val ctx: Context,
) : android.service.voice.VoiceInteractionSession(ctx) {

    private val mainHandler = Handler(Looper.getMainLooper())
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)

    private var initJob: Job? = null

    private var isListening = false
    private var isGenerating = false
    private var hasSubmittedTurn = false
    private var isShown = false
    private var snapshotSubscribed = false
    private var lastPartial = ""
    private var pendingBargeIn = false
    private var currentState = SheetState.IDLE

    private val snapshotListener: (AgentRunSnapshot) -> Unit = { snap ->
        if (isShown && hasSubmittedTurn && !isListening) {
            val latestAssistant = snap.turns.lastOrNull { !it.isUser }?.text.orEmpty()
            val bodyText = latestAssistant.ifBlank { bodyView?.text?.toString().orEmpty() }
            when {
                snap.lastError.isNotBlank() && !snap.isRunning -> {
                    renderState(SheetState.ERROR, "Error", snap.lastError)
                }
                snap.isSpeaking -> {
                    val status = if (snap.stepCount > 0) "Speaking · Step ${snap.stepCount}" else "Speaking..."
                    renderState(SheetState.SPEAKING, status, bodyText)
                }
                snap.isRunning -> {
                    val status = if (snap.stepCount > 0 && !snap.statusLabel.contains("step", ignoreCase = true)) {
                        "Step ${snap.stepCount} · ${snap.statusLabel.ifBlank { "Working..." }}"
                    } else {
                        snap.statusLabel.ifBlank { "Thinking..." }
                    }
                    renderState(SheetState.THINKING, status, bodyText)
                }
                else -> {
                    renderState(SheetState.IDLE, snap.statusLabel.ifBlank { "Ready" }, bodyText)
                }
            }
        }
    }

    private fun registerSnapshotListener() {
        if (!snapshotSubscribed) {
            snapshotSubscribed = true
            KakiAgentService.addSnapshotListener(snapshotListener)
        }
    }

    private fun unregisterSnapshotListener() {
        if (snapshotSubscribed) {
            snapshotSubscribed = false
            KakiAgentService.removeSnapshotListener(snapshotListener)
        }
    }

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
        hasSubmittedTurn = false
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
        registerSnapshotListener()
        ensureAndListen()
    }

    override fun onHide() {
        isShown = false
        mainHandler.removeCallbacks(autoHideRunnable)
        unregisterSnapshotListener()
        cancelTurn()
        if (Prefs(ctx).wakeWordEnabled && !AgentUiBus.appInForeground) {
            WakeWordService.sendAction(ctx, WakeWordService.ACTION_RESUME)
        }
        super.onHide()
    }

    override fun onDestroy() {
        isShown = false
        mainHandler.removeCallbacksAndMessages(null)
        unregisterSnapshotListener()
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
        isListening = false
        isGenerating = true
        hasSubmittedTurn = true
        renderState(SheetState.THINKING, "Thinking...", prompt)

        val prefs = Prefs(ctx)
        if (prefs.standaloneMode && prefs.geminiApiKey.isBlank()) {
            isGenerating = false
            renderState(SheetState.ERROR, "API Key needed", "Add Gemini API Key in Settings or enable Laptop Bridge.")
            return
        }

        KakiAgentService.submitPrompt(
            context = ctx,
            prompt = prompt,
            source = PromptSource.ASSIST,
            bargedIn = bargedIn,
            pauseBeforeSpeakMs = pauseMs,
            onCompleted = { info ->
                mainHandler.post {
                    if (!isShown) return@post
                    isGenerating = false
                    if (info.lastError.isNotBlank()) {
                        renderState(SheetState.ERROR, "Error", info.lastError)
                    } else {
                        scheduleAutoHide()
                    }
                }
            },
        )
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
        isGenerating = false
        KakiAgentService.stopActiveTask(ctx)
    }

    private fun cancelTurn() {
        initJob?.cancel()
        initJob = null
        mainHandler.removeCallbacks(autoHideRunnable)
        isListening = false
        lastPartial = ""
        if (KakiVoiceStack.ready) KakiVoiceStack.duplexAudio.stop()
    }

    private fun dp(value: Float): Float = TypedValue.applyDimension(
        TypedValue.COMPLEX_UNIT_DIP,
        value,
        context.resources.displayMetrics,
    )
}
