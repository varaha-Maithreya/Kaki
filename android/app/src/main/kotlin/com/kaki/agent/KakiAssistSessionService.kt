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
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.text.TextUtils
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.view.WindowInsets
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import androidx.core.content.ContextCompat
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import java.util.Locale
import java.util.UUID

class KakiAssistSessionService : android.service.voice.VoiceInteractionSessionService() {
    override fun onNewSession(args: Bundle?): android.service.voice.VoiceInteractionSession {
        return KakiAssistSession(this)
    }
}

private enum class SheetState { IDLE, LISTENING, THINKING, SPEAKING, ERROR }

/**
 * Native Android VoiceInteractionSession bottom sheet (same mechanism Google Gemini uses).
 * Keeps the active assistant session open so Android 15 grants full microphone privileges
 * with zero persistent notifications and zero SYSTEM_ALERT_WINDOW requirement.
 */
private class KakiAssistSession(
    private val ctx: Context,
) : android.service.voice.VoiceInteractionSession(ctx) {

    private val mainHandler = Handler(Looper.getMainLooper())
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private val sessionId = UUID.randomUUID().toString().replace("-", "")

    private var recognizer: SpeechRecognizer? = null
    private val smartRecorder = SmartVoiceRecorder()
    private var transcribeJob: Job? = null
    private var audioPlayer: PcmAudioPlayer? = null
    private var streamJob: Job? = null

    private var isListening = false
    private var isGenerating = false
    private var isSpeaking = false
    private var isShown = false
    private var lastPartial = ""
    private var currentState = SheetState.IDLE

    private var cardBg: GradientDrawable? = null
    private var actionBg: GradientDrawable? = null
    private var orbView: MiniOrbView? = null
    private var titleView: TextView? = null
    private var bodyView: TextView? = null
    private var actionBtn: TextView? = null

    private val autoHideRunnable = Runnable {
        if (isShown && !isListening && !isGenerating && !isSpeaking) {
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
            setPadding(
                dp(18f).toInt(),
                dp(16f).toInt(),
                dp(18f).toInt(),
                dp(16f).toInt(),
            )
        }

        // Header row: orb + title + open app + close
        val header = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }

        val orb = MiniOrbView(context)
        orbView = orb
        val orbSize = dp(28f).toInt()
        header.addView(
            orb,
            LinearLayout.LayoutParams(orbSize, orbSize).apply {
                rightMargin = dp(10f).toInt()
            },
        )

        val title = TextView(context).apply {
            setTextColor(Color.WHITE)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
            setTypeface(typeface, Typeface.BOLD)
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
        }
        titleView = title
        header.addView(
            title,
            LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f),
        )

        val openBtn = TextView(context).apply {
            setText("↗")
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
            setText("✕")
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

        // Body text: live partial transcript / prompt / full reply / error message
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

        // Footer action row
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
            setPadding(
                dp(16f).toInt(),
                dp(8f).toInt(),
                dp(16f).toInt(),
                dp(8f).toInt(),
            )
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

        if (OverlayVoiceController.isActive()) {
            OverlayVoiceController.cancel(ctx)
        }
        FloatingBubbleController.hide()
        if (Prefs(ctx).wakeWordEnabled) {
            WakeWordService.sendAction(ctx, WakeWordService.ACTION_PAUSE)
        }

        startListening()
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

    private fun onActionClicked() {
        mainHandler.removeCallbacks(autoHideRunnable)
        if (!hasMicPermission()) {
            openFullApp()
            return
        }
        when (currentState) {
            SheetState.LISTENING -> {
                if (smartRecorder.isRecording) {
                    renderState(SheetState.THINKING, "Transcribing...", "Processing audio...")
                    smartRecorder.stopAndFinalize()
                } else if (lastPartial.isNotBlank()) {
                    val pending = lastPartial.trim()
                    stopRecognizer()
                    isListening = false
                    lastPartial = ""
                    sendPrompt(pending)
                } else {
                    stopRecognizer()
                    isListening = false
                    renderState(SheetState.IDLE, "Paused", "Tap below when you're ready.")
                }
            }
            SheetState.THINKING, SheetState.SPEAKING -> {
                stopPlaybackAndStream()
                renderState(
                    SheetState.IDLE,
                    "Stopped",
                    bodyView?.text?.toString().orEmpty(),
                )
            }
            SheetState.IDLE, SheetState.ERROR -> {
                startListening()
            }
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
        mainHandler.removeCallbacks(autoHideRunnable)
        stopPlaybackAndStream()
        stopRecognizer()
        lastPartial = ""

        if (!hasMicPermission()) {
            renderState(
                SheetState.ERROR,
                "Mic permission needed",
                "Open the app once to grant microphone permission.",
                actionLabel = "Open App",
            )
            return
        }

        if (!SpeechRecognizer.isRecognitionAvailable(ctx)) {
            renderState(
                SheetState.ERROR,
                "Speech unavailable",
                "Speech recognition isn't available on this device right now.",
            )
            return
        }

        isListening = true
        renderState(SheetState.LISTENING, "Listening...", "Speak now...")

        smartRecorder.start(
            onLevel = { lvl ->
                if (isShown && isListening) orbView?.setVoiceLevel(lvl)
            },
            onHearingSpeech = {
                if (isShown && isListening) {
                    renderState(SheetState.LISTENING, "Hearing voice...", "Speak now...")
                }
            },
            onFinished = { wavBytes ->
                orbView?.setVoiceLevel(0f)
                if (!isShown) return@start
                isListening = false
                if (wavBytes == null || wavBytes.isEmpty()) {
                    renderState(SheetState.IDLE, "Ready", "Didn't hear anything — tap to speak.")
                    return@start
                }
                renderState(SheetState.THINKING, "Transcribing...", "Processing audio...")
                transcribeJob = scope.launch {
                    val res = KakiClient.transcribeAudio(Prefs(ctx).serverUrl, wavBytes)
                    transcribeJob = null
                    if (!isShown) return@launch
                    val text = res.getOrNull()?.trim().orEmpty()
                    if (res.isFailure) {
                        renderState(SheetState.ERROR, "Try again", "Transcription failed — tap to retry.")
                    } else if (text.isNotEmpty()) {
                        sendPrompt(text)
                    } else {
                        renderState(SheetState.IDLE, "Ready", "Didn't hear anything — tap to speak.")
                    }
                }
            },
            onInitFailed = {
                startFallbackRecognizer()
            },
        )
    }

    private fun startFallbackRecognizer() {
        try {
            val sr = SpeechRecognizer.createSpeechRecognizer(context)
            sr.setRecognitionListener(recListener)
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
            stopRecognizer()
            renderState(
                SheetState.ERROR,
                "Mic error",
                e.message?.take(80) ?: "Couldn't start listening — tap to retry.",
            )
        }
    }

    private val recListener = object : RecognitionListener {
        override fun onReadyForSpeech(params: Bundle?) {
            if (isShown && isListening) {
                renderState(
                    SheetState.LISTENING,
                    "Listening...",
                    lastPartial.ifBlank { "Speak now..." },
                )
            }
        }

        override fun onBeginningOfSpeech() {}

        override fun onRmsChanged(rmsdB: Float) {
            if (isShown && isListening) {
                orbView?.setVoiceLevel(((rmsdB + 2f) / 12f).coerceIn(0f, 1f))
            }
        }

        override fun onBufferReceived(buffer: ByteArray?) {}

        override fun onEndOfSpeech() {
            orbView?.setVoiceLevel(0f)
        }

        override fun onError(error: Int) {
            orbView?.setVoiceLevel(0f)
            if (!isShown) return
            val pending = lastPartial.trim()
            stopRecognizer()
            isListening = false
            lastPartial = ""
            if (pending.isNotEmpty() &&
                (error == SpeechRecognizer.ERROR_NO_MATCH || error == SpeechRecognizer.ERROR_SPEECH_TIMEOUT)
            ) {
                sendPrompt(pending)
                return
            }
            val msg = when (error) {
                SpeechRecognizer.ERROR_NO_MATCH,
                SpeechRecognizer.ERROR_SPEECH_TIMEOUT,
                -> "Didn't catch that — tap to try again."
                SpeechRecognizer.ERROR_RECOGNIZER_BUSY ->
                    "Mic was busy — tap to retry."
                SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS ->
                    "Mic permission needed — open app to grant."
                else -> "Speech error ($error) — tap to retry."
            }
            renderState(
                SheetState.ERROR,
                "Try again",
                msg,
                actionLabel = if (error == SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS) "Open App" else "Tap to speak",
            )
        }

        override fun onResults(results: Bundle?) {
            orbView?.setVoiceLevel(0f)
            if (!isShown) return
            val text = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                ?.firstOrNull()?.trim().orEmpty()
                .ifEmpty { lastPartial.trim() }
            stopRecognizer()
            isListening = false
            lastPartial = ""
            if (text.isNotEmpty()) {
                sendPrompt(text)
            } else {
                renderState(SheetState.IDLE, "Ready", "Didn't hear anything — tap to speak.")
            }
        }

        override fun onPartialResults(partialResults: Bundle?) {
            if (!isShown || !isListening) return
            val partial = partialResults?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                ?.firstOrNull()?.trim().orEmpty()
            if (partial.isNotEmpty()) {
                lastPartial = partial
                renderState(SheetState.LISTENING, "Listening...", partial)
            }
        }

        override fun onEvent(eventType: Int, params: Bundle?) {}
    }

    private fun sendPrompt(prompt: String) {
        mainHandler.removeCallbacks(autoHideRunnable)
        stopRecognizer()
        stopPlaybackAndStream()
        isListening = false

        val player = PcmAudioPlayer(24000) { playing ->
            mainHandler.post {
                if (!isShown) return@post
                isSpeaking = playing
                if (playing) {
                    renderState(
                        SheetState.SPEAKING,
                        "Speaking...",
                        bodyView?.text?.toString().orEmpty(),
                    )
                } else if (!isGenerating) {
                    renderState(
                        SheetState.IDLE,
                        "Done — tap to follow up",
                        bodyView?.text?.toString().orEmpty(),
                    )
                    scheduleAutoHide()
                }
            }
        }
        audioPlayer = player

        isGenerating = true
        renderState(SheetState.THINKING, "Thinking...", prompt)

        val replyBuilder = StringBuilder()
        val prefs = Prefs(ctx)

        streamJob = scope.launch {
            KakiClient.streamChat(
                serverUrl = prefs.serverUrl,
                text = prompt,
                sessionId = sessionId,
                onText = { chunk ->
                    mainHandler.post {
                        if (!isShown) return@post
                        if (replyBuilder.isNotEmpty()) replyBuilder.append(' ')
                        replyBuilder.append(chunk)
                        val text = replyBuilder.toString().trim()
                        val st = if (isSpeaking) SheetState.SPEAKING else SheetState.THINKING
                        val lbl = if (isSpeaking) "Speaking..." else "Thinking..."
                        renderState(st, lbl, text)
                    }
                },
                onAudio = { pcm, sr ->
                    if (isShown) player.enqueue(pcm, sr)
                },
                onError = { msg ->
                    mainHandler.post {
                        if (!isShown) return@post
                        isGenerating = false
                        player.markStreamDone()
                        renderState(
                            SheetState.ERROR,
                            "Connection error",
                            msg.ifBlank { "Request failed — tap to retry." },
                        )
                    }
                },
                onDone = {
                    mainHandler.post {
                        if (!isShown) return@post
                        isGenerating = false
                        player.markStreamDone()
                        if (!isSpeaking) {
                            renderState(
                                SheetState.IDLE,
                                "Done — tap to follow up",
                                replyBuilder.toString().trim().ifEmpty { bodyView?.text?.toString().orEmpty() },
                            )
                            scheduleAutoHide()
                        }
                    }
                },
                onStatus = { status ->
                    mainHandler.post {
                        if (isShown && isGenerating && !isSpeaking) {
                            renderState(
                                SheetState.THINKING,
                                status,
                                bodyView?.text?.toString().orEmpty(),
                            )
                        }
                    }
                },
            )
        }
    }

    private fun scheduleAutoHide() {
        mainHandler.removeCallbacks(autoHideRunnable)
        mainHandler.postDelayed(autoHideRunnable, 4500L)
    }

    private fun renderState(
        state: SheetState,
        status: String,
        bodyText: String,
        actionLabel: String? = null,
    ) {
        currentState = state
        val agentName = Prefs(ctx).agentName
        titleView?.text = "$agentName · $status"

        val strokeColor = when (state) {
            SheetState.LISTENING -> Color.argb(200, 0, 229, 255)
            SheetState.THINKING -> Color.argb(200, 225, 110, 255)
            SheetState.SPEAKING -> Color.argb(200, 35, 224, 138)
            SheetState.ERROR -> Color.argb(200, 255, 107, 122)
            SheetState.IDLE -> Color.argb(150, 155, 92, 255)
        }
        cardBg?.setStroke(dp(1.5f).toInt().coerceAtLeast(1), strokeColor)

        val orbState = when (state) {
            SheetState.LISTENING -> AgentVisualState.LISTENING
            SheetState.THINKING -> AgentVisualState.THINKING
            SheetState.SPEAKING -> AgentVisualState.SPEAKING
            else -> AgentVisualState.STANDBY
        }
        orbView?.setState(orbState)

        bodyView?.apply {
            text = bodyText
            setTextColor(
                when {
                    state == SheetState.LISTENING && lastPartial.isNotBlank() ->
                        Color.parseColor("#B8ECFF")
                    state == SheetState.LISTENING -> Color.parseColor("#9EA4BA")
                    state == SheetState.ERROR -> Color.parseColor("#FFB4BC")
                    else -> Color.WHITE
                },
            )
        }

        val label = actionLabel ?: when {
            state == SheetState.LISTENING && lastPartial.isNotBlank() -> "Send"
            state == SheetState.LISTENING -> "Listening..."
            state == SheetState.THINKING || state == SheetState.SPEAKING -> "Stop"
            else -> "Tap to speak"
        }
        val (bgColor, textColor, btnStroke) = when {
            state == SheetState.LISTENING && lastPartial.isNotBlank() ->
                Triple(Color.parseColor("#23C47A"), Color.WHITE, Color.TRANSPARENT)
            state == SheetState.LISTENING ->
                Triple(Color.argb(36, 0, 229, 255), Color.parseColor("#7BE8FF"), Color.argb(180, 0, 229, 255))
            state == SheetState.THINKING || state == SheetState.SPEAKING ->
                Triple(Color.parseColor("#FF4F72"), Color.WHITE, Color.TRANSPARENT)
            else ->
                Triple(Color.parseColor("#9B5CFF"), Color.WHITE, Color.TRANSPARENT)
        }
        actionBtn?.apply {
            text = label
            setTextColor(textColor)
        }
        actionBg?.apply {
            setColor(bgColor)
            setStroke(dp(1f).toInt().coerceAtLeast(1), btnStroke)
        }
    }

    private fun stopRecognizer() {
        transcribeJob?.cancel()
        transcribeJob = null
        smartRecorder.cancel()
        orbView?.setVoiceLevel(0f)
        try {
            recognizer?.stopListening()
            recognizer?.cancel()
            recognizer?.destroy()
        } catch (_: Exception) {
        }
        recognizer = null
    }

    private fun stopPlaybackAndStream() {
        streamJob?.cancel()
        streamJob = null
        isGenerating = false
        isSpeaking = false
        audioPlayer?.stop()
        audioPlayer?.release()
        audioPlayer = null
    }

    private fun cancelTurn() {
        mainHandler.removeCallbacks(autoHideRunnable)
        isListening = false
        lastPartial = ""
        stopRecognizer()
        stopPlaybackAndStream()
    }

    private fun dp(value: Float): Float = TypedValue.applyDimension(
        TypedValue.COMPLEX_UNIT_DIP,
        value,
        context.resources.displayMetrics,
    )
}
