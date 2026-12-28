package com.kaki.agent

import android.animation.ValueAnimator
import android.content.Context
import android.content.Intent
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.PixelFormat
import android.graphics.RadialGradient
import android.graphics.Shader
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Handler
import android.os.Looper
import android.text.TextUtils
import android.util.Log
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.view.animation.LinearInterpolator
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import kotlin.math.abs
import kotlin.math.sin

/**
 * Calm, strictly transient bottom status pill shown over other apps while the agent is
 * actively listening, thinking, acting, or speaking (plus a brief preview when toggled/connected).
 * Uses TYPE_ACCESSIBILITY_OVERLAY exclusively (never SYSTEM_ALERT_WINDOW).
 */
object FloatingBubbleController {

    private const val TAG = "KakiOverlay"

    private val mainHandler = Handler(Looper.getMainLooper())
    @Volatile
    private var appContext: Context? = null
    @Volatile
    private var previewUntilMs: Long = 0L
    @Volatile
    var lastAttachStatus: String = "idle"
        private set

    private var wm: WindowManager? = null
    private var rootView: LinearLayout? = null
    private var orbView: MiniOrbView? = null
    private var labelView: TextView? = null
    private var subtitleView: TextView? = null
    private var pillDrawable: GradientDrawable? = null
    private var attached = false
    private var busRegistered = false
    private var voiceListenerRegistered = false

    private val busListener: (AgentVisualState, String) -> Unit = { state, label ->
        reconcile(state, label)
    }

    private val voiceLevelListener: (Float) -> Unit = { level ->
        orbView?.setVoiceLevel(level)
    }

    private val clearPreviewRunnable = Runnable {
        previewUntilMs = 0L
        reconcile(AgentUiBus.currentState, AgentUiBus.currentLabel)
    }

    fun init(context: Context) {
        appContext = context.applicationContext
        mainHandler.post {
            if (!busRegistered) {
                busRegistered = true
                AgentUiBus.addListener(busListener)
            }
            reconcile(AgentUiBus.currentState, AgentUiBus.currentLabel)
        }
    }

    fun sync(context: Context) {
        init(context)
    }

    fun showPreview(context: Context, durationMs: Long = 2600L) {
        appContext = context.applicationContext
        mainHandler.post {
            if (!busRegistered) {
                busRegistered = true
                AgentUiBus.addListener(busListener)
            }
            mainHandler.removeCallbacks(clearPreviewRunnable)
            previewUntilMs = System.currentTimeMillis() + durationMs
            reconcile(AgentVisualState.LISTENING, "Ready — appears only when active")
            mainHandler.postDelayed(clearPreviewRunnable, durationMs)
        }
    }

    fun detachIfAccessibility() {
        mainHandler.post { removeLocked() }
    }

    fun hide() {
        mainHandler.post {
            mainHandler.removeCallbacks(clearPreviewRunnable)
            previewUntilMs = 0L
            removeLocked()
        }
    }

    private fun isActiveState(state: AgentVisualState): Boolean =
        state == AgentVisualState.STANDBY ||
            state == AgentVisualState.LISTENING ||
            state == AgentVisualState.THINKING ||
            state == AgentVisualState.ACTING ||
            state == AgentVisualState.SPEAKING

    private fun reconcile(state: AgentVisualState, label: String) {
        val ctx = appContext ?: return
        val accSvc = KakiAccessibilityService.instance
        val previewActive = System.currentTimeMillis() < previewUntilMs
        val effectiveState = if (previewActive && !isActiveState(state)) AgentVisualState.LISTENING else state
        val effectiveLabel = if (previewActive && !isActiveState(state)) "Ready — appears only when active" else label
        val shouldShow = accSvc != null &&
            Prefs(ctx).floatingBubbleEnabled &&
            (previewActive || !AgentUiBus.appInForeground) &&
            isActiveState(effectiveState)

        if (!shouldShow || accSvc == null) {
            removeLocked()
            return
        }

        if (!attached) {
            attachLocked(accSvc)
        }
        applyVisualState(accSvc, effectiveState, effectiveLabel, previewActive)
    }

    private fun attachLocked(hostCtx: KakiAccessibilityService) {
        val manager = hostCtx.getSystemService(Context.WINDOW_SERVICE) as WindowManager
        val sheetWidth = (hostCtx.resources.displayMetrics.widthPixels * 0.90f).toInt()
        val lp = WindowManager.LayoutParams(
            sheetWidth,
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT,
        ).apply {
            gravity = Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL
            y = dp(hostCtx, 68f).toInt()
        }

        val bg = GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = dp(hostCtx, 22f)
            setColor(Color.argb(242, 16, 17, 32))
            setStroke(dp(hostCtx, 1.5f).toInt().coerceAtLeast(1), Color.argb(190, 0, 229, 255))
        }

        val pill = LinearLayout(hostCtx).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            background = bg
            alpha = 1f
            elevation = dp(hostCtx, 10f)
            setPadding(
                dp(hostCtx, 14f).toInt(),
                dp(hostCtx, 12f).toInt(),
                dp(hostCtx, 10f).toInt(),
                dp(hostCtx, 12f).toInt(),
            )
            setOnClickListener {
                val cb = AgentUiBus.onBubbleTap
                if (cb != null) {
                    cb.invoke()
                } else {
                    val intent = Intent(hostCtx, MainActivity::class.java).apply {
                        addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP)
                    }
                    try {
                        hostCtx.startActivity(intent)
                    } catch (_: Exception) {
                    }
                }
            }
        }

        val orb = MiniOrbView(hostCtx)
        val orbSize = dp(hostCtx, 28f).toInt()
        val orbLp = LinearLayout.LayoutParams(orbSize, orbSize).apply {
            rightMargin = dp(hostCtx, 12f).toInt()
        }
        pill.addView(orb, orbLp)

        val textColumn = LinearLayout(hostCtx).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_VERTICAL
        }

        val text = TextView(hostCtx).apply {
            setTextColor(Color.WHITE)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
            setTypeface(typeface, Typeface.BOLD)
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
        }
        textColumn.addView(text)

        val subtitle = TextView(hostCtx).apply {
            setTextColor(Color.parseColor("#E6F8FF"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
            maxLines = 4
            ellipsize = TextUtils.TruncateAt.END
            setPadding(0, dp(hostCtx, 2f).toInt(), 0, 0)
            visibility = View.GONE
        }
        textColumn.addView(subtitle)

        pill.addView(
            textColumn,
            LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f),
        )

        val closeBtn = TextView(hostCtx).apply {
            setText("✕")
            gravity = Gravity.CENTER
            setTextColor(Color.argb(204, 255, 255, 255))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            contentDescription = "Dismiss"
            val size = dp(hostCtx, 28f).toInt()
            minimumWidth = size
            minimumHeight = size
            setPadding(
                dp(hostCtx, 8f).toInt(),
                dp(hostCtx, 4f).toInt(),
                dp(hostCtx, 6f).toInt(),
                dp(hostCtx, 4f).toInt(),
            )
            setOnClickListener {
                val dismiss = AgentUiBus.onBubbleDismiss
                if (dismiss != null) {
                    dismiss.invoke()
                } else {
                    hide()
                }
            }
        }
        val closeLp = LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.WRAP_CONTENT,
            LinearLayout.LayoutParams.WRAP_CONTENT,
        ).apply {
            leftMargin = dp(hostCtx, 6f).toInt()
        }
        pill.addView(closeBtn, closeLp)

        try {
            manager.addView(pill, lp)
            wm = manager
            rootView = pill
            orbView = orb
            labelView = text
            subtitleView = subtitle
            pillDrawable = bg
            attached = true
            if (!voiceListenerRegistered) {
                voiceListenerRegistered = true
                AgentUiBus.addVoiceLevelListener(voiceLevelListener)
            }
            pill.alpha = 1f
            lastAttachStatus = "ok"
        } catch (e: Exception) {
            lastAttachStatus = "err:${e.javaClass.simpleName}"
            Log.w(TAG, "addView failed", e)
            try {
                Toast.makeText(
                    hostCtx,
                    "Overlay failed: ${e.javaClass.simpleName}",
                    Toast.LENGTH_SHORT,
                ).show()
            } catch (_: Exception) {
            }
            attached = false
            wm = null
            rootView = null
            orbView = null
            labelView = null
            subtitleView = null
            pillDrawable = null
        }
    }

    private fun removeLocked() {
        if (voiceListenerRegistered) {
            voiceListenerRegistered = false
            AgentUiBus.removeVoiceLevelListener(voiceLevelListener)
        }
        orbView?.stopAnimator()
        val view = rootView
        val manager = wm
        if (view != null) {
            view.animate().cancel()
            if (manager != null) {
                try {
                    manager.removeView(view)
                } catch (_: Exception) {
                }
            }
        }
        attached = false
        rootView = null
        orbView = null
        labelView = null
        subtitleView = null
        pillDrawable = null
        wm = null
    }

    private fun applyVisualState(
        ctx: Context,
        state: AgentVisualState,
        label: String,
        previewActive: Boolean,
    ) {
        val orb = orbView ?: return
        val tv = labelView ?: return
        val sub = subtitleView ?: return
        val bg = pillDrawable ?: return

        val strokeColor = when (state) {
            AgentVisualState.STANDBY -> Color.argb(175, 155, 92, 255)
            AgentVisualState.LISTENING -> Color.argb(190, 0, 229, 255)
            AgentVisualState.THINKING, AgentVisualState.ACTING -> Color.argb(190, 225, 110, 255)
            AgentVisualState.SPEAKING -> Color.argb(190, 35, 224, 138)
            else -> Color.argb(90, 255, 255, 255)
        }
        bg.setStroke(dp(ctx, 1.4f).toInt().coerceAtLeast(1), strokeColor)
        orb.setState(state)

        val agentName = Prefs(ctx).agentName
        val statusText = when (state) {
            AgentVisualState.STANDBY -> label.ifBlank { "Tap to speak · ✕ to close" }
            AgentVisualState.LISTENING -> label.ifBlank { "Listening..." }
            AgentVisualState.THINKING -> label.ifBlank { "Thinking..." }
            AgentVisualState.ACTING -> label.ifBlank { "Acting..." }
            AgentVisualState.SPEAKING -> label.ifBlank { "Speaking..." }
            else -> ""
        }
        tv.text = "$agentName · $statusText".take(42)

        val partial = if (previewActive) "" else AgentUiBus.currentPartial.trim()
        if (partial.isNotEmpty()) {
            sub.text = partial
            sub.visibility = View.VISIBLE
        } else {
            sub.text = ""
            sub.visibility = View.GONE
        }
    }

    private fun dp(context: Context, value: Float): Float = TypedValue.applyDimension(
        TypedValue.COMPLEX_UNIT_DIP,
        value,
        context.resources.displayMetrics,
    )
}

internal class MiniOrbView(context: Context) : View(context) {

    private var state: AgentVisualState = AgentVisualState.LISTENING
    private var phase = 0f
    private var voiceLevel = 0f
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val barPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        style = Paint.Style.FILL
    }

    private val animator = ValueAnimator.ofFloat(0f, 1f).apply {
        duration = 1200L
        repeatCount = ValueAnimator.INFINITE
        interpolator = LinearInterpolator()
        addUpdateListener {
            phase = it.animatedValue as Float
            invalidate()
        }
    }

    init {
        animator.start()
    }

    fun setState(newState: AgentVisualState) {
        if (state != newState) {
            state = newState
            if (!animator.isStarted) animator.start()
            invalidate()
        }
    }

    fun setVoiceLevel(level: Float) {
        voiceLevel = level.coerceIn(0f, 1f)
        invalidate()
    }

    fun stopAnimator() {
        animator.cancel()
    }

    override fun onDetachedFromWindow() {
        stopAnimator()
        super.onDetachedFromWindow()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val cx = width / 2f
        val cy = height / 2f
        val maxR = minOf(width, height) / 2f
        val twoPi = (Math.PI * 2.0).toFloat()
        val pulse = 0.5f + 0.5f * sin(phase * twoPi)

        val (bright, deep) = when (state) {
            AgentVisualState.LISTENING -> Color.rgb(0, 229, 255) to Color.rgb(0, 96, 128)
            AgentVisualState.THINKING, AgentVisualState.ACTING ->
                Color.rgb(225, 110, 255) to Color.rgb(92, 16, 118)
            AgentVisualState.SPEAKING -> Color.rgb(35, 224, 138) to Color.rgb(11, 92, 58)
            else -> Color.rgb(155, 92, 255) to Color.rgb(58, 15, 107)
        }

        val levelBoost = if (state == AgentVisualState.LISTENING) voiceLevel * 0.22f else 0f
        val r = (maxR * (0.72f + 0.10f * pulse + levelBoost)).coerceAtMost(maxR)
        paint.shader = RadialGradient(
            cx - r * 0.2f,
            cy - r * 0.2f,
            r * 1.2f,
            intArrayOf(bright, deep),
            null,
            Shader.TileMode.CLAMP,
        )
        canvas.drawCircle(cx, cy, r, paint)

        if (state == AgentVisualState.SPEAKING) {
            val w = maxR * 0.16f
            val gap = maxR * 0.32f
            for (i in -1..1) {
                val h = maxR * (0.22f + 0.30f * abs(sin((phase * 2f + i * 0.3f) * Math.PI.toFloat())))
                canvas.drawRoundRect(
                    cx + i * gap - w / 2f,
                    cy - h,
                    cx + i * gap + w / 2f,
                    cy + h,
                    w,
                    w,
                    barPaint,
                )
            }
        }
    }
}
