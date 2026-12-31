package com.kaki.agent

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.graphics.Bitmap
import android.graphics.Path
import android.graphics.Rect
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Base64
import android.util.Log
import android.view.Display
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import android.view.accessibility.AccessibilityWindowInfo
import java.io.ByteArrayOutputStream
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

data class ElementSnap(
    val id: Int,
    val rect: Rect,
    val text: String,
    val desc: String,
    val className: String,
    val editable: Boolean,
    val clickable: Boolean,
)

class KakiAccessibilityService : AccessibilityService() {

    private val mainHandler = Handler(Looper.getMainLooper())
    private val lastElementsRef = AtomicReference<List<ElementSnap>>(emptyList())

    @Volatile
    var uiEventCounter: Long = 0L
        private set

    @Volatile
    var lastUiEventMs: Long = 0L
        private set

    override fun onServiceConnected() {
        super.onServiceConnected()
        instance = this
        PhoneBridgeClient.ensureRunning(this)
        FloatingBubbleController.init(this)
        if (Prefs(this).floatingBubbleEnabled && AgentUiBus.currentState == AgentVisualState.HIDDEN) {
            FloatingBubbleController.showPreview(this, 2200L)
        }
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        if (event == null) return
        val eventPkg = event.packageName?.toString()
        if (eventPkg == packageName) return
        lastUiEventMs = SystemClock.uptimeMillis()
        uiEventCounter = uiEventCounter + 1L
    }

    fun waitForUiSettle(
        timeoutMs: Long = 2200L,
        quietMs: Long = 350L,
        baselineCounter: Long = uiEventCounter,
    ): Boolean {
        val safeTimeout = timeoutMs.coerceAtLeast(0L)
        val safeQuiet = quietMs.coerceAtLeast(50L)
        val start = SystemClock.uptimeMillis()
        val deadline = start + safeTimeout
        val noEventGraceMs = (safeQuiet * 2L).coerceAtMost(safeTimeout)

        while (true) {
            val now = SystemClock.uptimeMillis()
            val sawEvent = uiEventCounter > baselineCounter
            if (sawEvent) {
                val last = lastUiEventMs
                val quietElapsed = if (last > 0L) (now - last).coerceAtLeast(0L) else safeQuiet
                if (quietElapsed >= safeQuiet) {
                    return true
                }
            } else if (now - start >= noEventGraceMs) {
                return false
            }

            if (now >= deadline) {
                return false
            }

            val sleepMs = (deadline - now).coerceIn(1L, 40L)
            try {
                Thread.sleep(sleepMs)
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
                return false
            }
        }
    }

    fun lastElementCount(): Int = lastElementsRef.get().size

    fun captureScreenshotJpegBase64(maxWidth: Int = 720, jpegQuality: Int = 65): String? {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return null
        if (Looper.myLooper() == Looper.getMainLooper()) {
            Log.w(TAG, "captureScreenshotJpegBase64 called on main thread; skipping")
            return null
        }

        val targetMaxW = maxWidth.coerceAtLeast(160)
        val quality = jpegQuality.coerceIn(10, 95)
        val latch = CountDownLatch(1)
        val resultRef = AtomicReference<String?>(null)

        try {
            takeScreenshot(
                Display.DEFAULT_DISPLAY,
                mainExecutor,
                object : TakeScreenshotCallback {
                    override fun onSuccess(screenshot: ScreenshotResult) {
                        val hardwareBuffer = screenshot.hardwareBuffer
                        var hwBitmap: Bitmap? = null
                        var softBitmap: Bitmap? = null
                        var scaledBitmap: Bitmap? = null
                        try {
                            hwBitmap = Bitmap.wrapHardwareBuffer(hardwareBuffer, screenshot.colorSpace)
                            if (hwBitmap != null) {
                                softBitmap = hwBitmap.copy(Bitmap.Config.ARGB_8888, false)
                            }
                            if (softBitmap != null) {
                                scaledBitmap = if (softBitmap.width > targetMaxW) {
                                    val scale = targetMaxW.toFloat() / softBitmap.width.toFloat()
                                    val targetH = (softBitmap.height * scale).toInt().coerceAtLeast(1)
                                    Bitmap.createScaledBitmap(softBitmap, targetMaxW, targetH, true)
                                } else {
                                    softBitmap
                                }
                                val baos = ByteArrayOutputStream()
                                if (scaledBitmap.compress(Bitmap.CompressFormat.JPEG, quality, baos)) {
                                    resultRef.set(Base64.encodeToString(baos.toByteArray(), Base64.NO_WRAP))
                                }
                            }
                        } catch (e: Throwable) {
                            Log.w(TAG, "Screenshot processing failed", e)
                        } finally {
                            try {
                                if (scaledBitmap != null && scaledBitmap !== softBitmap && !scaledBitmap.isRecycled) {
                                    scaledBitmap.recycle()
                                }
                            } catch (_: Exception) {
                            }
                            try {
                                if (softBitmap != null && !softBitmap.isRecycled) {
                                    softBitmap.recycle()
                                }
                            } catch (_: Exception) {
                            }
                            try {
                                if (hwBitmap != null && !hwBitmap.isRecycled) {
                                    hwBitmap.recycle()
                                }
                            } catch (_: Exception) {
                            }
                            try {
                                hardwareBuffer.close()
                            } catch (_: Exception) {
                            }
                            latch.countDown()
                        }
                    }

                    override fun onFailure(errorCode: Int) {
                        Log.w(TAG, "takeScreenshot failed with errorCode=$errorCode")
                        latch.countDown()
                    }
                },
            )
        } catch (e: Exception) {
            Log.w(TAG, "takeScreenshot invocation failed", e)
            return null
        }

        return try {
            if (latch.await(3000L, TimeUnit.MILLISECONDS)) resultRef.get() else null
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
            null
        }
    }

    override fun onInterrupt() {}

    override fun onUnbind(intent: android.content.Intent?): Boolean {
        if (instance === this) {
            instance = null
            FloatingBubbleController.detachIfAccessibility()
        }
        return super.onUnbind(intent)
    }

    override fun onDestroy() {
        if (instance === this) {
            instance = null
            FloatingBubbleController.detachIfAccessibility()
        }
        super.onDestroy()
    }

    private fun activeAppRoot(): AccessibilityNodeInfo? {
        val active = rootInActiveWindow
        if (active != null && active.packageName?.toString() != packageName) {
            return active
        }
        val appWindows = windows
            ?.filter { it.type == AccessibilityWindowInfo.TYPE_APPLICATION }
            ?.sortedByDescending { it.layer }
            .orEmpty()
        for (win in appWindows) {
            val r = win.root
            if (r != null && r.packageName?.toString() != packageName) {
                return r
            }
        }
        return active
    }

    fun readScreen(maxElements: Int = 140): String {
        val root = activeAppRoot() ?: return "Screen unavailable (no active window)."
        val dm = resources.displayMetrics
        val screenW = dm.widthPixels
        val screenH = dm.heightPixels
        val pkg = root.packageName?.toString() ?: "unknown"

        val snaps = ArrayList<ElementSnap>(maxElements)
        val lines = ArrayList<String>(maxElements + 1)
        lines.add("App: $pkg (${screenW}x${screenH})")

        fun walk(node: AccessibilityNodeInfo?, depth: Int) {
            if (node == null || depth > 28 || snaps.size >= maxElements) return
            if (!node.isVisibleToUser) return

            val rect = Rect()
            node.getBoundsInScreen(rect)
            val onScreen = rect.width() > 4 && rect.height() > 4 &&
                rect.right > 0 && rect.bottom > 0 && rect.left < screenW && rect.top < screenH

            val text = node.text?.toString()?.trim().orEmpty().replace("\n", " ").take(80)
            val desc = node.contentDescription?.toString()?.trim().orEmpty().replace("\n", " ").take(80)
            val viewIdSuffix = node.viewIdResourceName?.substringAfterLast('/')?.trim().orEmpty().take(32)
            val clsRaw = node.className?.toString().orEmpty()
            val shortCls = shortType(clsRaw, node.isEditable, node.isClickable, node.isScrollable)
            val interesting = onScreen && (
                node.isClickable ||
                    node.isEditable ||
                    node.isCheckable ||
                    node.isScrollable ||
                    text.isNotEmpty() ||
                    desc.isNotEmpty()
                )

            // Skip redundant empty clickable containers that only wrap labeled children,
            // while retaining labeled, editable, checkable, and scrollable nodes.
            val hasLabel = text.isNotEmpty() || desc.isNotEmpty()
            val emit = interesting && (hasLabel || node.isEditable || node.isCheckable || node.isScrollable)
            if (emit) {
                val id = snaps.size + 1
                val snap = ElementSnap(
                    id = id,
                    rect = Rect(rect),
                    text = text,
                    desc = desc,
                    className = clsRaw,
                    editable = node.isEditable,
                    clickable = node.isClickable,
                )
                snaps.add(snap)
                val label = when {
                    text.isNotEmpty() && desc.isNotEmpty() && !desc.equals(text, ignoreCase = true) ->
                        "\"$text\" [$desc]"
                    text.isNotEmpty() -> "\"$text\""
                    desc.isNotEmpty() -> "\"$desc\""
                    else -> ""
                }
                val idTag = if (viewIdSuffix.isNotEmpty()) " #$viewIdSuffix" else ""
                val flags = buildString {
                    if (node.isEditable) append(" edit")
                    if (node.isClickable) append(" tap")
                    if (node.isScrollable) append(" scroll")
                    if (node.isFocused) append(" focused")
                    if (node.isCheckable) append(if (node.isChecked) " checked" else " unchecked")
                }
                lines.add("[$id] $shortCls $label (${rect.centerX()},${rect.centerY()})$idTag$flags".trim())
            }

            for (i in 0 until node.childCount) {
                if (snaps.size >= maxElements) break
                walk(node.getChild(i), depth + 1)
            }
        }

        walk(root, 0)
        lastElementsRef.set(snaps)
        if (lines.size == 1) {
            lines.add("(no readable UI elements on screen)")
        }
        return lines.joinToString("\n")
    }

    fun tap(
        elementId: Int = 0,
        text: String = "",
        x: Int = 0,
        y: Int = 0,
        longPress: Boolean = false,
    ): Pair<Boolean, String> {
        val root = activeAppRoot()
        val snaps = lastElementsRef.get()

        // 1. Resolve by element_id (from last readScreen)
        if (elementId > 0) {
            val snap = snaps.firstOrNull { it.id == elementId }
                ?: return false to "Element [$elementId] not found. Call phone_read_screen first."
            val node = if (root != null) findNodeByBounds(root, snap.rect) else null
            if (!longPress && node != null && tryClickNode(node)) {
                return true to "Tapped [$elementId] ${snap.text.ifEmpty { snap.desc }}"
            }
            val ok = dispatchTap(snap.rect.centerX().toFloat(), snap.rect.centerY().toFloat(), longPress)
            return ok to (if (ok) "Tapped [$elementId] at (${snap.rect.centerX()},${snap.rect.centerY()})" else "Tap gesture failed")
        }

        // 2. Resolve by visible text / content description
        val query = text.trim()
        if (query.isNotEmpty() && root != null) {
            val node = findNodeByText(root, query)
            if (node != null) {
                if (!longPress && tryClickNode(node)) {
                    return true to "Tapped \"$query\""
                }
                val r = Rect()
                node.getBoundsInScreen(r)
                val ok = dispatchTap(r.centerX().toFloat(), r.centerY().toFloat(), longPress)
                return ok to (if (ok) "Tapped \"$query\" at (${r.centerX()},${r.centerY()})" else "Tap gesture failed")
            }
            return false to "No element matching \"$query\" found on screen."
        }

        // 3. Direct coordinates
        if (x > 0 || y > 0) {
            val ok = dispatchTap(x.toFloat(), y.toFloat(), longPress)
            return ok to (if (ok) "Tapped ($x,$y)" else "Tap gesture failed")
        }

        return false to "Provide element_id, text, or (x, y) coordinates to tap."
    }

    fun typeText(
        text: String,
        elementId: Int = 0,
        clear: Boolean = false,
        submit: Boolean = false,
    ): Pair<Boolean, String> {
        var root = activeAppRoot() ?: return false to "No active window to type into."
        var target: AccessibilityNodeInfo? = null

        if (elementId > 0) {
            val snap = lastElementsRef.get().firstOrNull { it.id == elementId }
            if (snap != null) {
                target = findNodeByBounds(root, snap.rect, preferEditable = true)
                if (target != null && !target.isEditable) {
                    tryClickNode(target)
                    Thread.sleep(250)
                    root = activeAppRoot() ?: root
                    target = root.findFocus(AccessibilityNodeInfo.FOCUS_INPUT)
                        ?: findFirstEditable(root)
                } else if (target == null) {
                    dispatchTap(snap.rect.centerX().toFloat(), snap.rect.centerY().toFloat(), false)
                    Thread.sleep(250)
                    root = activeAppRoot() ?: root
                    target = root.findFocus(AccessibilityNodeInfo.FOCUS_INPUT)
                        ?: findFirstEditable(root)
                }
            }
        }

        if (target == null) {
            target = root.findFocus(AccessibilityNodeInfo.FOCUS_INPUT)
                ?: findFirstEditable(root)
        }

        if (target == null) {
            return false to "No editable text field found on screen."
        }

        if (!target.isFocused) {
            target.performAction(AccessibilityNodeInfo.ACTION_FOCUS)
            target.performAction(AccessibilityNodeInfo.ACTION_CLICK)
            Thread.sleep(150)
        }

        if (clear) {
            val clearArgs = Bundle().apply {
                putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, "")
            }
            target.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, clearArgs)
        }

        val args = Bundle().apply {
            putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, text)
        }
        val setOk = target.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args)
        if (!setOk) {
            return false to "Could not set text in that field."
        }

        if (submit && Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            Thread.sleep(120)
            val enterOk = target.performAction(
                AccessibilityNodeInfo.AccessibilityAction.ACTION_IME_ENTER.id,
            )
            if (!enterOk) {
                val refreshed = rootInActiveWindow?.findFocus(AccessibilityNodeInfo.FOCUS_INPUT)
                refreshed?.performAction(
                    AccessibilityNodeInfo.AccessibilityAction.ACTION_IME_ENTER.id,
                )
            }
        }
        return true to "Typed \"${text.take(60)}\"${if (submit) " and submitted" else ""}"
    }

    fun swipe(
        direction: String = "up",
        distance: String = "medium",
        x1: Int = 0,
        y1: Int = 0,
        x2: Int = 0,
        y2: Int = 0,
    ): Pair<Boolean, String> {
        val dm = resources.displayMetrics
        val w = dm.widthPixels.toFloat()
        val h = dm.heightPixels.toFloat()

        val sx: Float
        val sy: Float
        val ex: Float
        val ey: Float
        val label: String

        if (x1 != 0 || y1 != 0 || x2 != 0 || y2 != 0) {
            sx = x1.toFloat()
            sy = y1.toFloat()
            ex = x2.toFloat()
            ey = y2.toFloat()
            label = "Swiped ($x1,$y1)->($x2,$y2)"
        } else {
            val frac = when (distance.lowercase()) {
                "short" -> 0.22f
                "long" -> 0.62f
                else -> 0.42f
            }
            val cx = w * 0.5f
            val cy = h * 0.52f
            when (direction.lowercase()) {
                "down" -> {
                    sx = cx; sy = (cy - h * frac / 2f).coerceAtLeast(h * 0.12f)
                    ex = cx; ey = (cy + h * frac / 2f).coerceAtMost(h * 0.88f)
                }
                "left" -> {
                    sx = (cx + w * frac / 2f).coerceAtMost(w * 0.9f); sy = cy
                    ex = (cx - w * frac / 2f).coerceAtLeast(w * 0.1f); ey = cy
                }
                "right" -> {
                    sx = (cx - w * frac / 2f).coerceAtLeast(w * 0.1f); sy = cy
                    ex = (cx + w * frac / 2f).coerceAtMost(w * 0.9f); ey = cy
                }
                else -> { // "up" scrolls content down
                    sx = cx; sy = (cy + h * frac / 2f).coerceAtMost(h * 0.86f)
                    ex = cx; ey = (cy - h * frac / 2f).coerceAtLeast(h * 0.16f)
                }
            }
            label = "Swiped $direction ($distance)"
        }

        val path = Path().apply {
            moveTo(sx, sy)
            lineTo(ex, ey)
        }
        val ok = dispatchStroke(path, 280L)
        return ok to (if (ok) label else "Swipe gesture failed")
    }

    fun nav(action: String): Pair<Boolean, String> {
        val code = when (action.lowercase()) {
            "back" -> GLOBAL_ACTION_BACK
            "home" -> GLOBAL_ACTION_HOME
            "recents" -> GLOBAL_ACTION_RECENTS
            "notifications" -> GLOBAL_ACTION_NOTIFICATIONS
            "quick_settings" -> GLOBAL_ACTION_QUICK_SETTINGS
            "lock_screen" -> {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) GLOBAL_ACTION_LOCK_SCREEN
                else return false to "Lock screen requires Android 9+"
            }
            else -> return false to "Unknown nav action: $action"
        }
        val ok = performGlobalAction(code)
        return ok to (if (ok) "Performed $action" else "Failed to perform $action")
    }

    private fun tryClickNode(node: AccessibilityNodeInfo): Boolean {
        var cur: AccessibilityNodeInfo? = node
        var steps = 0
        while (cur != null && steps < 6) {
            if (cur.isClickable && cur.performAction(AccessibilityNodeInfo.ACTION_CLICK)) {
                return true
            }
            cur = cur.parent
            steps++
        }
        return false
    }

    private fun dispatchTap(x: Float, y: Float, longPress: Boolean): Boolean {
        val path = Path().apply { moveTo(x, y) }
        return dispatchStroke(path, if (longPress) 650L else 50L)
    }

    private fun dispatchStroke(path: Path, durationMs: Long): Boolean {
        val gesture = GestureDescription.Builder()
            .addStroke(GestureDescription.StrokeDescription(path, 0L, durationMs))
            .build()
        val latch = CountDownLatch(1)
        val ok = AtomicBoolean(false)
        val dispatched = dispatchGesture(
            gesture,
            object : GestureResultCallback() {
                override fun onCompleted(gestureDescription: GestureDescription?) {
                    ok.set(true)
                    latch.countDown()
                }

                override fun onCancelled(gestureDescription: GestureDescription?) {
                    ok.set(false)
                    latch.countDown()
                }
            },
            mainHandler,
        )
        if (!dispatched) return false
        latch.await(2500L, TimeUnit.MILLISECONDS)
        return ok.get()
    }

    private fun findNodeByBounds(
        root: AccessibilityNodeInfo,
        target: Rect,
        preferEditable: Boolean = false,
    ): AccessibilityNodeInfo? {
        var best: AccessibilityNodeInfo? = null
        var bestScore = Int.MAX_VALUE
        val r = Rect()

        fun walk(node: AccessibilityNodeInfo?, depth: Int) {
            if (node == null || depth > 28) return
            node.getBoundsInScreen(r)
            val dist = kotlin.math.abs(r.left - target.left) +
                kotlin.math.abs(r.top - target.top) +
                kotlin.math.abs(r.right - target.right) +
                kotlin.math.abs(r.bottom - target.bottom)
            if (dist <= 24) {
                val adj = if (preferEditable && node.isEditable) dist - 100 else dist
                if (adj < bestScore) {
                    bestScore = adj
                    best = node
                }
            }
            for (i in 0 until node.childCount) {
                walk(node.getChild(i), depth + 1)
            }
        }

        walk(root, 0)
        return best
    }

    private fun findNodeByText(root: AccessibilityNodeInfo, query: String): AccessibilityNodeInfo? {
        val lower = query.lowercase()
        var exact: AccessibilityNodeInfo? = null
        var partial: AccessibilityNodeInfo? = null

        fun walk(node: AccessibilityNodeInfo?, depth: Int) {
            if (node == null || depth > 28 || exact != null) return
            if (node.isVisibleToUser) {
                val t = node.text?.toString()?.trim()?.lowercase().orEmpty()
                val d = node.contentDescription?.toString()?.trim()?.lowercase().orEmpty()
                if (t == lower || d == lower) {
                    exact = node
                    return
                }
                if (partial == null && (t.contains(lower) || d.contains(lower))) {
                    partial = node
                }
            }
            for (i in 0 until node.childCount) {
                walk(node.getChild(i), depth + 1)
            }
        }

        walk(root, 0)
        return exact ?: partial
    }

    private fun findFirstEditable(root: AccessibilityNodeInfo): AccessibilityNodeInfo? {
        fun walk(node: AccessibilityNodeInfo?, depth: Int): AccessibilityNodeInfo? {
            if (node == null || depth > 28) return null
            if (node.isVisibleToUser && node.isEditable) return node
            for (i in 0 until node.childCount) {
                val hit = walk(node.getChild(i), depth + 1)
                if (hit != null) return hit
            }
            return null
        }
        return walk(root, 0)
    }

    private fun shortType(cls: String, editable: Boolean, clickable: Boolean, scrollable: Boolean): String {
        val lower = cls.lowercase()
        return when {
            editable || lower.contains("edittext") -> "input"
            lower.contains("button") -> "btn"
            lower.contains("switch") || lower.contains("toggle") -> "switch"
            lower.contains("checkbox") -> "check"
            lower.contains("imageview") || lower.contains("imagebutton") -> "img"
            clickable -> "btn"
            scrollable || lower.contains("recyclerview") || lower.contains("scrollview") ||
                lower.contains("listview") || lower.contains("viewpager") -> "list"
            else -> "txt"
        }
    }

    companion object {
        private const val TAG = "KakiAccessibility"

        @Volatile
        var instance: KakiAccessibilityService? = null
            private set

        val isConnected: Boolean
            get() = instance != null
    }
}
