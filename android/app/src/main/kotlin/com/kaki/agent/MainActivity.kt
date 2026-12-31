package com.kaki.agent

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import android.widget.Toast
import com.kaki.agent.audio.ClauseChunker
import com.kaki.agent.audio.DuplexAudioEngine
import com.kaki.agent.cognition.AppraisalEngine
import com.kaki.agent.cognition.BehavioralSignals
import com.kaki.agent.llm.DirectGeminiClient
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.Send
import androidx.compose.material.icons.rounded.Alarm
import androidx.compose.material.icons.rounded.Assistant
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.Keyboard
import androidx.compose.material.icons.rounded.Mic
import androidx.compose.material.icons.rounded.Settings
import androidx.compose.material.icons.rounded.Stop
import androidx.compose.material.icons.rounded.TouchApp
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.scale
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import java.util.Locale
import java.util.UUID

private enum class OrbMode { IDLE, LISTENING, THINKING, SPEAKING }

private data class ChatTurn(
    val id: String = UUID.randomUUID().toString(),
    val isUser: Boolean,
    val text: String,
)

class MainActivity : ComponentActivity() {

    private lateinit var prefs: Prefs
    private val mainHandler = Handler(Looper.getMainLooper())
    private var streamJob: Job? = null
    private var voiceInitJob: Job? = null
    private val sessionId = UUID.randomUUID().toString().replace("-", "")

    private val chatTurns = mutableStateListOf<ChatTurn>()

    private var agentNameState by mutableStateOf("Kaki")
    private var orbModeState by mutableStateOf(OrbMode.IDLE)
    private var statusLabelState by mutableStateOf("Initializing on-device voice...")
    private var livePartialState by mutableStateOf("")
    private var voiceLevelState by mutableFloatStateOf(0f)
    private var voiceReadyState by mutableStateOf(false)
    private var customKokoroState by mutableStateOf(false)
    private var appraisalBadgeState by mutableStateOf("δ=0.00 · calm · 1.00x")
    private var followUpListenAfterReply = false
    private var lastUserWasGoodbye = false
    private var pendingBargeIn = false
    private var pendingBargeInRatio = 1.0f
    private var voiceFollowUpCount = 0
    private var isGenerating by mutableStateOf(false)
    private var isSpeaking by mutableStateOf(false)
    private var serverStatus by mutableStateOf<ServerStatus?>(null)
    private var showSettings by mutableStateOf(false)
    private var showAlarmDialog by mutableStateOf(false)
    private var wakeWordEnabledState by mutableStateOf(false)
    private var alarmEnabledState by mutableStateOf(false)
    private var alarmHourState by mutableIntStateOf(7)
    private var alarmMinuteState by mutableIntStateOf(0)
    private var pendingApprovals by mutableStateOf<List<PendingToolAction>>(emptyList())
    private var approvingId by mutableStateOf<String?>(null)
    private var approvalPollJob: Job? = null
    private var playbackWatchJob: Job? = null

    private var pendingAfterPermission: (() -> Unit)? = null

    private val permLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions(),
    ) { results ->
        val micOk = results[Manifest.permission.RECORD_AUDIO] == true || hasMicPermission()
        if (micOk) {
            pendingAfterPermission?.invoke()
        } else {
            followUpListenAfterReply = false
            setOrbVisual(OrbMode.IDLE, "Mic permission needed — or tap keyboard")
        }
        pendingAfterPermission = null
    }

    private fun setOrbVisual(mode: OrbMode, statusText: String) {
        orbModeState = mode
        statusLabelState = statusText
        if (mode != OrbMode.LISTENING) {
            voiceLevelState = 0f
        }
        val visual = when (mode) {
            OrbMode.IDLE -> AgentVisualState.HIDDEN
            OrbMode.LISTENING -> AgentVisualState.LISTENING
            OrbMode.THINKING -> AgentVisualState.THINKING
            OrbMode.SPEAKING -> AgentVisualState.SPEAKING
        }
        val pill = when (mode) {
            OrbMode.IDLE -> ""
            OrbMode.LISTENING -> "Listening..."
            OrbMode.THINKING -> "Thinking..."
            OrbMode.SPEAKING -> "Speaking..."
        }
        AgentUiBus.update(visual, pill)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        prefs = Prefs(this)
        agentNameState = prefs.agentName
        wakeWordEnabledState = prefs.wakeWordEnabled
        alarmEnabledState = prefs.alarmEnabled
        alarmHourState = prefs.alarmHour
        alarmMinuteState = prefs.alarmMinute
        PhoneBridgeClient.ensureRunning(this)
        FloatingBubbleController.init(this)

        voiceInitJob = kotlinx.coroutines.MainScope().launch {
            val res = KakiVoiceStack.ensureInitialized(this@MainActivity)
            if (res.isSuccess) {
                voiceReadyState = true
                customKokoroState = KakiVoiceStack.isCustomKokoro
                updateAppraisalBadge()
                setOrbVisual(OrbMode.IDLE, "Tap mic to speak")
            } else {
                setOrbVisual(OrbMode.IDLE, "Voice init failed: ${res.exceptionOrNull()?.message.orEmpty()}")
            }
        }

        setContent {
            val scheme = darkColorScheme(
                primary = Color(0xFF9B5CFF),
                secondary = Color(0xFF00E5FF),
                background = Color(0xFF07070E),
                surface = Color(0xFF141426),
                onPrimary = Color.White,
                onBackground = Color.White,
                onSurface = Color.White,
            )
            MaterialTheme(colorScheme = scheme) {
                val scope = rememberCoroutineScope()
                KakiAppScreen(
                    agentName = agentNameState,
                    orbMode = orbModeState,
                    statusLabel = "$statusLabelState · $appraisalBadgeState",
                    voiceLevel = voiceLevelState,
                    livePartial = livePartialState,
                    turns = chatTurns,
                    isSpeaking = isSpeaking,
                    serverStatus = serverStatus,
                    alarmEnabled = alarmEnabledState,
                    alarmHour = alarmHourState,
                    alarmMinute = alarmMinuteState,
                    onPrimaryAction = { handlePrimaryButton() },
                    onCancelListening = { cancelListening() },
                    onFinishListeningEarly = { finishListeningEarly() },
                    onSendText = { text ->
                        followUpListenAfterReply = false
                        voiceFollowUpCount = 0
                        sendMessage(text, scope)
                    },
                    onOpenSettings = { showSettings = true },
                    onOpenAlarm = { showAlarmDialog = true },
                    onRefreshStatus = { scope.launch { refreshStatus() } },
                )

                if (showSettings) {
                    SettingsDialog(
                        prefs = prefs,
                        wakeEnabled = wakeWordEnabledState,
                        customKokoro = customKokoroState,
                        onDismiss = { showSettings = false },
                        onSave = { name, aliases, url, wakeOn ->
                            prefs.agentName = name
                            prefs.wakeAliases = aliases
                            prefs.serverUrl = url
                            agentNameState = prefs.agentName
                            updateAppraisalBadge()
                            showSettings = false
                            if (prefs.laptopBridgeEnabled) {
                                scope.launch {
                                    val res = KakiClient.syncAgentName(prefs.serverUrl, prefs.agentName)
                                    toast(if (res.isSuccess) "Saved · Synced to laptop" else "Saved locally (laptop offline)")
                                    refreshStatus()
                                }
                            } else {
                                toast("Saved locally · Standalone S25 mode")
                            }
                            toggleWakeWord(wakeOn)
                        },
                        onTestConnection = { url, callback ->
                            scope.launch {
                                val st = KakiClient.fetchStatus(url)
                                serverStatus = st
                                callback(st)
                            }
                        },
                        onSetDefaultAssistant = {
                            try {
                                startActivity(Intent(Settings.ACTION_VOICE_INPUT_SETTINGS))
                            } catch (_: Exception) {
                                try {
                                    startActivity(Intent(Settings.ACTION_SETTINGS))
                                } catch (_: Exception) {
                                }
                            }
                        },
                        onOpenAccessibility = {
                            try {
                                startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
                            } catch (_: Exception) {
                                try {
                                    startActivity(Intent(Settings.ACTION_SETTINGS))
                                } catch (_: Exception) {
                                }
                            }
                        },
                        onFloatingBubbleChanged = { enabled ->
                            prefs.floatingBubbleEnabled = enabled
                            if (!enabled) {
                                AgentUiBus.update(AgentVisualState.HIDDEN, "")
                                FloatingBubbleController.hide()
                            } else {
                                FloatingBubbleController.init(this)
                                if (KakiAccessibilityService.isConnected) {
                                    FloatingBubbleController.showPreview(this)
                                } else {
                                    toast("Enable Screen Control below to show overlay")
                                }
                            }
                        },
                        onTestKokoro = { callback ->
                            scope.launch {
                                val initRes = KakiVoiceStack.ensureInitialized(this@MainActivity)
                                if (initRes.isFailure) {
                                    callback("Init error: ${initRes.exceptionOrNull()?.message.orEmpty()}")
                                    return@launch
                                }
                                voiceReadyState = true
                                customKokoroState = KakiVoiceStack.isCustomKokoro
                                val prosody = KakiVoiceStack.appraisalEngine.toKokoroProsody(
                                    prefs.kokoroBaseSpeed,
                                    prefs.kokoroSpeakerId,
                                )
                                KakiVoiceStack.kokoroTts.speakTestPhrase(prosody) { err ->
                                    mainHandler.post { callback(err) }
                                }
                                callback("Streaming local Pocket TTS audio (Sesame reference)...")
                            }
                        },
                        onPreviewBubble = {
                            if (KakiAccessibilityService.isConnected) {
                                FloatingBubbleController.showPreview(this)
                            } else {
                                toast("Enable Screen Control below to show overlay")
                            }
                        },
                    )
                }

                if (showAlarmDialog) {
                    AlarmDialog(
                        prefs = prefs,
                        onDismiss = { showAlarmDialog = false },
                        onSave = { enabled, hour, minute, repeat, prompt ->
                            prefs.alarmEnabled = enabled
                            prefs.alarmHour = hour
                            prefs.alarmMinute = minute
                            prefs.alarmRepeatDaily = repeat
                            prefs.alarmPrompt = prompt
                            alarmEnabledState = enabled
                            alarmHourState = hour
                            alarmMinuteState = minute
                            if (enabled) {
                                WakeUpAlarmManager.schedule(this, hour, minute)
                                toast(String.format(Locale.US, "Wake-up call set for %02d:%02d", hour, minute))
                            } else {
                                WakeUpAlarmManager.cancel(this)
                                toast("Wake-up call cancelled")
                            }
                            showAlarmDialog = false
                        },
                        onTestNow = { prompt ->
                            prefs.alarmPrompt = prompt
                            showAlarmDialog = false
                            WakeUpReceiver.showIncomingCall(this, prefs)
                        },
                    )
                }

                val currentApproval = pendingApprovals.firstOrNull()
                if (currentApproval != null) {
                    ApprovalDialog(
                        action = currentApproval,
                        busy = approvingId == currentApproval.id,
                        onApprove = {
                            approvingId = currentApproval.id
                            scope.launch {
                                val res = KakiClient.approvePending(prefs.serverUrl, currentApproval.id)
                                approvingId = null
                                pendingApprovals = pendingApprovals.filterNot { it.id == currentApproval.id }
                                res.onSuccess { (tool, output) ->
                                    if (output.isNotBlank()) {
                                        sendMessage(
                                            "I approved $tool. Here is the output — share the answer naturally and concisely in 2-3 spoken sentences:\n${output.take(1500)}",
                                            scope,
                                        )
                                    } else {
                                        toast("Approved $tool")
                                    }
                                }.onFailure { err ->
                                    toast("Approval failed: ${err.message}")
                                }
                            }
                        },
                        onDeny = {
                            val id = currentApproval.id
                            pendingApprovals = pendingApprovals.filterNot { it.id == id }
                            scope.launch {
                                KakiClient.denyPending(prefs.serverUrl, id)
                                toast("Denied ${currentApproval.tool}")
                            }
                        },
                    )
                }
            }
        }

        kotlinx.coroutines.MainScope().launch {
            if (prefs.laptopBridgeEnabled) {
                refreshStatus()
                KakiClient.syncAgentName(prefs.serverUrl, prefs.agentName)
            }
        }
        if (prefs.wakeWordEnabled && hasMicPermission()) {
            WakeWordService.start(this, WakeWordService.ACTION_PAUSE)
        }
        handleIncomingIntent(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleIncomingIntent(intent)
    }

    override fun onResume() {
        super.onResume()
        if (OverlayVoiceController.isActive()) {
            OverlayVoiceController.cancel(this)
        }
        AgentUiBus.onBubbleTap = { runOnUiThread { handlePrimaryButton() } }
        AgentUiBus.setAppForeground(true)
        FloatingBubbleController.init(this)
        startApprovalPolling()
        if (prefs.wakeWordEnabled) {
            WakeWordService.sendAction(this, WakeWordService.ACTION_PAUSE)
        }
    }

    override fun onPause() {
        approvalPollJob?.cancel()
        approvalPollJob = null
        playbackWatchJob?.cancel()
        playbackWatchJob = null
        AgentUiBus.onBubbleTap = null
        AgentUiBus.setAppForeground(false)
        followUpListenAfterReply = false
        if (KakiVoiceStack.ready) {
            KakiVoiceStack.duplexAudio.stop()
        }
        if (!isGenerating && !isSpeaking) {
            AgentUiBus.update(AgentVisualState.HIDDEN, "")
        }
        if (prefs.wakeWordEnabled && !isFinishing && hasMicPermission()) {
            WakeWordService.start(this, WakeWordService.ACTION_RESUME)
        }
        super.onPause()
    }

    override fun onDestroy() {
        voiceInitJob?.cancel()
        playbackWatchJob?.cancel()
        streamJob?.cancel()
        if (KakiVoiceStack.ready) {
            KakiVoiceStack.duplexAudio.stop()
            KakiVoiceStack.kokoroTts.cancel()
        }
        super.onDestroy()
    }

    private fun handleIncomingIntent(intent: Intent?) {
        if (intent == null) return
        val prompt = intent.getStringExtra(EXTRA_INITIAL_PROMPT)?.trim().orEmpty()
        val autoListen = intent.getBooleanExtra(EXTRA_AUTO_LISTEN, false)
        intent.removeExtra(EXTRA_INITIAL_PROMPT)
        intent.removeExtra(EXTRA_AUTO_LISTEN)

        if (prompt.isNotEmpty()) {
            followUpListenAfterReply = false
            sendMessage(prompt, kotlinx.coroutines.MainScope())
        } else if (autoListen) {
            startSingleVoiceTurn()
        }
    }

    private suspend fun refreshStatus() {
        serverStatus = KakiClient.fetchStatus(prefs.serverUrl)
    }

    private fun startApprovalPolling() {
        approvalPollJob?.cancel()
        if (!prefs.laptopBridgeEnabled) return
        approvalPollJob = kotlinx.coroutines.MainScope().launch {
            while (isActive) {
                pendingApprovals = KakiClient.fetchPendingApprovals(prefs.serverUrl)
                delay(2500L)
            }
        }
    }

    private fun updateAppraisalBadge() {
        if (!KakiVoiceStack.ready) return
        val s = KakiVoiceStack.appraisalEngine.state
        val p = KakiVoiceStack.appraisalEngine.toKokoroProsody(prefs.kokoroBaseSpeed, prefs.kokoroSpeakerId)
        appraisalBadgeState = String.format(
            Locale.US,
            "δ=%+.2f · %s · %.2fx",
            s.lastPredictionError,
            p.registerLabel,
            p.speed,
        )
    }

    private fun hasMicPermission(): Boolean =
        ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) ==
            PackageManager.PERMISSION_GRANTED

    private fun ensurePermissions(needNotifications: Boolean, onGranted: () -> Unit) {
        val perms = mutableListOf<String>()
        if (!hasMicPermission()) perms.add(Manifest.permission.RECORD_AUDIO)
        if (needNotifications && Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            if (ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS)
                != PackageManager.PERMISSION_GRANTED
            ) {
                perms.add(Manifest.permission.POST_NOTIFICATIONS)
            }
        }
        if (perms.isEmpty()) onGranted()
        else {
            pendingAfterPermission = onGranted
            permLauncher.launch(perms.toTypedArray())
        }
    }

    private fun toggleWakeWord(enable: Boolean) {
        if (enable) {
            ensurePermissions(needNotifications = true) {
                prefs.wakeWordEnabled = true
                wakeWordEnabledState = true
                WakeWordService.start(this)
                WakeWordService.sendAction(this, WakeWordService.ACTION_PAUSE)
                toast("Wake word enabled (\"Hey ${prefs.agentName}\")")
            }
        } else {
            prefs.wakeWordEnabled = false
            wakeWordEnabledState = false
            WakeWordService.sendAction(this, WakeWordService.ACTION_STOP)
            toast("Wake word disabled")
        }
    }

    private fun handlePrimaryButton() {
        when {
            isSpeaking || isGenerating -> {
                followUpListenAfterReply = false
                interruptPlayback()
                setOrbVisual(OrbMode.IDLE, "Stopped — tap mic to speak")
            }
            orbModeState == OrbMode.LISTENING -> {
                if (livePartialState.isNotBlank()) {
                    finishListeningEarly()
                } else {
                    cancelListening()
                }
            }
            else -> {
                startSingleVoiceTurn()
            }
        }
    }

    private fun startSingleVoiceTurn() {
        ensurePermissions(needNotifications = false) {
            if (!KakiVoiceStack.ready) {
                setOrbVisual(OrbMode.THINKING, "Loading on-device voice...")
                voiceInitJob = kotlinx.coroutines.MainScope().launch {
                    val res = KakiVoiceStack.ensureInitialized(this@MainActivity)
                    if (res.isSuccess) {
                        voiceReadyState = true
                        customKokoroState = KakiVoiceStack.isCustomKokoro
                        updateAppraisalBadge()
                        startDuplexListening()
                    } else {
                        setOrbVisual(OrbMode.IDLE, "Voice init failed: ${res.exceptionOrNull()?.message.orEmpty()}")
                    }
                }
                return@ensurePermissions
            }
            if (prefs.wakeWordEnabled) {
                WakeWordService.sendAction(this, WakeWordService.ACTION_PAUSE)
            }
            startDuplexListening()
        }
    }

    private fun startDuplexListening() {
        if (!KakiVoiceStack.ready) return
        livePartialState = ""
        voiceLevelState = 0f
        setOrbVisual(OrbMode.LISTENING, "Listening...")
        KakiVoiceStack.duplexAudio.startListening(
            isAssistantSpeaking = {
                KakiVoiceStack.audioPlayer.isPlaying
            },
            bargeInEnabled = { prefs.bargeInEnabled },
            callbacks = object : DuplexAudioEngine.Callbacks {
                override fun onLevel(level: Float) {
                    if (orbModeState == OrbMode.LISTENING) {
                        voiceLevelState = level
                    }
                }

                override fun onPartial(text: String) {
                    livePartialState = text
                }

                override fun onBargeIn() {
                    pendingBargeIn = true
                    pendingBargeInRatio = KakiVoiceStack.kokoroTts.playbackProgressRatio()
                    interruptPlayback()
                    setOrbVisual(OrbMode.LISTENING, "Listening...")
                }

                override fun onFinalTurn(text: String, bargedIn: Boolean, pauseBeforeSpeakMs: Long) {
                    voiceLevelState = 0f
                    val clean = text.trim()
                    livePartialState = ""
                    if (clean.isEmpty()) {
                        voiceFollowUpCount = 0
                        setOrbVisual(OrbMode.IDLE, "Tap mic to speak")
                        return
                    }
                    lastUserWasGoodbye = isGoodbyePhrase(clean)
                    followUpListenAfterReply = !lastUserWasGoodbye && voiceFollowUpCount < 8
                    val wasBarge = bargedIn || pendingBargeIn
                    pendingBargeIn = false
                    sendMessage(clean, kotlinx.coroutines.MainScope(), wasBarge, pauseBeforeSpeakMs)
                }

                override fun onError(message: String) {
                    voiceLevelState = 0f
                    setOrbVisual(OrbMode.IDLE, message.take(48))
                }
            },
        )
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

    private fun finishListeningEarly() {
        if (KakiVoiceStack.ready) {
            KakiVoiceStack.duplexAudio.finishTurnEarly()
        }
    }

    private fun cancelListening() {
        followUpListenAfterReply = false
        livePartialState = ""
        voiceLevelState = 0f
        if (KakiVoiceStack.ready) {
            KakiVoiceStack.duplexAudio.stop()
        }
        setOrbVisual(OrbMode.IDLE, "Tap mic to speak")
    }

    private fun interruptPlayback() {
        streamJob?.cancel()
        streamJob = null
        playbackWatchJob?.cancel()
        playbackWatchJob = null
        isGenerating = false
        isSpeaking = false
        if (KakiVoiceStack.ready) {
            KakiVoiceStack.kokoroTts.cancel()
        }
    }

    private fun startPlaybackWatcher() {
        playbackWatchJob?.cancel()
        playbackWatchJob = kotlinx.coroutines.MainScope().launch {
            while (isActive && (isGenerating || (KakiVoiceStack.ready && (KakiVoiceStack.kokoroTts.isBusy || KakiVoiceStack.audioPlayer.hasPendingWork)))) {
                val playingNow = KakiVoiceStack.ready && KakiVoiceStack.audioPlayer.isPlaying
                if (playingNow != isSpeaking) {
                    isSpeaking = playingNow
                    if (playingNow) {
                        setOrbVisual(OrbMode.SPEAKING, "Speaking")
                    }
                }
                delay(60L)
            }
            isSpeaking = false
            if (!isGenerating && (orbModeState == OrbMode.SPEAKING || orbModeState == OrbMode.THINKING)) {
                if (followUpListenAfterReply && AgentUiBus.appInForeground) {
                    followUpListenAfterReply = false
                    voiceFollowUpCount++
                    if (!KakiVoiceStack.duplexAudio.isActive) {
                        startDuplexListening()
                    }
                } else {
                    setOrbVisual(OrbMode.IDLE, "Tap mic to speak")
                }
            }
        }
    }

    private fun sendMessage(
        text: String,
        scope: kotlinx.coroutines.CoroutineScope,
        bargedIn: Boolean = false,
        pauseBeforeSpeakMs: Long = 0L,
    ) {
        val clean = text.trim()
        if (clean.isEmpty()) return
        interruptPlayback()
        livePartialState = ""

        if (!KakiVoiceStack.ready) {
            scope.launch {
                val res = KakiVoiceStack.ensureInitialized(this@MainActivity)
                if (res.isSuccess) {
                    voiceReadyState = true
                    customKokoroState = KakiVoiceStack.isCustomKokoro
                    sendMessage(clean, scope, bargedIn, pauseBeforeSpeakMs)
                } else {
                    setOrbVisual(OrbMode.IDLE, "Voice init failed")
                }
            }
            return
        }

        val showUserBubble = !clean.startsWith("I approved ")
        if (showUserBubble) {
            chatTurns.add(ChatTurn(isUser = true, text = clean))
        }
        val replyTurn = ChatTurn(isUser = false, text = "")
        var replyIndex = -1

        isGenerating = true
        setOrbVisual(OrbMode.THINKING, "Thinking...")
        val turnGen = KakiVoiceStack.kokoroTts.startNewTurn()
        val prosody = KakiVoiceStack.appraisalEngine.toKokoroProsody(
            prefs.kokoroBaseSpeed,
            prefs.kokoroSpeakerId,
        )
        val appraisalBlock = KakiVoiceStack.appraisalEngine.buildSystemContextBlock()
        val history = KakiVoiceStack.cognitionStore.recentTurns(12)
        KakiVoiceStack.cognitionStore.appendTurn(isUser = true, text = clean)

        // Keep duplex mic armed only when opt-in AEC barge-in is enabled.
        if (prefs.bargeInEnabled && hasMicPermission()) {
            startDuplexListening()
        }
        startPlaybackWatcher()

        if (prefs.standaloneMode) {
            if (prefs.geminiApiKey.isBlank()) {
                isGenerating = false
                followUpListenAfterReply = false
                setOrbVisual(OrbMode.IDLE, "Add Gemini API Key in Settings (or enable Laptop Bridge)")
                return
            }
            streamJob = scope.launch {
                DirectGeminiClient.streamReply(
                    apiKey = prefs.geminiApiKey,
                    model = prefs.geminiModel,
                    agentName = prefs.agentName,
                    userText = clean,
                    history = history,
                    appraisalBlock = appraisalBlock,
                    enablePhoneTools = prefs.phoneControlEnabled,
                    enableRemoteBridge = prefs.laptopBridgeEnabled && prefs.serverUrl.isNotBlank(),
                    onToolStatus = { status ->
                        mainHandler.post {
                            if (isGenerating && !isSpeaking) {
                                setOrbVisual(OrbMode.THINKING, status)
                            }
                        }
                    },
                    onExecuteTool = { name, args ->
                        if (name == "run_remote_task") {
                            val task = args.optString("task", "").trim()
                            if (task.isEmpty()) {
                                false to "Provide a remote task description."
                            } else {
                                val remoteOut = StringBuilder()
                                var remoteErr = ""
                                KakiClient.streamChat(
                                    serverUrl = prefs.serverUrl,
                                    text = task,
                                    sessionId = sessionId,
                                    onText = { chunk ->
                                        if (remoteOut.isNotEmpty()) remoteOut.append(" ")
                                        remoteOut.append(chunk)
                                    },
                                    onAudio = { _, _ -> },
                                    onError = { err -> remoteErr = err },
                                    onDone = {},
                                )
                                if (remoteErr.isNotEmpty()) {
                                    false to "Remote host error: $remoteErr"
                                } else {
                                    true to remoteOut.toString().ifBlank { "Remote task completed." }
                                }
                            }
                        } else {
                            PhoneActions.execute(this@MainActivity, name, args)
                        }
                    },
                    onVisibleText = { visible ->
                        mainHandler.post {
                            val updated = replyTurn.copy(text = visible)
                            if (replyIndex < 0) {
                                replyIndex = chatTurns.size
                                chatTurns.add(updated)
                            } else if (replyIndex < chatTurns.size) {
                                chatTurns[replyIndex] = updated
                            }
                        }
                    },
                    onSpeakClause = { clause ->
                        KakiVoiceStack.kokoroTts.enqueueClause(clause, prosody, turnGen)
                    },
                    onError = { msg ->
                        mainHandler.post {
                            isGenerating = false
                            followUpListenAfterReply = false
                            KakiVoiceStack.kokoroTts.finishTurn(turnGen)
                            val rep = KakiVoiceStack.appraisalEngine.evaluateTurn(
                                BehavioralSignals(bargedIn = bargedIn, toolOrApiError = true),
                                null,
                                System.currentTimeMillis(),
                            )
                            KakiVoiceStack.cognitionStore.saveState(rep.updatedState)
                            updateAppraisalBadge()
                            setOrbVisual(OrbMode.IDLE, msg)
                        }
                    },
                    onComplete = { result ->
                        mainHandler.post {
                            isGenerating = false
                            KakiVoiceStack.kokoroTts.finishTurn(turnGen)
                            KakiVoiceStack.cognitionStore.appendTurn(isUser = false, text = result.spokenText)
                            val rep = KakiVoiceStack.appraisalEngine.evaluateTurn(
                                BehavioralSignals(
                                    bargedIn = bargedIn,
                                    bargeInProgressRatio = pendingBargeInRatio,
                                    turnLatencyMs = result.latencyMs,
                                    userPauseBeforeSpeakMs = pauseBeforeSpeakMs,
                                ),
                                result.evaluation,
                                System.currentTimeMillis(),
                            )
                            KakiVoiceStack.cognitionStore.saveState(rep.updatedState)
                            KakiVoiceStack.cognitionStore.recordTrace(
                                System.currentTimeMillis(),
                                clean,
                                result.spokenText,
                                rep,
                                bargedIn,
                            )
                            updateAppraisalBadge()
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
                    text = clean,
                    sessionId = sessionId,
                    onText = { chunk ->
                        val delta = if (fullRaw.isEmpty()) chunk else " $chunk"
                        fullRaw.append(delta)
                        for (c in chunker.push(delta)) {
                            KakiVoiceStack.kokoroTts.enqueueClause(c, prosody, turnGen)
                        }
                        mainHandler.post {
                            val updated = replyTurn.copy(text = fullRaw.toString())
                            if (replyIndex < 0) {
                                replyIndex = chatTurns.size
                                chatTurns.add(updated)
                            } else if (replyIndex < chatTurns.size) {
                                chatTurns[replyIndex] = updated
                            }
                        }
                    },
                    onAudio = { _, _ -> /* Ignored: TTS runs strictly on-device via Kokoro-82M */ },
                    onError = { msg ->
                        mainHandler.post {
                            isGenerating = false
                            followUpListenAfterReply = false
                            KakiVoiceStack.kokoroTts.finishTurn(turnGen)
                            setOrbVisual(OrbMode.IDLE, msg)
                        }
                    },
                    onDone = {
                        for (c in chunker.finish()) {
                            KakiVoiceStack.kokoroTts.enqueueClause(c, prosody, turnGen)
                        }
                        mainHandler.post {
                            isGenerating = false
                            KakiVoiceStack.kokoroTts.finishTurn(turnGen)
                            val (spoken, eval) = AppraisalEngine.parseAndStripAppraisalTrailer(fullRaw.toString())
                            KakiVoiceStack.cognitionStore.appendTurn(isUser = false, text = spoken)
                            val rep = KakiVoiceStack.appraisalEngine.evaluateTurn(
                                BehavioralSignals(bargedIn = bargedIn, userPauseBeforeSpeakMs = pauseBeforeSpeakMs),
                                eval,
                                System.currentTimeMillis(),
                            )
                            KakiVoiceStack.cognitionStore.saveState(rep.updatedState)
                            updateAppraisalBadge()
                        }
                        if (prefs.laptopBridgeEnabled) {
                            scope.launch {
                                pendingApprovals = KakiClient.fetchPendingApprovals(prefs.serverUrl)
                            }
                        }
                    },
                    onStatus = { status ->
                        mainHandler.post {
                            if (isGenerating && !isSpeaking) {
                                setOrbVisual(OrbMode.THINKING, status)
                            }
                        }
                    },
                )
            }
        }
    }

    private fun toast(msg: String) {
        Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()
    }

    companion object {
        const val EXTRA_AUTO_LISTEN = "extra_auto_listen"
        const val EXTRA_INITIAL_PROMPT = "extra_initial_prompt"
    }
}

@Composable
private fun KakiAppScreen(
    agentName: String,
    orbMode: OrbMode,
    statusLabel: String,
    voiceLevel: Float,
    livePartial: String,
    turns: List<ChatTurn>,
    isSpeaking: Boolean,
    serverStatus: ServerStatus?,
    alarmEnabled: Boolean,
    alarmHour: Int,
    alarmMinute: Int,
    onPrimaryAction: () -> Unit,
    onCancelListening: () -> Unit,
    onFinishListeningEarly: () -> Unit,
    onSendText: (String) -> Unit,
    onOpenSettings: () -> Unit,
    onOpenAlarm: () -> Unit,
    onRefreshStatus: () -> Unit,
) {
    var keyboardOpen by remember { mutableStateOf(false) }
    var draft by remember { mutableStateOf("") }
    val listState = rememberLazyListState()

    LaunchedEffect(turns.size, livePartial, turns.lastOrNull()?.text) {
        val total = turns.size + if (livePartial.isNotBlank()) 1 else 0
        if (total > 0) listState.animateScrollToItem(total - 1)
    }

    val targetOrbSize = if (turns.isEmpty() && livePartial.isBlank()) 136.dp else 88.dp
    val orbSize by animateDpAsState(targetOrbSize, tween(300), label = "orbSize")

    val smoothLevel by animateFloatAsState(voiceLevel, tween(90), label = "voiceLevel")
    val pulse = rememberInfiniteTransition(label = "orbPulse")
    val basePulse by pulse.animateFloat(
        initialValue = 0.96f,
        targetValue = when (orbMode) {
            OrbMode.IDLE -> 1.03f
            OrbMode.LISTENING -> 1.07f
            OrbMode.THINKING -> 1.06f
            OrbMode.SPEAKING -> 1.14f
        },
        animationSpec = infiniteRepeatable(
            animation = tween(
                durationMillis = when (orbMode) {
                    OrbMode.IDLE -> 2400
                    OrbMode.LISTENING -> 900
                    OrbMode.THINKING -> 750
                    OrbMode.SPEAKING -> 420
                },
                easing = FastOutSlowInEasing,
            ),
            repeatMode = RepeatMode.Reverse,
        ),
        label = "basePulse",
    )

    val orbPrimary by animateColorAsState(
        targetValue = when (orbMode) {
            OrbMode.IDLE -> Color(0xFF9B5CFF)
            OrbMode.LISTENING -> Color(0xFF00E5FF)
            OrbMode.THINKING -> Color(0xFFE06CFF)
            OrbMode.SPEAKING -> Color(0xFF23E08A)
        },
        label = "orbPrimary",
    )
    val orbSecondary by animateColorAsState(
        targetValue = when (orbMode) {
            OrbMode.IDLE -> Color(0xFF3A126B)
            OrbMode.LISTENING -> Color(0xFF005C73)
            OrbMode.THINKING -> Color(0xFF5D1370)
            OrbMode.SPEAKING -> Color(0xFF0B5C3A)
        },
        label = "orbSecondary",
    )

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(
                Brush.verticalGradient(
                    colors = listOf(Color(0xFF14122B), Color(0xFF07070E), Color(0xFF05050A)),
                ),
            )
            .statusBarsPadding()
            .navigationBarsPadding()
            .imePadding()
            .padding(horizontal = 20.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        // Minimal top bar
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(top = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = agentName,
                    color = Color.White,
                    fontSize = 21.sp,
                    fontWeight = FontWeight.SemiBold,
                )
                val (dotColor, pillText) = when {
                    serverStatus == null -> Color(0xFF23E08A) to "Standalone · Kokoro On-Device"
                    serverStatus.ok -> Color(0xFF23E08A) to "On-Device · Bridge Online"
                    else -> Color(0xFFF7C948) to "Standalone · Bridge Offline"
                }
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    modifier = Modifier.clickable { onRefreshStatus() },
                ) {
                    Box(modifier = Modifier.size(7.dp).background(dotColor, CircleShape))
                    Spacer(Modifier.width(6.dp))
                    Text(text = pillText, color = Color(0xFF9EA4BA), fontSize = 12.sp)
                }
            }

            IconButton(onClick = onOpenAlarm) {
                Box {
                    Icon(
                        imageVector = Icons.Rounded.Alarm,
                        contentDescription = "Wake-Up Call",
                        tint = if (alarmEnabled) Color(0xFF00E5FF) else Color(0xFFC8CCDC),
                    )
                    if (alarmEnabled) {
                        Box(
                            modifier = Modifier
                                .size(7.dp)
                                .align(Alignment.TopEnd)
                                .background(Color(0xFF00E5FF), CircleShape),
                        )
                    }
                }
            }
            IconButton(onClick = onOpenSettings) {
                Icon(
                    imageVector = Icons.Rounded.Settings,
                    contentDescription = "Settings",
                    tint = Color(0xFFC8CCDC),
                )
            }
        }

        // Audio-reactive orb header
        Spacer(Modifier.height(if (turns.isEmpty()) 28.dp else 10.dp))
        Box(
            modifier = Modifier
                .size(orbSize * 1.25f)
                .clickable { onPrimaryAction() },
            contentAlignment = Alignment.Center,
        ) {
            if (orbMode == OrbMode.LISTENING) {
                Box(
                    modifier = Modifier
                        .size(orbSize * (1.0f + 0.30f * smoothLevel))
                        .background(orbPrimary.copy(alpha = 0.22f + 0.18f * smoothLevel), CircleShape),
                )
            }
            Box(
                modifier = Modifier
                    .size(orbSize)
                    .scale(if (orbMode == OrbMode.LISTENING) 1f + 0.12f * smoothLevel else basePulse)
                    .background(
                        Brush.radialGradient(
                            colors = listOf(orbPrimary, orbSecondary, Color.Transparent),
                        ),
                        shape = CircleShape,
                    ),
            )
        }
        Spacer(Modifier.height(8.dp))
        Text(
            text = statusLabel,
            color = Color(0xFFAAB0C6),
            fontSize = 13.sp,
            textAlign = TextAlign.Center,
        )

        // Conversation history or calm welcome starters
        Spacer(Modifier.height(14.dp))
        if (turns.isEmpty() && livePartial.isBlank()) {
            Column(
                modifier = Modifier.weight(1f).fillMaxWidth(),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.Center,
            ) {
                Text(
                    text = "How can I help?",
                    color = Color(0xFFE6E8F2),
                    fontSize = 20.sp,
                    fontWeight = FontWeight.Light,
                )
                if (alarmEnabled) {
                    Spacer(Modifier.height(6.dp))
                    Text(
                        text = String.format(Locale.US, "Wake-up call set · %02d:%02d", alarmHour, alarmMinute),
                        color = Color(0xFF7BE8FF),
                        fontSize = 12.sp,
                    )
                }
                Spacer(Modifier.height(20.dp))
                val starters = listOf("Today's top news", "Open WhatsApp", "Set a 5 min timer")
                Row(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    modifier = Modifier.padding(horizontal = 4.dp),
                ) {
                    starters.forEach { prompt ->
                        Surface(
                            color = Color(0x18FFFFFF),
                            shape = RoundedCornerShape(999.dp),
                            modifier = Modifier
                                .border(1.dp, Color(0x28FFFFFF), RoundedCornerShape(999.dp))
                                .clickable { onSendText(prompt) },
                        ) {
                            Text(
                                text = prompt,
                                color = Color(0xFFD5D9EA),
                                fontSize = 12.sp,
                                modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp),
                            )
                        }
                    }
                }
            }
        } else {
            LazyColumn(
                state = listState,
                modifier = Modifier.weight(1f).fillMaxWidth(),
                contentPadding = PaddingValues(vertical = 8.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                items(turns, key = { it.id }) { turn ->
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = if (turn.isUser) Arrangement.End else Arrangement.Start,
                    ) {
                        Box(
                            modifier = Modifier
                                .widthIn(max = 290.dp)
                                .clip(
                                    RoundedCornerShape(
                                        topStart = 18.dp,
                                        topEnd = 18.dp,
                                        bottomStart = if (turn.isUser) 18.dp else 4.dp,
                                        bottomEnd = if (turn.isUser) 4.dp else 18.dp,
                                    ),
                                )
                                .background(
                                    if (turn.isUser) Color(0xFF2D2554) else Color(0x18FFFFFF),
                                )
                                .padding(horizontal = 14.dp, vertical = 10.dp),
                        ) {
                            Text(
                                text = turn.text,
                                color = Color(0xFFF3F4FA),
                                fontSize = 15.sp,
                                lineHeight = 21.sp,
                            )
                        }
                    }
                }
                if (livePartial.isNotBlank()) {
                    item(key = "live_partial") {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.End,
                        ) {
                            Box(
                                modifier = Modifier
                                    .widthIn(max = 290.dp)
                                    .clip(RoundedCornerShape(18.dp))
                                    .border(1.dp, Color(0x6600E5FF), RoundedCornerShape(18.dp))
                                    .background(Color(0x1A00E5FF))
                                    .padding(horizontal = 14.dp, vertical = 10.dp),
                            ) {
                                Text(
                                    text = livePartial,
                                    color = Color(0xFFD8F7FF),
                                    fontSize = 15.sp,
                                    lineHeight = 21.sp,
                                )
                            }
                        }
                    }
                }
            }
        }

        // Thumb-zone bottom dock
        Spacer(Modifier.height(10.dp))
        AnimatedVisibility(visible = keyboardOpen) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(bottom = 14.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                IconButton(onClick = { keyboardOpen = false }) {
                    Icon(Icons.Rounded.Mic, contentDescription = "Voice mode", tint = Color(0xFF00E5FF))
                }
                OutlinedTextField(
                    value = draft,
                    onValueChange = { draft = it },
                    placeholder = { Text("Type a message...", color = Color(0xFF8B8EA3)) },
                    singleLine = true,
                    shape = RoundedCornerShape(999.dp),
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedContainerColor = Color(0x1FFFFFFF),
                        unfocusedContainerColor = Color(0x14FFFFFF),
                        focusedBorderColor = Color(0xFF00E5FF),
                        unfocusedBorderColor = Color(0x33FFFFFF),
                        focusedTextColor = Color.White,
                        unfocusedTextColor = Color.White,
                    ),
                    modifier = Modifier.weight(1f),
                )
                IconButton(
                    onClick = {
                        val text = draft.trim()
                        if (text.isNotEmpty()) {
                            draft = ""
                            onSendText(text)
                        }
                    },
                    modifier = Modifier
                        .size(48.dp)
                        .background(Color(0xFF9B5CFF), CircleShape),
                ) {
                    Icon(Icons.AutoMirrored.Rounded.Send, contentDescription = "Send", tint = Color.White)
                }
            }
        }

        AnimatedVisibility(visible = !keyboardOpen) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(bottom = 18.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceEvenly,
            ) {
                // Left action: Cancel while listening, spacer otherwise
                if (orbMode == OrbMode.LISTENING) {
                    IconButton(
                        onClick = onCancelListening,
                        modifier = Modifier
                            .size(50.dp)
                            .background(Color(0x1FFFFFFF), CircleShape),
                    ) {
                        Icon(Icons.Rounded.Close, contentDescription = "Cancel", tint = Color(0xFFD0D3E2))
                    }
                } else {
                    Spacer(Modifier.size(50.dp))
                }

                // Primary center thumb control: Mic / Send-early / Stop
                val isListening = orbMode == OrbMode.LISTENING
                val btnBg = when {
                    isSpeaking -> Color(0xFFFF4F72)
                    isListening && livePartial.isNotBlank() -> Color(0xFF23C47A)
                    isListening -> Color(0xFF00E5FF)
                    else -> Color(0xFF9B5CFF)
                }
                Box(
                    modifier = Modifier
                        .size(72.dp)
                        .clip(CircleShape)
                        .background(btnBg)
                        .clickable {
                            if (isListening && livePartial.isNotBlank()) onFinishListeningEarly()
                            else onPrimaryAction()
                        },
                    contentAlignment = Alignment.Center,
                ) {
                    Icon(
                        imageVector = when {
                            isSpeaking -> Icons.Rounded.Stop
                            isListening && livePartial.isNotBlank() -> Icons.AutoMirrored.Rounded.Send
                            else -> Icons.Rounded.Mic
                        },
                        contentDescription = when {
                            isSpeaking -> "Stop speaking"
                            isListening && livePartial.isNotBlank() -> "Send now"
                            isListening -> "Cancel listening"
                            else -> "Speak"
                        },
                        tint = if (isListening && livePartial.isBlank()) Color.Black else Color.White,
                        modifier = Modifier.size(30.dp),
                    )
                }

                // Right action: toggle keyboard input
                IconButton(
                    onClick = { keyboardOpen = true },
                    modifier = Modifier
                        .size(50.dp)
                        .background(Color(0x1FFFFFFF), CircleShape),
                ) {
                    Icon(Icons.Rounded.Keyboard, contentDescription = "Type message", tint = Color(0xFFD0D3E2))
                }
            }
        }
    }
}

@Composable
private fun ApprovalDialog(
    action: PendingToolAction,
    busy: Boolean,
    onApprove: () -> Unit,
    onDeny: () -> Unit,
) {
    AlertDialog(
        onDismissRequest = { if (!busy) onDeny() },
        containerColor = Color(0xFF141426),
        title = { Text("Approve ${action.tool}?", color = Color.White) },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text(
                    "Review what your agent wants to run:",
                    color = Color(0xFFB4B7C9),
                    fontSize = 13.sp,
                )
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(220.dp)
                        .clip(RoundedCornerShape(10.dp))
                        .background(Color(0xFF0A0A14))
                        .border(1.dp, Color(0x33FFFFFF), RoundedCornerShape(10.dp))
                        .verticalScroll(rememberScrollState())
                        .padding(10.dp),
                ) {
                    Text(
                        text = action.summary,
                        color = Color(0xFFD8F3FF),
                        fontSize = 11.sp,
                        fontFamily = FontFamily.Monospace,
                        lineHeight = 16.sp,
                    )
                }
            }
        },
        confirmButton = {
            Button(
                onClick = onApprove,
                enabled = !busy,
                colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF23C47A)),
            ) {
                Text(if (busy) "Running..." else "Approve & Run", color = Color.White)
            }
        },
        dismissButton = {
            OutlinedButton(onClick = onDeny, enabled = !busy) {
                Text("Deny", color = Color(0xFFFF6B7A))
            }
        },
    )
}

@Composable
private fun SectionLabel(text: String) {
    Text(
        text = text.uppercase(Locale.US),
        color = Color(0xFF7BE8FF),
        fontSize = 11.sp,
        fontWeight = FontWeight.SemiBold,
        letterSpacing = 1.2.sp,
        modifier = Modifier.padding(top = 6.dp),
    )
}

@Composable
private fun SettingsDialog(
    prefs: Prefs,
    wakeEnabled: Boolean,
    customKokoro: Boolean,
    onDismiss: () -> Unit,
    onSave: (String, String, String, Boolean) -> Unit,
    onTestConnection: (String, (ServerStatus) -> Unit) -> Unit,
    onSetDefaultAssistant: () -> Unit,
    onOpenAccessibility: () -> Unit,
    onFloatingBubbleChanged: (Boolean) -> Unit,
    onTestKokoro: ((String) -> Unit) -> Unit,
    onPreviewBubble: () -> Unit,
) {
    var name by remember { mutableStateOf(prefs.agentName) }
    var aliases by remember { mutableStateOf(prefs.wakeAliases) }
    var url by remember { mutableStateOf(prefs.serverUrl) }
    var standalone by remember { mutableStateOf(prefs.standaloneMode) }
    var laptopBridge by remember { mutableStateOf(prefs.laptopBridgeEnabled) }
    var apiKey by remember { mutableStateOf(prefs.geminiApiKey) }
    var model by remember { mutableStateOf(prefs.geminiModel) }
    var speakerIdText by remember { mutableStateOf(prefs.kokoroSpeakerId.toString()) }
    var speedText by remember { mutableStateOf(String.format(Locale.US, "%.2f", prefs.kokoroBaseSpeed)) }
    var bargeIn by remember { mutableStateOf(prefs.bargeInEnabled) }
    var wake by remember { mutableStateOf(wakeEnabled) }
    var phoneControl by remember { mutableStateOf(prefs.phoneControlEnabled) }
    var bubbleEnabled by remember { mutableStateOf(prefs.floatingBubbleEnabled) }
    var testResult by remember { mutableStateOf("") }
    var kokoroTestResult by remember { mutableStateOf("") }
    val accActive = KakiAccessibilityService.isConnected

    AlertDialog(
        onDismissRequest = onDismiss,
        containerColor = Color(0xFF141426),
        title = { Text("Settings", color = Color.White) },
        text = {
            Column(
                modifier = Modifier.verticalScroll(rememberScrollState()),
                verticalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                SectionLabel("On-Device Voice (S25)")
                Text(
                    if (customKokoro) "Voice: Custom Pocket TTS reference active" else "Voice: Pocket TTS FP32 (Sesame reference)",
                    color = Color(0xFF23E08A),
                    fontSize = 12.sp,
                )
                Text(
                    "STT: Parakeet-TDT-110M-EN INT8 · VAD: Silero",
                    color = Color(0xFF9EA4BA),
                    fontSize = 12.sp,
                )
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text("Live Barge-In (AEC)", color = Color.White, fontSize = 14.sp)
                        Text("Interrupt Kokoro speech naturally", color = Color(0xFF9EA4BA), fontSize = 12.sp)
                    }
                    Switch(checked = bargeIn, onCheckedChange = { bargeIn = it })
                }
                Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    OutlinedTextField(
                        value = speakerIdText,
                        onValueChange = { speakerIdText = it.filter(Char::isDigit).take(2) },
                        label = { Text("Speaker ID (0-53)") },
                        singleLine = true,
                        modifier = Modifier.weight(1f),
                    )
                    OutlinedTextField(
                        value = speedText,
                        onValueChange = { speedText = it.take(4) },
                        label = { Text("Speed (0.8-1.25)") },
                        singleLine = true,
                        modifier = Modifier.weight(1f),
                    )
                }

                OutlinedButton(
                    onClick = {
                        prefs.kokoroSpeakerId = speakerIdText.toIntOrNull()?.coerceIn(0, 53) ?: 3
                        prefs.kokoroBaseSpeed = speedText.toFloatOrNull()?.coerceIn(0.8f, 1.25f) ?: 1.0f
                        kokoroTestResult = "Loading Pocket TTS..."
                        onTestKokoro { msg -> kokoroTestResult = msg }
                    },
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Text("Test Voice (Offline)")
                }
                if (kokoroTestResult.isNotEmpty()) {
                    Text(kokoroTestResult, fontSize = 12.sp, color = Color(0xFF7BE8FF))
                }
                HorizontalDivider(color = Color(0x22FFFFFF))
                SectionLabel("Standalone LLM")
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text("Standalone Mode", color = Color.White, fontSize = 14.sp)
                        Text("Call Gemini directly from phone", color = Color(0xFF9EA4BA), fontSize = 12.sp)
                    }
                    Switch(checked = standalone, onCheckedChange = { standalone = it })
                }
                if (standalone) {
                    OutlinedTextField(
                        value = apiKey,
                        onValueChange = { apiKey = it },
                        label = { Text("Gemini API Key") },
                        singleLine = true,
                        modifier = Modifier.fillMaxWidth(),
                    )
                    OutlinedTextField(
                        value = model,
                        onValueChange = { model = it },
                        label = { Text("Gemini Model") },
                        singleLine = true,
                        modifier = Modifier.fillMaxWidth(),
                    )
                }

                HorizontalDivider(color = Color(0x22FFFFFF))
                SectionLabel("Identity")
                OutlinedTextField(
                    value = name,
                    onValueChange = { name = it },
                    label = { Text("Agent Name") },
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth(),
                )
                Text(
                    "Auto-detects English, Telugu & Hindi",
                    color = Color(0xFF9EA4BA),
                    fontSize = 12.sp,
                )

                HorizontalDivider(color = Color(0x22FFFFFF))
                SectionLabel("Phone & Assistant")
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text("Allow Phone Control", color = Color.White, fontSize = 14.sp)
                        Text("Alarms, timers, apps & screen touch", color = Color(0xFF9EA4BA), fontSize = 12.sp)
                    }
                    Switch(checked = phoneControl, onCheckedChange = { phoneControl = it })
                }
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text("Active Status Pill", color = Color.White, fontSize = 14.sp)
                        Text("Brief bottom pill only while active", color = Color(0xFF9EA4BA), fontSize = 12.sp)
                    }
                    if (bubbleEnabled && accActive) {
                        TextButton(onClick = onPreviewBubble) {
                            Text("Preview", fontSize = 12.sp, color = Color(0xFF7BE8FF))
                        }
                    }
                    Switch(
                        checked = bubbleEnabled,
                        onCheckedChange = {
                            bubbleEnabled = it
                            onFloatingBubbleChanged(it)
                        },
                    )
                }
                OutlinedButton(
                    onClick = onOpenAccessibility,
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Icon(Icons.Rounded.TouchApp, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(8.dp))
                    Text(if (accActive) "Screen Control (Active)" else "Enable Screen Control")
                }
                OutlinedButton(
                    onClick = onSetDefaultAssistant,
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Icon(Icons.Rounded.Assistant, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(8.dp))
                    Text("Set as Default Assistant (Recommended)")
                }
                Text(
                    "Zero notifications · hold power or swipe corner",
                    color = Color(0xFF9EA4BA),
                    fontSize = 12.sp,
                )
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text("Always-on Wake Word", color = Color.White, fontSize = 14.sp)
                        Text(
                            "Requires Android mic notification · turn off for zero notifications",
                            color = Color(0xFF9EA4BA),
                            fontSize = 12.sp,
                        )
                    }
                    Switch(checked = wake, onCheckedChange = { wake = it })
                }
                if (wake) {
                    OutlinedTextField(
                        value = aliases,
                        onValueChange = { aliases = it },
                        label = { Text("Wake Aliases (comma-separated)") },
                        singleLine = true,
                        modifier = Modifier.fillMaxWidth(),
                    )
                }

                HorizontalDivider(color = Color(0x22FFFFFF))
                SectionLabel("Optional Laptop Bridge")
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text("Connect to Laptop", color = Color.White, fontSize = 14.sp)
                        Text("Optional backend sync & laptop tools", color = Color(0xFF9EA4BA), fontSize = 12.sp)
                    }
                    Switch(checked = laptopBridge, onCheckedChange = { laptopBridge = it })
                }
                OutlinedTextField(
                    value = url,
                    onValueChange = { url = it },
                    label = { Text("Tailscale Server URL") },
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth(),
                )
                Row(verticalAlignment = Alignment.CenterVertically) {
                    TextButton(onClick = {
                        testResult = "Checking..."
                        onTestConnection(url) { st ->
                            testResult = if (st.ok) {
                                "OK · ${st.brainModel} + ${st.voiceEngine}"
                            } else {
                                "Error: ${st.detail.ifEmpty { st.brainState }}"
                            }
                        }
                    }) {
                        Text("Test Connection")
                    }
                    if (testResult.isNotEmpty()) {
                        Text(testResult, fontSize = 12.sp, color = Color(0xFF7BE8FF))
                    }
                }
            }
        },
        confirmButton = {
            Button(onClick = {
                prefs.phoneControlEnabled = phoneControl
                prefs.standaloneMode = standalone
                prefs.laptopBridgeEnabled = laptopBridge
                prefs.geminiApiKey = apiKey
                prefs.geminiModel = model
                prefs.kokoroSpeakerId = speakerIdText.toIntOrNull()?.coerceIn(0, 53) ?: 3
                prefs.kokoroBaseSpeed = speedText.toFloatOrNull()?.coerceIn(0.8f, 1.25f) ?: 1.0f
                prefs.bargeInEnabled = bargeIn
                onSave(name, aliases, url, wake)
            }) {
                Text("Save")
            }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) { Text("Cancel") }
        },
    )
}

@Composable
private fun AlarmDialog(
    prefs: Prefs,
    onDismiss: () -> Unit,
    onSave: (Boolean, Int, Int, Boolean, String) -> Unit,
    onTestNow: (String) -> Unit,
) {
    var enabled by remember { mutableStateOf(prefs.alarmEnabled) }
    var hourText by remember { mutableStateOf(String.format(Locale.US, "%02d", prefs.alarmHour)) }
    var minuteText by remember { mutableStateOf(String.format(Locale.US, "%02d", prefs.alarmMinute)) }
    var repeat by remember { mutableStateOf(prefs.alarmRepeatDaily) }
    var prompt by remember { mutableStateOf(prefs.alarmPrompt) }

    AlertDialog(
        onDismissRequest = onDismiss,
        containerColor = Color(0xFF141426),
        title = { Text("Wake-Up Call", color = Color.White) },
        text = {
            Column(
                modifier = Modifier.verticalScroll(rememberScrollState()),
                verticalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    Text("Enable Wake-Up Call", color = Color.White)
                    Switch(checked = enabled, onCheckedChange = { enabled = it })
                }
                Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    OutlinedTextField(
                        value = hourText,
                        onValueChange = { hourText = it.filter(Char::isDigit).take(2) },
                        label = { Text("Hour (0-23)") },
                        singleLine = true,
                        modifier = Modifier.weight(1f),
                    )
                    OutlinedTextField(
                        value = minuteText,
                        onValueChange = { minuteText = it.filter(Char::isDigit).take(2) },
                        label = { Text("Min (0-59)") },
                        singleLine = true,
                        modifier = Modifier.weight(1f),
                    )
                }
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    Text("Repeat daily", color = Color.White)
                    Switch(checked = repeat, onCheckedChange = { repeat = it })
                }
                OutlinedTextField(
                    value = prompt,
                    onValueChange = { prompt = it },
                    label = { Text("Wake-up greeting prompt") },
                    maxLines = 4,
                    modifier = Modifier.fillMaxWidth(),
                )
                OutlinedButton(
                    onClick = { onTestNow(prompt) },
                    modifier = Modifier.fillMaxWidth(),
                    colors = ButtonDefaults.outlinedButtonColors(contentColor = Color(0xFF00E5FF)),
                ) {
                    Text("Test Wake-Up Call Now")
                }
            }
        },
        confirmButton = {
            Button(onClick = {
                val h = hourText.toIntOrNull()?.coerceIn(0, 23) ?: prefs.alarmHour
                val m = minuteText.toIntOrNull()?.coerceIn(0, 59) ?: prefs.alarmMinute
                onSave(enabled, h, m, repeat, prompt)
            }) {
                Text("Save")
            }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) { Text("Cancel") }
        },
    )
}
