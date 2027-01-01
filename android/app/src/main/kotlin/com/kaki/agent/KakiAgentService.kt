package com.kaki.agent

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat
import com.kaki.agent.audio.ClauseChunker
import com.kaki.agent.cognition.AppraisalEngine
import com.kaki.agent.cognition.BehavioralSignals
import com.kaki.agent.cognition.CognitionStore
import com.kaki.agent.llm.DirectGeminiClient
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import org.json.JSONObject
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.atomic.AtomicBoolean

enum class PromptSource { MAIN_APP, OVERLAY, ASSIST, WAKE_WORD, RESUME }

data class AgentTranscriptTurn(
    val id: String,
    val isUser: Boolean,
    val text: String,
)

data class AgentCompletionInfo(
    val spokenText: String,
    val lastError: String,
    val taskCompleted: Boolean,
    val awaitingUserInput: Boolean,
    val lastUserWasGoodbye: Boolean,
    val source: PromptSource,
)

data class AgentRunSnapshot(
    val activeTaskId: String?,
    val goal: String,
    val status: String,
    val statusLabel: String,
    val isRunning: Boolean,
    val isSpeaking: Boolean,
    val stepCount: Int,
    val lastError: String,
    val turns: List<AgentTranscriptTurn>,
)

/**
 * Single source of truth Foreground Service owning Kaki's autonomous execution loop,
 * SQLite task ledger, transcript history, TTS streaming, and live notification controls.
 */
class KakiAgentService : Service() {

    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private lateinit var prefs: Prefs
    private lateinit var store: CognitionStore

    private val foregroundStarted = AtomicBoolean(false)
    private val stopRequested = AtomicBoolean(false)
    private val sessionId = UUID.randomUUID().toString().replace("-", "")

    @Volatile
    private var taskJob: Job? = null

    @Volatile
    private var playbackWatchJob: Job? = null

    @Volatile
    private var currentTaskId: String? = null

    @Volatile
    private var currentGoal: String = ""

    @Volatile
    private var currentStatus: String = "IDLE"

    @Volatile
    private var currentStatusLabel: String = "Ready"

    @Volatile
    private var currentStepCount: Int = 0

    @Volatile
    private var currentLastError: String = ""

    @Volatile
    private var currentSource: PromptSource = PromptSource.MAIN_APP

    @Volatile
    private var isGenerating: Boolean = false

    @Volatile
    private var isSpeaking: Boolean = false

    @Volatile
    private var lastBargeInRatio: Float = 1.0f

    override fun onCreate() {
        super.onCreate()
        prefs = Prefs(this)
        store = CognitionStore(this)
        ensureNotificationChannel()
        seedTurnsIfNeeded(store)
        val recent = store.getActiveOrRecentTask()
        if (recent != null && currentTaskId == null) {
            currentTaskId = recent.id
            currentGoal = recent.goal
            currentStatus = recent.status
            currentStepCount = store.recentTaskSteps(recent.id, 60).size
            currentStatusLabel = statusLabelFor(recent.status, currentStepCount)
            publishCurrentSnapshot()
        }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val action = intent?.action ?: ""
        when (action) {
            ACTION_STOP_TASK -> {
                safeStartForeground(buildNotification("Pausing task..."))
                handleStopTask()
                return START_NOT_STICKY
            }
            ACTION_RESUME_TASK -> {
                safeStartForeground(buildNotification("Checking paused task..."))
                handleResumeLastTask()
                return START_STICKY
            }
            ACTION_RUN_PROMPT -> {
                val reqId = intent?.getStringExtra(EXTRA_REQUEST_ID).orEmpty()
                val req = pendingRequests.remove(reqId)
                if (req == null) {
                    Log.w(TAG, "Missing pending request for id=$reqId")
                    if (!isGenerating) {
                        stopForegroundSafe()
                        stopSelf()
                    }
                    return START_NOT_STICKY
                }
                safeStartForeground(buildNotification(req.prompt.take(96)))
                startPromptExecution(req)
                return START_STICKY
            }
            else -> {
                safeStartForeground(buildNotification(currentStatusLabel))
                return START_NOT_STICKY
            }
        }
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onDestroy() {
        stopRequested.set(true)
        taskJob?.cancel()
        playbackWatchJob?.cancel()
        if (KakiVoiceStack.ready) {
            KakiVoiceStack.kokoroTts.cancel()
        }
        serviceScope.cancel()
        foregroundStarted.set(false)
        super.onDestroy()
    }

    private fun handleStopTask() {
        stopRequested.set(true)
        taskJob?.cancel()
        taskJob = null
        playbackWatchJob?.cancel()
        playbackWatchJob = null
        isGenerating = false
        isSpeaking = false
        if (KakiVoiceStack.ready) {
            KakiVoiceStack.kokoroTts.cancel()
        }
        val taskId = currentTaskId ?: store.getActiveOrRecentTask()?.id
        if (taskId != null) {
            store.updateTaskStatus(taskId, CognitionStore.STATUS_PAUSED, "Paused by user")
            currentTaskId = taskId
        }
        currentStatus = CognitionStore.STATUS_PAUSED
        currentStatusLabel = "Paused · tap Resume"
        currentLastError = ""
        publishCurrentSnapshot()
        updateNotification(currentStatusLabel)
        AgentUiBus.update(
            if (currentSource == PromptSource.OVERLAY || currentSource == PromptSource.ASSIST) {
                AgentVisualState.STANDBY
            } else {
                AgentVisualState.HIDDEN
            },
            if (currentSource == PromptSource.OVERLAY || currentSource == PromptSource.ASSIST) {
                "Paused"
            } else {
                ""
            },
        )
    }

    private fun handleResumeLastTask() {
        val task = store.getActiveOrRecentTask()
        if (task == null || task.status !in RESUMABLE_STATUSES) {
            currentStatusLabel = "No paused task to resume"
            publishCurrentSnapshot()
            updateNotification(currentStatusLabel)
            return
        }
        val prompt = "Resume and finish the task from where you left off. Goal: ${task.goal}"
        startPromptExecution(
            PendingRequest(
                prompt = prompt,
                source = PromptSource.RESUME,
                bargedIn = false,
                pauseBeforeSpeakMs = 0L,
                existingTaskId = task.id,
                onCompleted = null,
            ),
        )
    }

    private fun startPromptExecution(req: PendingRequest) {
        val cleanPrompt = req.prompt.trim()
        if (cleanPrompt.isEmpty()) return

        // Capture pre-cancel playback progress ratio before stopping TTS.
        if (KakiVoiceStack.ready) {
            lastBargeInRatio = KakiVoiceStack.kokoroTts.playbackProgressRatio()
        }

        // Cancel any prior run cleanly without marking the new task paused.
        stopRequested.set(false)
        taskJob?.cancel()
        playbackWatchJob?.cancel()
        if (KakiVoiceStack.ready) {
            KakiVoiceStack.kokoroTts.cancel()
        }

        currentSource = req.source
        currentLastError = ""
        currentStatus = CognitionStore.STATUS_RUNNING
        isGenerating = true
        isSpeaking = false
        val lastUserWasGoodbye = isGoodbyePhrase(cleanPrompt)

        val taskId = if (req.source == PromptSource.RESUME && !req.existingTaskId.isNullOrBlank()) {
            val existing = req.existingTaskId
            store.updateTaskStatus(existing, CognitionStore.STATUS_RUNNING, "Resuming task")
            currentStepCount = store.recentTaskSteps(existing, 1).lastOrNull()?.stepNum ?: 0
            existing
        } else {
            val created = store.createTask(cleanPrompt)
            currentStepCount = 0
            created
        }
        currentTaskId = taskId
        currentGoal = if (req.source == PromptSource.RESUME) {
            store.getActiveOrRecentTask()?.goal ?: cleanPrompt
        } else {
            cleanPrompt
        }
        currentStatusLabel = if (req.source == PromptSource.RESUME) "Resuming..." else "Starting..."

        val showUserBubble = !cleanPrompt.startsWith("I approved ")
        if (showUserBubble) {
            appendTranscriptTurn(isUser = true, text = cleanPrompt)
        }
        publishCurrentSnapshot()
        updateNotification(currentStatusLabel)
        AgentUiBus.update(AgentVisualState.THINKING, currentStatusLabel)

        taskJob = serviceScope.launch {
            var replyTurnId: String? = null
            var turnGen = -1
            try {
                if (!KakiVoiceStack.ready) {
                    currentStatusLabel = "Loading on-device voice..."
                    publishCurrentSnapshot()
                    updateNotification(currentStatusLabel)
                    val initRes = KakiVoiceStack.ensureInitialized(applicationContext)
                    if (initRes.isFailure) {
                        val err = initRes.exceptionOrNull()?.message ?: "Voice init failed"
                        handleFailure(taskId, err, req.source, lastUserWasGoodbye, req.onCompleted)
                        return@launch
                    }
                }

                // Persist user turn to SQLite episodic memory
                KakiVoiceStack.cognitionStore.appendTurn(isUser = true, text = cleanPrompt)

                val prosody = KakiVoiceStack.appraisalEngine.toKokoroProsody(
                    prefs.kokoroBaseSpeed,
                    prefs.kokoroSpeakerId,
                )
                val appraisalBlock = KakiVoiceStack.appraisalEngine.buildSystemContextBlock()
                val activeTaskBlock = KakiVoiceStack.cognitionStore.buildActiveTaskContextBlock()
                val history = KakiVoiceStack.cognitionStore.recentTurns(12)

                turnGen = KakiVoiceStack.kokoroTts.startNewTurn()
                startPlaybackWatcher(req.source)

                if (prefs.standaloneMode) {
                    if (prefs.geminiApiKey.isBlank()) {
                        val err = "Add Gemini API Key in Settings (or enable Laptop Bridge)"
                        handleFailure(taskId, err, req.source, lastUserWasGoodbye, req.onCompleted)
                        return@launch
                    }
                    currentStatusLabel = "Thinking..."
                    publishCurrentSnapshot()
                    updateNotification(currentStatusLabel)
                    AgentUiBus.update(AgentVisualState.THINKING, currentStatusLabel)

                    val stepOffset = currentStepCount
                    DirectGeminiClient.streamReply(
                        apiKey = prefs.geminiApiKey,
                        model = prefs.plannerModel,
                        agentName = prefs.agentName,
                        userText = cleanPrompt,
                        history = history,
                        appraisalBlock = appraisalBlock,
                        activeTaskBlock = activeTaskBlock,
                        enablePhoneTools = prefs.phoneControlEnabled,
                        enableRemoteBridge = prefs.laptopBridgeEnabled && prefs.serverUrl.isNotBlank(),
                        onToolStatus = { status ->
                            currentStatusLabel = status
                            publishCurrentSnapshot()
                            updateNotification(status)
                            if (isGenerating && !isSpeaking) {
                                AgentUiBus.update(AgentVisualState.ACTING, status)
                            }
                        },
                        onExecuteTool = { name, args ->
                            executeTool(name, args)
                        },
                        onStepRecorded = { stepNum, toolName, argsSummary, ok, resultSummary ->
                            val absoluteStep = stepOffset + stepNum
                            currentStepCount = absoluteStep
                            KakiVoiceStack.cognitionStore.appendTaskStep(
                                taskId = taskId,
                                stepNum = absoluteStep,
                                toolName = toolName,
                                argsSummary = argsSummary,
                                ok = ok,
                                resultSummary = resultSummary,
                            )
                            publishCurrentSnapshot()
                        },
                        onVisibleText = { visible ->
                            replyTurnId = upsertAssistantTurn(replyTurnId, visible)
                            publishCurrentSnapshot()
                            if (visible.isNotBlank()) {
                                val snippet = if (visible.length > 180) "..." + visible.takeLast(177) else visible
                                AgentUiBus.updatePartial(snippet)
                            }
                        },
                        onSpeakClause = { clause ->
                            if (turnGen >= 0) {
                                KakiVoiceStack.kokoroTts.enqueueClause(clause, prosody, turnGen)
                            }
                        },
                        onError = { msg ->
                            if (turnGen >= 0) KakiVoiceStack.kokoroTts.finishTurn(turnGen)
                            val rep = KakiVoiceStack.appraisalEngine.evaluateTurn(
                                BehavioralSignals(bargedIn = req.bargedIn, toolOrApiError = true),
                                null,
                                System.currentTimeMillis(),
                            )
                            KakiVoiceStack.cognitionStore.saveState(rep.updatedState)
                            handleFailure(taskId, msg, req.source, lastUserWasGoodbye, req.onCompleted)
                        },
                        onComplete = { result ->
                            if (turnGen >= 0) KakiVoiceStack.kokoroTts.finishTurn(turnGen)
                            isGenerating = false
                            val finalSpoken = result.spokenText
                            if (finalSpoken.isNotBlank()) {
                                replyTurnId = upsertAssistantTurn(replyTurnId, finalSpoken)
                                KakiVoiceStack.cognitionStore.appendTurn(isUser = false, text = finalSpoken)
                            }
                            val finalStatus = when {
                                result.awaitingUserInput -> CognitionStore.STATUS_AWAITING_USER
                                result.taskCompleted -> CognitionStore.STATUS_COMPLETED
                                else -> CognitionStore.STATUS_PAUSED
                            }
                            currentStatus = finalStatus
                            currentStatusLabel = statusLabelFor(finalStatus, currentStepCount)
                            currentLastError = ""
                            KakiVoiceStack.cognitionStore.updateTaskStatus(
                                taskId,
                                finalStatus,
                                finalSpoken.take(400),
                            )
                            val rep = KakiVoiceStack.appraisalEngine.evaluateTurn(
                                BehavioralSignals(
                                    bargedIn = req.bargedIn,
                                    bargeInProgressRatio = lastBargeInRatio,
                                    turnLatencyMs = result.latencyMs,
                                    userPauseBeforeSpeakMs = req.pauseBeforeSpeakMs,
                                ),
                                result.evaluation,
                                System.currentTimeMillis(),
                            )
                            KakiVoiceStack.cognitionStore.saveState(rep.updatedState)
                            KakiVoiceStack.cognitionStore.recordTrace(
                                System.currentTimeMillis(),
                                cleanPrompt,
                                finalSpoken,
                                rep,
                                req.bargedIn,
                            )
                            val ended = result.endConversation || lastUserWasGoodbye
                            Log.i(TAG, "Task completed taskId=${taskId.take(8)} status=$finalStatus endConv=${result.endConversation} ended=$ended")
                            publishCurrentSnapshot()
                            updateNotification(currentStatusLabel)
                            req.onCompleted?.invoke(
                                AgentCompletionInfo(
                                    spokenText = finalSpoken,
                                    lastError = "",
                                    taskCompleted = result.taskCompleted,
                                    awaitingUserInput = result.awaitingUserInput,
                                    lastUserWasGoodbye = ended,
                                    source = req.source,
                                ),
                            )
                        },
                    )
                } else {
                    // Laptop Bridge mode: stream response from connected host, speak locally via Pocket TTS.
                    currentStatusLabel = "Connecting to laptop bridge..."
                    publishCurrentSnapshot()
                    updateNotification(currentStatusLabel)
                    val chunker = ClauseChunker()
                    val fullRaw = StringBuilder()
                    var bridgeErr = ""
                    KakiClient.streamChat(
                        serverUrl = prefs.serverUrl,
                        text = cleanPrompt,
                        sessionId = sessionId,
                        onText = { chunk ->
                            val delta = if (fullRaw.isEmpty()) chunk else " $chunk"
                            fullRaw.append(delta)
                            for (c in chunker.push(delta)) {
                                if (turnGen >= 0) KakiVoiceStack.kokoroTts.enqueueClause(c, prosody, turnGen)
                            }
                            val visible = fullRaw.toString()
                            replyTurnId = upsertAssistantTurn(replyTurnId, visible)
                            publishCurrentSnapshot()
                            val snippet = if (visible.length > 180) "..." + visible.takeLast(177) else visible
                            AgentUiBus.updatePartial(snippet)
                        },
                        onAudio = { _, _ -> /* Ignored: TTS runs strictly on-device via Pocket TTS */ },
                        onError = { msg ->
                            bridgeErr = msg
                            if (turnGen >= 0) KakiVoiceStack.kokoroTts.finishTurn(turnGen)
                            handleFailure(taskId, msg, req.source, lastUserWasGoodbye, req.onCompleted)
                        },
                        onDone = {
                            if (bridgeErr.isNotEmpty()) return@streamChat
                            for (c in chunker.finish()) {
                                if (turnGen >= 0) KakiVoiceStack.kokoroTts.enqueueClause(c, prosody, turnGen)
                            }
                            if (turnGen >= 0) KakiVoiceStack.kokoroTts.finishTurn(turnGen)
                            isGenerating = false
                            val (spoken, eval) = AppraisalEngine.parseAndStripAppraisalTrailer(fullRaw.toString())
                            if (spoken.isNotBlank()) {
                                replyTurnId = upsertAssistantTurn(replyTurnId, spoken)
                                KakiVoiceStack.cognitionStore.appendTurn(isUser = false, text = spoken)
                            }
                            currentStatus = CognitionStore.STATUS_COMPLETED
                            currentStatusLabel = statusLabelFor(currentStatus, currentStepCount)
                            currentLastError = ""
                            KakiVoiceStack.cognitionStore.updateTaskStatus(
                                taskId,
                                currentStatus,
                                spoken.take(400),
                            )
                            val rep = KakiVoiceStack.appraisalEngine.evaluateTurn(
                                BehavioralSignals(
                                    bargedIn = req.bargedIn,
                                    userPauseBeforeSpeakMs = req.pauseBeforeSpeakMs,
                                ),
                                eval,
                                System.currentTimeMillis(),
                            )
                            KakiVoiceStack.cognitionStore.saveState(rep.updatedState)
                            KakiVoiceStack.cognitionStore.recordTrace(
                                System.currentTimeMillis(),
                                cleanPrompt,
                                spoken,
                                rep,
                                req.bargedIn,
                            )
                            publishCurrentSnapshot()
                            updateNotification(currentStatusLabel)
                            req.onCompleted?.invoke(
                                AgentCompletionInfo(
                                    spokenText = spoken,
                                    lastError = "",
                                    taskCompleted = true,
                                    awaitingUserInput = false,
                                    lastUserWasGoodbye = lastUserWasGoodbye,
                                    source = req.source,
                                ),
                            )
                        },
                        onStatus = { status ->
                            currentStatusLabel = status
                            publishCurrentSnapshot()
                            updateNotification(status)
                            if (isGenerating && !isSpeaking) {
                                AgentUiBus.update(AgentVisualState.ACTING, status)
                            }
                        },
                    )
                }
            } catch (_: CancellationException) {
                isGenerating = false
                if (stopRequested.get()) {
                    store.updateTaskStatus(taskId, CognitionStore.STATUS_PAUSED, "Paused by user")
                    currentStatus = CognitionStore.STATUS_PAUSED
                    currentStatusLabel = "Paused · tap Resume"
                    publishCurrentSnapshot()
                    updateNotification(currentStatusLabel)
                }
            } catch (e: Throwable) {
                val msg = e.message ?: e::class.java.simpleName
                Log.e(TAG, "Task execution failed: $msg", e)
                handleFailure(taskId, msg, req.source, lastUserWasGoodbye, req.onCompleted)
            }
        }
    }

    private fun handleFailure(
        taskId: String,
        message: String,
        source: PromptSource,
        lastUserWasGoodbye: Boolean,
        onCompleted: ((AgentCompletionInfo) -> Unit)?,
    ) {
        isGenerating = false
        currentStatus = CognitionStore.STATUS_FAILED
        currentStatusLabel = "Error · tap Resume"
        currentLastError = message
        store.updateTaskStatus(taskId, CognitionStore.STATUS_FAILED, message.take(400))
        publishCurrentSnapshot()
        updateNotification(message.take(96))
        AgentUiBus.updatePartial(message)
        AgentUiBus.update(
            if (source == PromptSource.OVERLAY || source == PromptSource.ASSIST) {
                AgentVisualState.STANDBY
            } else {
                AgentVisualState.HIDDEN
            },
            if (source == PromptSource.OVERLAY || source == PromptSource.ASSIST) "Error" else "",
        )
        onCompleted?.invoke(
            AgentCompletionInfo(
                spokenText = "",
                lastError = message,
                taskCompleted = false,
                awaitingUserInput = false,
                lastUserWasGoodbye = lastUserWasGoodbye,
                source = source,
            ),
        )
    }

    private suspend fun executeTool(name: String, args: JSONObject): ToolExecutionResult {
        if (name == "run_remote_task") {
            if (!prefs.laptopBridgeEnabled || prefs.serverUrl.isBlank()) {
                return ToolExecutionResult(false, "Laptop bridge is disabled in Settings.")
            }
            val task = args.optString("task", "").trim()
            if (task.isEmpty()) {
                return ToolExecutionResult(false, "Provide a remote task description.")
            }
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
            return if (remoteErr.isNotEmpty()) {
                ToolExecutionResult(false, "Remote host error: $remoteErr")
            } else {
                ToolExecutionResult(true, remoteOut.toString().ifBlank { "Remote task completed." })
            }
        }
        return PhoneActions.executeRich(this, name, args)
    }

    private fun startPlaybackWatcher(source: PromptSource) {
        playbackWatchJob?.cancel()
        playbackWatchJob = serviceScope.launch {
            while (
                isActive && (
                    isGenerating || (
                        KakiVoiceStack.ready &&
                            (KakiVoiceStack.kokoroTts.isBusy || KakiVoiceStack.audioPlayer.hasPendingWork)
                        )
                    )
            ) {
                val playingNow = KakiVoiceStack.ready && KakiVoiceStack.audioPlayer.isPlaying
                if (playingNow != isSpeaking) {
                    isSpeaking = playingNow
                    publishCurrentSnapshot()
                    if (playingNow) {
                        AgentUiBus.update(AgentVisualState.SPEAKING, "Speaking...")
                        updateNotification("Speaking...")
                    } else if (isGenerating) {
                        AgentUiBus.update(AgentVisualState.THINKING, currentStatusLabel)
                    }
                }
                delay(60L)
            }
            val changed = isSpeaking
            isSpeaking = false
            if (changed) publishCurrentSnapshot()
            if (!isGenerating) {
                val keepOverlay = source == PromptSource.OVERLAY ||
                    source == PromptSource.ASSIST ||
                    currentStatus == CognitionStore.STATUS_AWAITING_USER
                AgentUiBus.update(
                    if (keepOverlay) AgentVisualState.STANDBY else AgentVisualState.HIDDEN,
                    if (keepOverlay) currentStatusLabel else "",
                )
            }
        }
    }

    private fun publishCurrentSnapshot() {
        updateGlobalSnapshot(
            AgentRunSnapshot(
                activeTaskId = currentTaskId,
                goal = currentGoal,
                status = currentStatus,
                statusLabel = currentStatusLabel,
                isRunning = isGenerating,
                isSpeaking = isSpeaking,
                stepCount = currentStepCount,
                lastError = currentLastError,
                turns = snapshotTurnsCopy(),
            ),
        )
    }

    private fun statusLabelFor(status: String, steps: Int): String {
        val stepSuffix = if (steps > 0) " ($steps steps)" else ""
        return when (status) {
            CognitionStore.STATUS_RUNNING -> "Running$stepSuffix"
            CognitionStore.STATUS_COMPLETED -> "Completed$stepSuffix"
            CognitionStore.STATUS_AWAITING_USER -> "Waiting for you$stepSuffix"
            CognitionStore.STATUS_PAUSED -> "Paused$stepSuffix"
            CognitionStore.STATUS_FAILED -> "Failed$stepSuffix"
            else -> "Ready"
        }
    }

    private fun isGoodbyePhrase(text: String): Boolean {
        val cleaned = text.lowercase().trim(' ', ',', '.', '?', '!')
        // Minimal hard-interrupt fallback for offline/error turns; natural dismissals are
        // classified semantically by the LLM via endConversation / finish_task.end_conversation.
        return cleaned == "stop" || cleaned == "cancel"
    }

    private fun ensureNotificationChannel() {
        val nm = getSystemService(NotificationManager::class.java) ?: return
        val channel = NotificationChannel(
            CHANNEL_ID,
            "Autonomous Tasks",
            NotificationManager.IMPORTANCE_LOW,
        ).apply {
            description = "Live status and Stop/Resume controls for autonomous Kaki tasks."
            setShowBadge(false)
            setSound(null, null)
            enableVibration(false)
        }
        nm.createNotificationChannel(channel)
    }

    private fun buildNotification(statusText: String): Notification {
        val openIntent = PendingIntent.getActivity(
            this,
            20,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
        val stopIntent = PendingIntent.getService(
            this,
            21,
            Intent(this, KakiAgentService::class.java).setAction(ACTION_STOP_TASK),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
        val resumeIntent = PendingIntent.getService(
            this,
            22,
            Intent(this, KakiAgentService::class.java).setAction(ACTION_RESUME_TASK),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
        val title = if (currentGoal.isNotBlank()) {
            "${prefs.agentName} · ${currentGoal.take(36)}"
        } else {
            prefs.agentName
        }
        val text = if (currentStepCount > 0) {
            "Step $currentStepCount · $statusText"
        } else {
            statusText
        }
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_popup_sync)
            .setContentTitle(title)
            .setContentText(text)
            .setOngoing(isGenerating)
            .setOnlyAlertOnce(true)
            .setSilent(true)
            .setContentIntent(openIntent)
            .addAction(0, "Stop", stopIntent)
            .addAction(0, "Resume", resumeIntent)
            .setPriority(NotificationCompat.PRIORITY_LOW)
            .build()
    }

    private fun safeStartForeground(notification: Notification) {
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                startForeground(
                    NOTIFICATION_ID,
                    notification,
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC,
                )
            } else {
                startForeground(NOTIFICATION_ID, notification)
            }
            foregroundStarted.set(true)
        } catch (e: Exception) {
            Log.w(TAG, "safeStartForeground warning: ${e.message}")
        }
    }

    private fun stopForegroundSafe() {
        try {
            if (foregroundStarted.getAndSet(false)) {
                stopForeground(STOP_FOREGROUND_REMOVE)
            }
        } catch (e: Exception) {
            Log.w(TAG, "stopForegroundSafe warning: ${e.message}")
        }
    }

    private fun updateNotification(statusText: String) {
        try {
            val nm = getSystemService(NotificationManager::class.java) ?: return
            nm.notify(NOTIFICATION_ID, buildNotification(statusText))
        } catch (e: Exception) {
            Log.w(TAG, "updateNotification warning: ${e.message}")
        }
    }

    private data class PendingRequest(
        val prompt: String,
        val source: PromptSource,
        val bargedIn: Boolean,
        val pauseBeforeSpeakMs: Long,
        val existingTaskId: String? = null,
        val onCompleted: ((AgentCompletionInfo) -> Unit)?,
    )

    companion object {
        private const val TAG = "KakiAgentService"
        const val CHANNEL_ID = "kaki_agent_tasks"
        const val NOTIFICATION_ID = 1002

        const val ACTION_RUN_PROMPT = "com.kaki.agent.ACTION_RUN_PROMPT"
        const val ACTION_STOP_TASK = "com.kaki.agent.ACTION_STOP_TASK"
        const val ACTION_RESUME_TASK = "com.kaki.agent.ACTION_RESUME_TASK"
        private const val EXTRA_REQUEST_ID = "extra_request_id"

        private val RESUMABLE_STATUSES = setOf(
            CognitionStore.STATUS_PAUSED,
            CognitionStore.STATUS_RUNNING,
            CognitionStore.STATUS_AWAITING_USER,
            CognitionStore.STATUS_FAILED,
        )

        private val mainHandler = Handler(Looper.getMainLooper())
        private val snapshotListeners = CopyOnWriteArrayList<(AgentRunSnapshot) -> Unit>()
        private val pendingRequests = ConcurrentHashMap<String, PendingRequest>()
        private val turnsLock = Any()
        private val sharedTurns = ArrayList<AgentTranscriptTurn>()
        private val turnsSeeded = AtomicBoolean(false)

        @Volatile
        private var latestSnapshot = AgentRunSnapshot(
            activeTaskId = null,
            goal = "",
            status = "IDLE",
            statusLabel = "Ready",
            isRunning = false,
            isSpeaking = false,
            stepCount = 0,
            lastError = "",
            turns = emptyList(),
        )

        fun submitPrompt(
            context: Context,
            prompt: String,
            source: PromptSource,
            bargedIn: Boolean = false,
            pauseBeforeSpeakMs: Long = 0L,
            onCompleted: ((AgentCompletionInfo) -> Unit)? = null,
        ) {
            val clean = prompt.trim()
            if (clean.isEmpty()) return
            val appCtx = context.applicationContext
            val reqId = UUID.randomUUID().toString()
            pendingRequests[reqId] = PendingRequest(
                prompt = clean,
                source = source,
                bargedIn = bargedIn,
                pauseBeforeSpeakMs = pauseBeforeSpeakMs,
                onCompleted = onCompleted,
            )
            val intent = Intent(appCtx, KakiAgentService::class.java)
                .setAction(ACTION_RUN_PROMPT)
                .putExtra(EXTRA_REQUEST_ID, reqId)
            try {
                ContextCompat.startForegroundService(appCtx, intent)
            } catch (e: Exception) {
                Log.w(TAG, "startForegroundService failed, attempting startService: ${e.message}")
                try {
                    appCtx.startService(intent)
                } catch (e2: Exception) {
                    pendingRequests.remove(reqId)
                    Log.e(TAG, "Unable to start KakiAgentService: ${e2.message}", e2)
                    onCompleted?.invoke(
                        AgentCompletionInfo(
                            spokenText = "",
                            lastError = e2.message ?: "Unable to start agent service",
                            taskCompleted = false,
                            awaitingUserInput = false,
                            lastUserWasGoodbye = false,
                            source = source,
                        ),
                    )
                }
            }
        }

        fun stopActiveTask(context: Context) {
            val appCtx = context.applicationContext
            val intent = Intent(appCtx, KakiAgentService::class.java).setAction(ACTION_STOP_TASK)
            try {
                ContextCompat.startForegroundService(appCtx, intent)
            } catch (_: Exception) {
                try {
                    appCtx.startService(intent)
                } catch (e: Exception) {
                    Log.w(TAG, "stopActiveTask warning: ${e.message}")
                }
            }
        }

        fun resumeLastTask(context: Context) {
            val appCtx = context.applicationContext
            val intent = Intent(appCtx, KakiAgentService::class.java).setAction(ACTION_RESUME_TASK)
            try {
                ContextCompat.startForegroundService(appCtx, intent)
            } catch (_: Exception) {
                try {
                    appCtx.startService(intent)
                } catch (e: Exception) {
                    Log.w(TAG, "resumeLastTask warning: ${e.message}")
                }
            }
        }

        fun addSnapshotListener(listener: (AgentRunSnapshot) -> Unit) {
            snapshotListeners.add(listener)
            val snap = latestSnapshot
            mainHandler.post { listener(snap) }
        }

        fun removeSnapshotListener(listener: (AgentRunSnapshot) -> Unit) {
            snapshotListeners.remove(listener)
        }

        fun currentSnapshot(): AgentRunSnapshot = latestSnapshot

        private fun seedTurnsIfNeeded(store: CognitionStore) {
            if (!turnsSeeded.compareAndSet(false, true)) return
            try {
                val persisted = store.recentTurns(20)
                if (persisted.isEmpty()) return
                synchronized(turnsLock) {
                    if (sharedTurns.isEmpty()) {
                        for (t in persisted) {
                            sharedTurns.add(
                                AgentTranscriptTurn(
                                    id = UUID.randomUUID().toString(),
                                    isUser = t.isUser,
                                    text = t.text,
                                ),
                            )
                        }
                    }
                }
                updateGlobalSnapshot(latestSnapshot.copy(turns = snapshotTurnsCopy()))
            } catch (e: Exception) {
                Log.w(TAG, "Failed to seed persisted turns: ${e.message}")
            }
        }

        private fun appendTranscriptTurn(isUser: Boolean, text: String): String {
            val id = UUID.randomUUID().toString()
            synchronized(turnsLock) {
                sharedTurns.add(AgentTranscriptTurn(id = id, isUser = isUser, text = text))
                while (sharedTurns.size > 60) {
                    sharedTurns.removeAt(0)
                }
            }
            return id
        }

        private fun upsertAssistantTurn(existingId: String?, text: String): String {
            val clean = text.trim()
            if (clean.isEmpty()) return existingId ?: ""
            synchronized(turnsLock) {
                if (!existingId.isNullOrBlank()) {
                    val idx = sharedTurns.indexOfFirst { it.id == existingId }
                    if (idx >= 0) {
                        sharedTurns[idx] = sharedTurns[idx].copy(text = clean)
                        return existingId
                    }
                }
                val newId = UUID.randomUUID().toString()
                sharedTurns.add(AgentTranscriptTurn(id = newId, isUser = false, text = clean))
                while (sharedTurns.size > 60) {
                    sharedTurns.removeAt(0)
                }
                return newId
            }
        }

        private fun snapshotTurnsCopy(): List<AgentTranscriptTurn> =
            synchronized(turnsLock) { sharedTurns.toList() }

        private fun updateGlobalSnapshot(snapshot: AgentRunSnapshot) {
            latestSnapshot = snapshot
            mainHandler.post {
                for (listener in snapshotListeners) {
                    listener(snapshot)
                }
            }
        }
    }
}
