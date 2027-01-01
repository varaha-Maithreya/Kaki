package com.kaki.agent.llm

import android.util.Log
import com.kaki.agent.ToolExecutionResult
import com.kaki.agent.audio.ClauseChunker
import com.kaki.agent.cognition.AppraisalEngine
import com.kaki.agent.cognition.CognitiveEvaluation
import com.kaki.agent.cognition.EpisodicTurn
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedReader
import java.io.InputStreamReader
import java.net.HttpURLConnection
import java.net.URL

data class DirectReplyResult(
    val spokenText: String,
    val evaluation: CognitiveEvaluation?,
    val latencyMs: Long,
    val taskCompleted: Boolean = true,
    val awaitingUserInput: Boolean = false,
    val toolStepsExecuted: Int = 0,
    val endConversation: Boolean = false,
)

/**
 * Pure JVM policy deciding whether an assistant text-only step looks like unexecuted
 * narration or an unfinished tool sequence that requires a continuation nudge.
 */
object AgentContinuationPolicy {
    private val HOLD_PHRASES = listOf(
        "just a moment",
        "hang on",
        "hold on",
        "one moment",
        "one sec",
        "one second",
        "be right back",
    )

    private val DEFERRED_ACTION_REGEX = Regex(
        """\b(?:i['\u2019]?ll|i will|let me|going to)\s+(?:just\s+|quickly\s+)?(?:check|open|set|send|find|look|search|pull|read|tap|type|swipe|navigate|add|start|run|handle|take|grab|get|play|pause|mute|turn|call|message|reply|email|launch|scroll|close|create|schedule|enable|disable|show|fetch)\b""",
    )

    private val PROGRESSIVE_ACTION_REGEX = Regex(
        """(?:^|[.!?]\s+|\b(?:i['\u2019]?m|i am|now|currently)\s+)(?:checking|opening|setting|sending|looking up|searching|pulling up|navigating|tapping|scrolling|reading)\b""",
    )

    fun needsContinuationNudge(
        stepText: String,
        userText: String,
        executedToolCount: Int,
        hasActiveTask: Boolean,
    ): Boolean {
        if (hasActiveTask && executedToolCount > 0) return true
        val normalized = stepText.lowercase().replace(Regex("\\s+"), " ").trim()
        if (normalized.isEmpty()) return false
        if (HOLD_PHRASES.any { normalized.contains(it) }) return true
        if (DEFERRED_ACTION_REGEX.containsMatchIn(normalized)) return true
        if (PROGRESSIVE_ACTION_REGEX.containsMatchIn(normalized)) return true
        return false
    }
}

/**
 * Standalone Gemini SSE autonomous operator with multi-step function calling,
 * multimodal screenshot feedback, anti-ghosting continuation enforcement, and
 * explicit `finish_task` completion gating.
 */
object DirectGeminiClient {

    suspend fun streamReply(
        apiKey: String,
        model: String,
        agentName: String,
        userText: String,
        history: List<EpisodicTurn>,
        appraisalBlock: String,
        activeTaskBlock: String = "",
        enablePhoneTools: Boolean = true,
        enableRemoteBridge: Boolean = false,
        onToolStatus: (String) -> Unit = {},
        onExecuteTool: suspend (name: String, args: JSONObject) -> ToolExecutionResult,
        onStepRecorded: (stepNum: Int, toolName: String, argsSummary: String, ok: Boolean, resultSummary: String) -> Unit = { _, _, _, _, _ -> },
        onVisibleText: (String) -> Unit,
        onSpeakClause: (String) -> Unit,
        onError: (String) -> Unit,
        onComplete: (DirectReplyResult) -> Unit,
    ) = withContext(Dispatchers.IO) {
        val cleanKey = apiKey.trim()
        if (cleanKey.isEmpty()) {
            onError("Add your Gemini API key in Settings")
            return@withContext
        }
        val cleanModel = model.trim().ifEmpty { DEFAULT_MODEL }
        val startMs = System.currentTimeMillis()
        try {
            val systemText = buildSystemPrompt(
                agentName = agentName,
                appraisalBlock = appraisalBlock,
                activeTaskBlock = activeTaskBlock,
                enablePhoneTools = enablePhoneTools,
                enableRemoteBridge = enableRemoteBridge,
            )

            val contents = JSONArray()
            for (turn in history.takeLast(12)) {
                contents.put(
                    JSONObject()
                        .put("role", if (turn.isUser) "user" else "model")
                        .put("parts", JSONArray().put(JSONObject().put("text", turn.text))),
                )
            }
            contents.put(
                JSONObject()
                    .put("role", "user")
                    .put("parts", JSONArray().put(JSONObject().put("text", userText))),
            )

            val toolsArray = buildToolsArray(enablePhoneTools, enableRemoteBridge)
            val endpoint =
                "https://generativelanguage.googleapis.com/v1beta/models/$cleanModel:streamGenerateContent?alt=sse&key=$cleanKey"
            val hasTools = enablePhoneTools || enableRemoteBridge
            var totalToolSteps = 0
            var nudgesUsed = 0
            var lastEval: CognitiveEvaluation? = null
            var imagesStrippedForEndpoint = false
            var firstClauseTime = 0L

            fun emitFinalSpeech(text: String) {
                val clean = text.trim()
                if (clean.isEmpty()) return
                onVisibleText(clean)
                val chunker = ClauseChunker()
                val emitted = chunker.push(clean) + chunker.finish()
                for (clause in emitted) {
                    if (firstClauseTime == 0L) firstClauseTime = System.currentTimeMillis()
                    onSpeakClause(clause)
                }
            }

            for (step in 0 until MAX_TOOL_STEPS) {
                currentCoroutineContext().ensureActive()
                val requestContents = if (imagesStrippedForEndpoint) {
                    stripInlineDataFromContents(contents)
                } else {
                    contents
                }
                val stepResult = runSseStep(
                    endpoint = endpoint,
                    model = cleanModel,
                    systemText = systemText,
                    contents = requestContents,
                    toolsArray = toolsArray,
                    step = step,
                )

                val errCode = stepResult.httpErrorCode
                if (errCode != null) {
                    if (errCode == 400 && !imagesStrippedForEndpoint && contentsContainInlineData(requestContents)) {
                        Log.w(TAG, "HTTP 400 with image inlineData; retrying step=$step with screenshots stripped")
                        imagesStrippedForEndpoint = true
                        val retryResult = runSseStep(
                            endpoint = endpoint,
                            model = cleanModel,
                            systemText = systemText,
                            contents = stripInlineDataFromContents(contents),
                            toolsArray = toolsArray,
                            step = step,
                        )
                        if (retryResult.httpErrorCode != null) {
                            onError(retryResult.httpErrorMessage ?: "HTTP ${retryResult.httpErrorCode}")
                            return@withContext
                        }
                        if (!processStepOutcome(
                                stepResult = retryResult,
                                userText = userText,
                                hasTools = hasTools,
                                contents = contents,
                                step = step,
                                totalToolSteps = totalToolSteps,
                                nudgesUsed = nudgesUsed,
                                onUpdateToolSteps = { totalToolSteps = it },
                                onUpdateNudges = { nudgesUsed = it },
                                onUpdateEval = { if (it != null) lastEval = it },
                                onToolStatus = onToolStatus,
                                onExecuteTool = onExecuteTool,
                                onStepRecorded = onStepRecorded,
                                onEmitFinal = { spoken, eval, completed, awaiting, endConv ->
                                    val finalEval = eval ?: lastEval
                                    emitFinalSpeech(spoken)
                                    val elapsed = if (firstClauseTime > 0L) {
                                        firstClauseTime - startMs
                                    } else {
                                        System.currentTimeMillis() - startMs
                                    }
                                    onComplete(
                                        DirectReplyResult(
                                            spokenText = spoken,
                                            evaluation = finalEval,
                                            latencyMs = elapsed.coerceAtLeast(0L),
                                            taskCompleted = completed,
                                            awaitingUserInput = awaiting,
                                            toolStepsExecuted = totalToolSteps,
                                            endConversation = endConv,
                                        ),
                                    )
                                },
                            )
                        ) {
                            return@withContext
                        }
                        continue
                    }
                    onError(stepResult.httpErrorMessage ?: "HTTP $errCode")
                    return@withContext
                }

                val shouldContinue = processStepOutcome(
                    stepResult = stepResult,
                    userText = userText,
                    hasTools = hasTools,
                    contents = contents,
                    step = step,
                    totalToolSteps = totalToolSteps,
                    nudgesUsed = nudgesUsed,
                    onUpdateToolSteps = { totalToolSteps = it },
                    onUpdateNudges = { nudgesUsed = it },
                    onUpdateEval = { if (it != null) lastEval = it },
                    onToolStatus = onToolStatus,
                    onExecuteTool = onExecuteTool,
                    onStepRecorded = onStepRecorded,
                    onEmitFinal = { spoken, eval, completed, awaiting, endConv ->
                        val finalEval = eval ?: lastEval
                        emitFinalSpeech(spoken)
                        val elapsed = if (firstClauseTime > 0L) {
                            firstClauseTime - startMs
                        } else {
                            System.currentTimeMillis() - startMs
                        }
                        Log.i(
                            TAG,
                            "Complete spokenLen=${spoken.length} steps=$totalToolSteps completed=$completed awaiting=$awaiting endConv=$endConv latencyMs=$elapsed",
                        )
                        onComplete(
                            DirectReplyResult(
                                spokenText = spoken,
                                evaluation = finalEval,
                                latencyMs = elapsed.coerceAtLeast(0L),
                                taskCompleted = completed,
                                awaitingUserInput = awaiting,
                                toolStepsExecuted = totalToolSteps,
                                endConversation = endConv,
                            ),
                        )
                    },
                )
                if (!shouldContinue) {
                    return@withContext
                }
            }

            val limitSummary = "I reached the maximum of $MAX_TOOL_STEPS steps without finishing. Tap Resume if you want me to continue."
            emitFinalSpeech(limitSummary)
            val elapsed = if (firstClauseTime > 0L) firstClauseTime - startMs else System.currentTimeMillis() - startMs
            onComplete(
                DirectReplyResult(
                    spokenText = limitSummary,
                    evaluation = lastEval,
                    latencyMs = elapsed.coerceAtLeast(0L),
                    taskCompleted = false,
                    awaitingUserInput = false,
                    toolStepsExecuted = totalToolSteps,
                ),
            )
        } catch (e: CancellationException) {
            Log.i(TAG, "Gemini stream cancelled")
            throw e
        } catch (e: Exception) {
            Log.e(TAG, "Gemini stream exception: ${e.message}", e)
            onError(e.message ?: "Gemini stream failed")
        }
    }

    private data class StepResult(
        val stepRaw: String,
        val modelParts: JSONArray,
        val pendingCalls: List<JSONObject>,
        val httpErrorCode: Int? = null,
        val httpErrorMessage: String? = null,
    )

    private suspend fun processStepOutcome(
        stepResult: StepResult,
        userText: String,
        hasTools: Boolean,
        contents: JSONArray,
        step: Int,
        totalToolSteps: Int,
        nudgesUsed: Int,
        onUpdateToolSteps: (Int) -> Unit,
        onUpdateNudges: (Int) -> Unit,
        onUpdateEval: (CognitiveEvaluation?) -> Unit,
        onToolStatus: (String) -> Unit,
        onExecuteTool: suspend (name: String, args: JSONObject) -> ToolExecutionResult,
        onStepRecorded: (stepNum: Int, toolName: String, argsSummary: String, ok: Boolean, resultSummary: String) -> Unit,
        onEmitFinal: (spoken: String, eval: CognitiveEvaluation?, completed: Boolean, awaiting: Boolean, endConversation: Boolean) -> Unit,
    ): Boolean {
        val (stepSpoken, stepEval) = AppraisalEngine.parseAndStripAppraisalTrailer(stepResult.stepRaw)
        if (stepEval != null) onUpdateEval(stepEval)

        if (stepResult.pendingCalls.isEmpty()) {
            val isDismissal = stepEval?.endConversation == true
            val shouldNudge = !isDismissal && AgentContinuationPolicy.needsContinuationNudge(
                stepText = stepSpoken,
                userText = userText,
                executedToolCount = totalToolSteps,
                hasActiveTask = hasTools,
            )
            if (shouldNudge && nudgesUsed < MAX_CONTINUATION_NUDGES) {
                val nextNudge = nudgesUsed + 1
                onUpdateNudges(nextNudge)
                Log.i(TAG, "Anti-ghosting nudge #$nextNudge at step=$step tools=$totalToolSteps")
                val modelText = stepResult.stepRaw.ifBlank { "(awaiting next tool action)" }
                contents.put(
                    JSONObject()
                        .put("role", "model")
                        .put("parts", JSONArray().put(JSONObject().put("text", modelText))),
                )
                contents.put(
                    JSONObject()
                        .put("role", "user")
                        .put("parts", JSONArray().put(JSONObject().put("text", CONTINUATION_NUDGE))),
                )
                onToolStatus("Continuing task...")
                return true
            }
            onEmitFinal(stepSpoken, stepEval, true, false, isDismissal)
            return false
        }

        // Echo exact model turn (preserving thoughtSignature on Gemini 3.x / 2.5 parts)
        val turnParts = JSONArray()
        if (stepResult.stepRaw.isNotEmpty()) {
            turnParts.put(JSONObject().put("text", stepResult.stepRaw))
        }
        for (i in 0 until stepResult.modelParts.length()) {
            turnParts.put(stepResult.modelParts.get(i))
        }
        contents.put(JSONObject().put("role", "model").put("parts", turnParts))

        var finishCallArgs: JSONObject? = null
        val regularCalls = mutableListOf<JSONObject>()
        for (part in stepResult.pendingCalls) {
            val fc = part.optJSONObject("functionCall") ?: continue
            if (fc.optString("name", "") == "finish_task") {
                finishCallArgs = fc.optJSONObject("args") ?: JSONObject()
            } else {
                regularCalls.add(fc)
            }
        }

        var stepCount = totalToolSteps
        val responseParts = JSONArray()
        val screenshotPayloads = mutableListOf<String>()

        for (fc in regularCalls) {
            val name = fc.optString("name", "")
            val args = fc.optJSONObject("args") ?: JSONObject()
            stepCount++
            onUpdateToolSteps(stepCount)
            val argsSummary = summarizeArgs(args)
            onToolStatus("Step $stepCount: $name...")
            Log.i(TAG, "Tool call step=$step (#$stepCount) name=$name args=$argsSummary")
            val execRes = try {
                onExecuteTool(name, args)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                ToolExecutionResult(false, e.message ?: "Tool '$name' failed")
            }
            Log.i(
                TAG,
                "Tool result name=$name ok=${execRes.ok} len=${execRes.text.length} hasShot=${!execRes.screenshotJpegBase64.isNullOrBlank()}",
            )
            onStepRecorded(stepCount, name, argsSummary, execRes.ok, execRes.text.take(240))
            val respObj = JSONObject()
                .put("ok", execRes.ok)
                .put("result", execRes.text.take(12000))
            responseParts.put(
                JSONObject().put(
                    "functionResponse",
                    JSONObject()
                        .put("name", name)
                        .put("response", respObj),
                ),
            )
            val b64 = execRes.screenshotJpegBase64
            if (!b64.isNullOrBlank()) {
                screenshotPayloads.add(b64)
            }
        }

        if (finishCallArgs != null) {
            val needsInput = finishCallArgs.optBoolean("needs_user_input", false)
            val finishEndConv = finishCallArgs.optBoolean("end_conversation", false)
            val rawQuestion = finishCallArgs.optString("question", "")
            val rawSummary = finishCallArgs.optString("summary", "")
            val (cleanQuestion, qEval) = AppraisalEngine.parseAndStripAppraisalTrailer(rawQuestion)
            val (cleanSummary, sEval) = AppraisalEngine.parseAndStripAppraisalTrailer(rawSummary)
            val finalEval = sEval ?: qEval ?: stepEval
            if (finalEval != null) onUpdateEval(finalEval)

            val chosenText = when {
                needsInput && cleanQuestion.isNotBlank() -> cleanQuestion
                cleanSummary.isNotBlank() -> cleanSummary
                cleanQuestion.isNotBlank() -> cleanQuestion
                else -> stepSpoken
            }
            val shouldEnd = finishEndConv || (finalEval?.endConversation == true)
            stepCount++
            onUpdateToolSteps(stepCount)
            onStepRecorded(
                stepCount,
                "finish_task",
                "needs_input=$needsInput end_conv=$shouldEnd",
                true,
                chosenText.take(240),
            )
            onEmitFinal(chosenText, finalEval, !needsInput, needsInput, shouldEnd)
            return false
        }

        for (b64 in screenshotPayloads) {
            responseParts.put(
                JSONObject().put(
                    "inlineData",
                    JSONObject()
                        .put("mimeType", "image/jpeg")
                        .put("data", b64),
                ),
            )
        }
        contents.put(JSONObject().put("role", "user").put("parts", responseParts))
        return true
    }

    private suspend fun runSseStep(
        endpoint: String,
        model: String,
        systemText: String,
        contents: JSONArray,
        toolsArray: JSONArray,
        step: Int,
    ): StepResult {
        val bodyObj = JSONObject()
            .put(
                "systemInstruction",
                JSONObject().put("parts", JSONArray().put(JSONObject().put("text", systemText))),
            )
            .put("contents", contents)
            .put(
                "generationConfig",
                JSONObject()
                    .put("temperature", 0.75)
                    .put("maxOutputTokens", MAX_OUTPUT_TOKENS),
            )
        if (toolsArray.length() > 0) {
            bodyObj.put("tools", JSONArray().put(JSONObject().put("functionDeclarations", toolsArray)))
        }

        val payloadBytes = bodyObj.toString().toByteArray(Charsets.UTF_8)
        var conn: HttpURLConnection? = null
        val stepRaw = StringBuilder()
        val modelParts = JSONArray()
        val pendingCalls = mutableListOf<JSONObject>()

        try {
            conn = (URL(endpoint).openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                doOutput = true
                connectTimeout = 10000
                readTimeout = 45000
                setRequestProperty("Content-Type", "application/json")
                setRequestProperty("Accept", "text/event-stream")
                setFixedLengthStreamingMode(payloadBytes.size)
            }
            conn.outputStream.use { it.write(payloadBytes) }

            val code = conn.responseCode
            Log.i(TAG, "POST step=$step model=$model tools=${toolsArray.length()} -> HTTP $code")
            if (code !in 200..299) {
                val errBody = conn.errorStream?.bufferedReader()?.use { it.readText() } ?: ""
                val msg = try {
                    JSONObject(errBody).optJSONObject("error")?.optString("message")
                        ?.take(180)?.ifEmpty { "HTTP $code" } ?: "HTTP $code"
                } catch (_: Exception) {
                    "HTTP $code"
                }
                Log.w(TAG, "Gemini error HTTP $code: $msg")
                return StepResult("", JSONArray(), emptyList(), code, msg)
            }

            BufferedReader(InputStreamReader(conn.inputStream, Charsets.UTF_8)).use { reader ->
                while (true) {
                    currentCoroutineContext().ensureActive()
                    val line = reader.readLine() ?: break
                    if (!line.startsWith("data:")) continue
                    val data = line.removePrefix("data:").trim()
                    if (data.isEmpty() || data == "[DONE]") continue
                    val parsed = extractChunkParts(data)
                    if (parsed.textDelta.isNotEmpty()) {
                        stepRaw.append(parsed.textDelta)
                    }
                    for (part in parsed.callParts) {
                        modelParts.put(part)
                        pendingCalls.add(part)
                    }
                }
            }
        } finally {
            conn?.disconnect()
        }
        return StepResult(stepRaw.toString(), modelParts, pendingCalls)
    }

    private fun buildSystemPrompt(
        agentName: String,
        appraisalBlock: String,
        activeTaskBlock: String,
        enablePhoneTools: Boolean,
        enableRemoteBridge: Boolean,
    ): String = buildString {
        append("You are ").append(agentName)
        append(", an autonomous spoken voice companion and device operator running natively on Android.\n")
        append("Respond naturally for spoken audio: concise, candid, warm, conversational contractions, zero markdown bullets or emojis.\n")
        append("EXECUTION PROTOCOL (CRITICAL):\n")
        append("- NEVER narrate future actions like 'I will open X', 'Let me check Y', or 'Checking now' and stop.\n")
        append("- When the user asks for an action, emit the concrete tool call immediately without filler prose.\n")
        append("- After every tool call, inspect the real returned screen tree, screenshot (if provided), or tool result before choosing the next step.\n")
        append("- Keep executing steps autonomously until the goal is verified complete on screen or explicit confirmation is required.\n")
        append("- Always ask for explicit confirmation (via finish_task with needs_user_input=true and a concise question) before irreversible message sends, payments, purchases, or job submissions.\n")
        append("- When the task is verified complete or requires user input/confirmation, ALWAYS call finish_task with a spoken summary (or question). For simple factual/conversational replies that need no tools, you may reply directly.\n")
        if (enablePhoneTools) {
            append("You have live Android phone tools: open_app, list_apps, read_screen (supports include_screenshot=true), take_screenshot, wait (200-5000 ms), tap, type, swipe, nav, set_alarm, set_timer, add_calendar_event, read_notifications, open_url, media, finish_task.\n")
            append("Use read_screen with include_screenshot=true or take_screenshot whenever UI structure is sparse, visual layout matters, or after navigating to verify state.\n")
        }
        if (enableRemoteBridge) {
            append("You also have run_remote_task to delegate higher-compute, laptop/desktop, email, workspace, or browser automation tasks (such as job applications) to the user's connected host.\n")
        } else {
            append("The remote laptop/desktop bridge is currently disabled in Settings. If a task requires desktop compute or headless browser automation, say so plainly via finish_task.\n")
        }
        append("Never invent actions, UI labels, or screen contents you did not actually observe in a successful tool result. If read_screen or take_screenshot fails (for example, Accessibility Screen Control is disabled), do NOT retry blindly or guess what is on screen — immediately call finish_task with needs_user_input=true stating the exact error and asking the user to enable Screen Control (Accessibility) in Settings.\n\n")
        if (activeTaskBlock.isNotBlank()) {
            append(activeTaskBlock).append("\n\n")
        }
        append(appraisalBlock)
    }

    private fun contentsContainInlineData(contents: JSONArray): Boolean {
        for (i in 0 until contents.length()) {
            val parts = contents.optJSONObject(i)?.optJSONArray("parts") ?: continue
            for (j in 0 until parts.length()) {
                if (parts.optJSONObject(j)?.has("inlineData") == true) return true
            }
        }
        return false
    }

    private fun stripInlineDataFromContents(contents: JSONArray): JSONArray {
        val cleaned = JSONArray()
        for (i in 0 until contents.length()) {
            val msg = contents.optJSONObject(i) ?: continue
            val role = msg.optString("role", "")
            val parts = msg.optJSONArray("parts") ?: continue
            val keptParts = JSONArray()
            for (j in 0 until parts.length()) {
                val p = parts.optJSONObject(j) ?: continue
                if (!p.has("inlineData")) {
                    keptParts.put(p)
                }
            }
            if (keptParts.length() > 0) {
                cleaned.put(JSONObject().put("role", role).put("parts", keptParts))
            }
        }
        return cleaned
    }

    private fun summarizeArgs(args: JSONObject): String {
        val raw = args.toString()
        return if (raw.length <= 160) raw else raw.take(157) + "..."
    }

    private data class ParsedChunk(
        val textDelta: String,
        val callParts: List<JSONObject>,
    )

    private fun extractChunkParts(jsonLine: String): ParsedChunk {
        val textSb = StringBuilder()
        val calls = mutableListOf<JSONObject>()
        try {
            val obj = JSONObject(jsonLine)
            val cands = obj.optJSONArray("candidates") ?: return ParsedChunk("", emptyList())
            if (cands.length() == 0) return ParsedChunk("", emptyList())
            val parts = cands.getJSONObject(0)
                .optJSONObject("content")
                ?.optJSONArray("parts") ?: return ParsedChunk("", emptyList())
            for (i in 0 until parts.length()) {
                val p = parts.optJSONObject(i) ?: continue
                if (p.has("functionCall")) {
                    calls.add(p)
                } else if (p.has("text")) {
                    textSb.append(p.optString("text", ""))
                }
            }
        } catch (_: Exception) {
        }
        return ParsedChunk(textSb.toString(), calls)
    }

    private fun fnDecl(
        name: String,
        description: String,
        props: JSONObject,
        required: List<String> = emptyList(),
    ): JSONObject {
        val schema = JSONObject()
            .put("type", "OBJECT")
            .put("properties", props)
        if (required.isNotEmpty()) {
            schema.put("required", JSONArray(required))
        }
        return JSONObject()
            .put("name", name)
            .put("description", description)
            .put("parameters", schema)
    }

    private fun strProp(desc: String) = JSONObject().put("type", "STRING").put("description", desc)
    private fun intProp(desc: String) = JSONObject().put("type", "INTEGER").put("description", desc)
    private fun boolProp(desc: String) = JSONObject().put("type", "BOOLEAN").put("description", desc)

    private fun buildToolsArray(enablePhoneTools: Boolean, enableRemoteBridge: Boolean): JSONArray {
        val arr = JSONArray()
        if (enablePhoneTools) {
            arr.put(
                fnDecl(
                    "open_app",
                    "Launch an installed Android app by name or package ID, then return the visible screen tree if Accessibility is enabled.",
                    JSONObject().put("app_name", strProp("App display name (e.g. WhatsApp, Chrome, Clock) or package name.")),
                    listOf("app_name"),
                ),
            )
            arr.put(
                fnDecl(
                    "list_apps",
                    "List installed launchable Android apps, optionally filtered by substring query.",
                    JSONObject().put("query", strProp("Optional filter substring.")),
                ),
            )
            arr.put(
                fnDecl(
                    "read_screen",
                    "Read the currently visible screen UI elements with element IDs and coordinates (requires Accessibility).",
                    JSONObject().put(
                        "include_screenshot",
                        boolProp("If true, also attach a JPEG screenshot of the current screen for visual verification."),
                    ),
                ),
            )
            arr.put(
                fnDecl(
                    "take_screenshot",
                    "Capture a JPEG screenshot of the current screen along with a concise screen summary (requires Accessibility API 30+).",
                    JSONObject(),
                ),
            )
            arr.put(
                fnDecl(
                    "wait",
                    "Wait for UI settling/loading between 200 and 5000 ms, then return the updated visible screen state.",
                    JSONObject().put("ms", intProp("Wait duration in milliseconds (200-5000).")),
                ),
            )
            arr.put(
                fnDecl(
                    "tap",
                    "Tap a UI element by element_id from read_screen, visible text, or (x, y) coordinates.",
                    JSONObject()
                        .put("element_id", intProp("Element ID from read_screen."))
                        .put("text", strProp("Visible label or content description."))
                        .put("x", intProp("Screen X coordinate."))
                        .put("y", intProp("Screen Y coordinate."))
                        .put("long_press", boolProp("Hold gesture if true.")),
                ),
            )
            arr.put(
                fnDecl(
                    "type",
                    "Type text into an editable field (optionally targeting element_id, clearing first, or pressing enter).",
                    JSONObject()
                        .put("text", strProp("Text to enter."))
                        .put("element_id", intProp("Optional editable element ID from read_screen."))
                        .put("clear", boolProp("Clear existing text first."))
                        .put("submit", boolProp("Press IME enter/send after typing.")),
                    listOf("text"),
                ),
            )
            arr.put(
                fnDecl(
                    "swipe",
                    "Swipe on the screen by direction (up, down, left, right) and distance (short, medium, long), or explicit coordinates.",
                    JSONObject()
                        .put("direction", strProp("up, down, left, or right."))
                        .put("distance", strProp("short, medium, or long."))
                        .put("x1", intProp("Start X."))
                        .put("y1", intProp("Start Y."))
                        .put("x2", intProp("End X."))
                        .put("y2", intProp("End Y.")),
                ),
            )
            arr.put(
                fnDecl(
                    "nav",
                    "Perform global Android navigation: back, home, recents, notifications, quick_settings, or lock_screen.",
                    JSONObject().put("action", strProp("One of: back, home, recents, notifications, quick_settings, lock_screen.")),
                    listOf("action"),
                ),
            )
            arr.put(
                fnDecl(
                    "set_alarm",
                    "Set a phone alarm using 24-hour time.",
                    JSONObject()
                        .put("hour", intProp("Hour 0-23."))
                        .put("minute", intProp("Minute 0-59."))
                        .put("label", strProp("Optional alarm label.")),
                    listOf("hour", "minute"),
                ),
            )
            arr.put(
                fnDecl(
                    "set_timer",
                    "Start a countdown timer in seconds.",
                    JSONObject()
                        .put("seconds", intProp("Duration in seconds (> 0)."))
                        .put("label", strProp("Optional timer label.")),
                    listOf("seconds"),
                ),
            )
            arr.put(
                fnDecl(
                    "add_calendar_event",
                    "Open a pre-filled calendar event draft with title and optional times/description/location.",
                    JSONObject()
                        .put("title", strProp("Event title."))
                        .put("description", strProp("Optional event notes."))
                        .put("location", strProp("Optional event location."))
                        .put("begin_ms", intProp("Optional start timestamp in epoch milliseconds."))
                        .put("end_ms", intProp("Optional end timestamp in epoch milliseconds."))
                        .put("all_day", boolProp("True for all-day event.")),
                    listOf("title"),
                ),
            )
            arr.put(
                fnDecl(
                    "read_notifications",
                    "Pull down the Android notification shade and read visible notifications (requires Accessibility).",
                    JSONObject(),
                ),
            )
            arr.put(
                fnDecl(
                    "open_url",
                    "Open a URL in the Android browser or matching app.",
                    JSONObject().put("url", strProp("Full URL including https://")),
                    listOf("url"),
                ),
            )
            arr.put(
                fnDecl(
                    "media",
                    "Control phone media playback/volume: volume_up, volume_down, mute, play_pause, next, previous.",
                    JSONObject().put("command", strProp("One of: volume_up, volume_down, mute, play_pause, next, previous.")),
                    listOf("command"),
                ),
            )
        }
        if (enableRemoteBridge) {
            arr.put(
                fnDecl(
                    "run_remote_task",
                    "Delegate a task requiring laptop/desktop compute, email access, workspace tools, or browser automation (e.g. checking emails, applying for jobs) to the connected remote host.",
                    JSONObject().put("task", strProp("Clear task description for the connected laptop/desktop agent.")),
                    listOf("task"),
                ),
            )
        }
        arr.put(
            fnDecl(
                "finish_task",
                "Finish the current autonomous task and speak the final summary (or ask the user for required input/confirmation before an irreversible action).",
                JSONObject()
                    .put("summary", strProp("Concise spoken summary of the verified outcome."))
                    .put("needs_user_input", boolProp("True if blocked waiting for user input or explicit confirmation."))
                    .put("question", strProp("Concise spoken question to ask when needs_user_input is true."))
                    .put("end_conversation", boolProp("True ONLY if the user is dismissing you, saying goodbye, telling you to go away/stop/leave them alone, or closing the conversation (in any phrasing or language).")),
                listOf("summary"),
            ),
        )
        return arr
    }

    private const val MAX_TOOL_STEPS = 25
    private const val MAX_OUTPUT_TOKENS = 2048
    private const val MAX_CONTINUATION_NUDGES = 3
    private const val CONTINUATION_NUDGE =
        "Do not narrate or stop yet. Execute the next concrete tool call now, or call finish_task if the user's goal is truly complete or needs confirmation."
    private const val TAG = "KakiGemini"
    const val DEFAULT_MODEL = "gemini-3.5-flash-lite"
}
