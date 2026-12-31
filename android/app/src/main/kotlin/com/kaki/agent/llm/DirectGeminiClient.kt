package com.kaki.agent.llm

import android.util.Log
import com.kaki.agent.audio.ClauseChunker
import com.kaki.agent.cognition.AppraisalEngine
import com.kaki.agent.cognition.CognitiveEvaluation
import com.kaki.agent.cognition.EpisodicTurn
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
)

/**
 * Standalone Gemini SSE token streamer with full multi-step function calling.
 * Invokes on-device [com.kaki.agent.PhoneActions] directly from the phone and
 * delegates heavier workspace/browser/email/compute tasks to the optional remote
 * Tailscale backend via `run_remote_task` when enabled.
 */
object DirectGeminiClient {

    suspend fun streamReply(
        apiKey: String,
        model: String,
        agentName: String,
        userText: String,
        history: List<EpisodicTurn>,
        appraisalBlock: String,
        enablePhoneTools: Boolean = true,
        enableRemoteBridge: Boolean = false,
        onToolStatus: (String) -> Unit = {},
        onExecuteTool: suspend (name: String, args: JSONObject) -> Pair<Boolean, String> = { name, _ ->
            false to "Tool '$name' not wired"
        },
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
            val systemText = buildString {
                append("You are ").append(agentName).append(", a real-time spoken voice companion and device operator running natively on Android.\n")
                append("Respond naturally for spoken audio: concise, candid, warm, conversational contractions, zero markdown bullets or emojis.\n")
                append("Light natural fillers like 'hmm', 'oh right', or 'wait' are fine when they fit genuinely.\n")
                if (enablePhoneTools) {
                    append("You have live Android phone tools: open_app, list_apps, read_screen, tap, type, swipe, nav, set_alarm, set_timer, add_calendar_event, read_notifications, open_url, media.\n")
                    append("Use them immediately when asked to open apps (e.g. WhatsApp), read notifications/messages, read/interact with the screen, set alarms/timers, draft calendar events, or control media.\n")
                    append("For reading or replying to messages/WhatsApp, open the app or read_notifications, read_screen, tap the chat/field, type, and confirm before irreversible sends unless explicitly told to send.\n")
                }
                if (enableRemoteBridge) {
                    append("You also have run_remote_task to delegate higher-compute, laptop/desktop, email, workspace, or browser automation tasks (such as job applications) to the user's connected host.\n")
                } else {
                    append("The remote laptop/desktop bridge is currently disabled in Settings. If a task requires desktop compute or headless browser automation, say so plainly.\n")
                }
                append("Never invent actions you did not execute.\n\n")
                append(appraisalBlock)
            }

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
            val endpoint = "https://generativelanguage.googleapis.com/v1beta/models/$cleanModel:streamGenerateContent?alt=sse&key=$cleanKey"
            val fullRaw = StringBuilder()
            var firstClauseTime = 0L
            var totalClauses = 0

            for (step in 0 until MAX_TOOL_STEPS) {
                currentCoroutineContext().ensureActive()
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
                            .put("maxOutputTokens", 512),
                    )
                if (toolsArray.length() > 0) {
                    bodyObj.put("tools", JSONArray().put(JSONObject().put("functionDeclarations", toolsArray)))
                }

                val payloadBytes = bodyObj.toString().toByteArray(Charsets.UTF_8)
                var conn: HttpURLConnection? = null
                val stepRaw = StringBuilder()
                val modelParts = JSONArray()
                val pendingCalls = mutableListOf<JSONObject>()
                val chunker = ClauseChunker()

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
                    Log.i(TAG, "POST step=$step model=$cleanModel tools=${toolsArray.length()} -> HTTP $code")
                    if (code !in 200..299) {
                        val errBody = conn.errorStream?.bufferedReader()?.use { it.readText() } ?: ""
                        val msg = try {
                            JSONObject(errBody).optJSONObject("error")?.optString("message")
                                ?.take(120)?.ifEmpty { "HTTP $code" } ?: "HTTP $code"
                        } catch (_: Exception) {
                            "HTTP $code"
                        }
                        Log.w(TAG, "Gemini error HTTP $code: $msg")
                        onError(msg)
                        return@withContext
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
                                val combined = if (fullRaw.isEmpty()) stepRaw.toString() else "$fullRaw $stepRaw"
                                val visible = stripPartialTrailerForDisplay(combined)
                                onVisibleText(visible)

                                val clauses = chunker.push(parsed.textDelta)
                                for (clause in clauses) {
                                    totalClauses++
                                    if (firstClauseTime == 0L) firstClauseTime = System.currentTimeMillis()
                                    Log.i(TAG, "Emit clause #$totalClauses len=${clause.length}")
                                    onSpeakClause(clause)
                                }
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

                val tailClauses = chunker.finish()
                for (clause in tailClauses) {
                    totalClauses++
                    if (firstClauseTime == 0L) firstClauseTime = System.currentTimeMillis()
                    Log.i(TAG, "Emit tail clause #$totalClauses len=${clause.length}")
                    onSpeakClause(clause)
                }

                if (stepRaw.isNotEmpty()) {
                    if (fullRaw.isNotEmpty()) fullRaw.append(" ")
                    fullRaw.append(stepRaw)
                }

                if (pendingCalls.isEmpty()) {
                    break
                }

                // Echo exact model turn (preserving thoughtSignature on Gemini 3.x parts)
                val turnParts = JSONArray()
                if (stepRaw.isNotEmpty()) {
                    turnParts.put(JSONObject().put("text", stepRaw.toString()))
                }
                for (i in 0 until modelParts.length()) {
                    turnParts.put(modelParts.get(i))
                }
                contents.put(JSONObject().put("role", "model").put("parts", turnParts))

                val responseParts = JSONArray()
                for (part in pendingCalls) {
                    val fc = part.getJSONObject("functionCall")
                    val name = fc.optString("name", "")
                    val args = fc.optJSONObject("args") ?: JSONObject()
                    onToolStatus("Running $name...")
                    Log.i(TAG, "Tool call step=$step name=$name args=${args.toString().take(200)}")
                    val (ok, result) = try {
                        onExecuteTool(name, args)
                    } catch (e: kotlinx.coroutines.CancellationException) {
                        throw e
                    } catch (e: Exception) {
                        false to (e.message ?: "Tool '$name' failed")
                    }
                    Log.i(TAG, "Tool result name=$name ok=$ok len=${result.length}")
                    val respObj = JSONObject()
                        .put("ok", ok)
                        .put("result", result.take(12000))
                    responseParts.put(
                        JSONObject().put(
                            "functionResponse",
                            JSONObject()
                                .put("name", name)
                                .put("response", respObj),
                        ),
                    )
                }
                contents.put(JSONObject().put("role", "user").put("parts", responseParts))
            }

            val (spoken, eval) = AppraisalEngine.parseAndStripAppraisalTrailer(fullRaw.toString())
            if (spoken.isNotEmpty()) {
                onVisibleText(spoken)
            }
            val elapsed = if (firstClauseTime > 0L) firstClauseTime - startMs else System.currentTimeMillis() - startMs
            Log.i(TAG, "Complete rawLen=${fullRaw.length} spokenLen=${spoken.length} clauses=$totalClauses firstClauseMs=$elapsed")
            onComplete(
                DirectReplyResult(
                    spokenText = spoken,
                    evaluation = eval,
                    latencyMs = elapsed.coerceAtLeast(0L),
                ),
            )
        } catch (e: kotlinx.coroutines.CancellationException) {
            Log.i(TAG, "Gemini stream cancelled")
            throw e
        } catch (e: Exception) {
            Log.e(TAG, "Gemini stream exception: ${e.message}", e)
            onError(e.message ?: "Gemini stream failed")
        }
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
                    JSONObject(),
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
        return arr
    }

    private fun stripPartialTrailerForDisplay(raw: String): String {
        val openIdx = raw.indexOf(ClauseChunker.TRAILER_OPEN)
        if (openIdx >= 0) return raw.substring(0, openIdx).trimEnd()
        // Hide trailing partial `<APPRAISAL_JSON>` prefix while streaming.
        val lastLt = raw.lastIndexOf('<')
        if (lastLt >= 0) {
            val tail = raw.substring(lastLt)
            if (ClauseChunker.TRAILER_OPEN.startsWith(tail)) {
                return raw.substring(0, lastLt).trimEnd()
            }
        }
        return raw.trimEnd()
    }

    private const val MAX_TOOL_STEPS = 8
    private const val TAG = "KakiGemini"
    const val DEFAULT_MODEL = "gemini-3.5-flash-lite"
}
