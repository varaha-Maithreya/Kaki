package com.kaki.agent.llm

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
 * Standalone Gemini SSE token streamer that runs directly from the Android APK
 * with zero laptop dependency. Streams clauses into on-device Kokoro-82M immediately
 * as sentences arrive while extracting the same-turn `<APPRAISAL_JSON>` update.
 */
object DirectGeminiClient {

    suspend fun streamReply(
        apiKey: String,
        model: String,
        agentName: String,
        userText: String,
        history: List<EpisodicTurn>,
        appraisalBlock: String,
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
        var conn: HttpURLConnection? = null
        try {
            val systemText = buildString {
                append("You are ").append(agentName).append(", a real-time spoken voice companion running natively on Android.\n")
                append("Respond naturally for spoken audio: concise, candid, warm, conversational contractions, zero markdown bullets or emojis.\n")
                append("Light natural fillers like 'hmm', 'oh right', or 'wait' are fine when they fit genuinely.\n")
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

            val bodyJson = JSONObject()
                .put(
                    "systemInstruction",
                    JSONObject().put("parts", JSONArray().put(JSONObject().put("text", systemText))),
                )
                .put("contents", contents)
                .put(
                    "generationConfig",
                    JSONObject()
                        .put("temperature", 0.75)
                        .put("maxOutputTokens", 384),
                )
                .toString()

            val endpoint = "https://generativelanguage.googleapis.com/v1beta/models/$cleanModel:streamGenerateContent?alt=sse&key=$cleanKey"
            val payloadBytes = bodyJson.toByteArray(Charsets.UTF_8)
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
            if (code !in 200..299) {
                val errBody = conn.errorStream?.bufferedReader()?.use { it.readText() } ?: ""
                val msg = try {
                    JSONObject(errBody).optJSONObject("error")?.optString("message")
                        ?.take(120)?.ifEmpty { "HTTP $code" } ?: "HTTP $code"
                } catch (_: Exception) {
                    "HTTP $code"
                }
                onError(msg)
                return@withContext
            }

            val fullRaw = StringBuilder()
            val chunker = ClauseChunker()
            var firstClauseTime = 0L

            BufferedReader(InputStreamReader(conn.inputStream, Charsets.UTF_8)).use { reader ->
                while (true) {
                    currentCoroutineContext().ensureActive()
                    val line = reader.readLine() ?: break
                    if (!line.startsWith("data:")) continue
                    val data = line.removePrefix("data:").trim()
                    if (data.isEmpty() || data == "[DONE]") continue
                    val delta = extractTextDelta(data)
                    if (delta.isEmpty()) continue

                    fullRaw.append(delta)
                    val visible = stripPartialTrailerForDisplay(fullRaw.toString())
                    onVisibleText(visible)

                    val clauses = chunker.push(delta)
                    for (clause in clauses) {
                        if (firstClauseTime == 0L) firstClauseTime = System.currentTimeMillis()
                        onSpeakClause(clause)
                    }
                }
            }

            val tailClauses = chunker.finish()
            for (clause in tailClauses) {
                if (firstClauseTime == 0L) firstClauseTime = System.currentTimeMillis()
                onSpeakClause(clause)
            }

            val (spoken, eval) = AppraisalEngine.parseAndStripAppraisalTrailer(fullRaw.toString())
            if (spoken.isNotEmpty()) {
                onVisibleText(spoken)
            }
            val elapsed = if (firstClauseTime > 0L) firstClauseTime - startMs else System.currentTimeMillis() - startMs
            onComplete(
                DirectReplyResult(
                    spokenText = spoken,
                    evaluation = eval,
                    latencyMs = elapsed.coerceAtLeast(0L),
                ),
            )
        } catch (e: kotlinx.coroutines.CancellationException) {
            throw e
        } catch (e: Exception) {
            onError(e.message ?: "Gemini stream failed")
        } finally {
            conn?.disconnect()
        }
    }

    private fun extractTextDelta(jsonLine: String): String {
        return try {
            val obj = JSONObject(jsonLine)
            val cands = obj.optJSONArray("candidates") ?: return ""
            if (cands.length() == 0) return ""
            val parts = cands.getJSONObject(0)
                .optJSONObject("content")
                ?.optJSONArray("parts") ?: return ""
            val sb = StringBuilder()
            for (i in 0 until parts.length()) {
                val p = parts.optJSONObject(i) ?: continue
                sb.append(p.optString("text", ""))
            }
            sb.toString()
        } catch (_: Exception) {
            ""
        }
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

    const val DEFAULT_MODEL = "gemini-3.5-flash-lite"
}
