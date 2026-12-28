package com.kaki.agent

import android.util.Base64
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.BufferedReader
import java.io.InputStreamReader
import java.io.OutputStreamWriter
import java.net.HttpURLConnection
import java.net.URL

data class ServerStatus(
    val ok: Boolean,
    val brainState: String,
    val brainModel: String,
    val voiceState: String,
    val voiceEngine: String,
    val detail: String = "",
)

data class PendingToolAction(
    val id: String,
    val tool: String,
    val summary: String,
)

data class WakeCheckResult(
    val matched: Boolean,
    val transcript: String,
    val prompt: String,
)

object KakiClient {

    suspend fun fetchStatus(serverUrl: String): ServerStatus = withContext(Dispatchers.IO) {
        val base = serverUrl.trim().trimEnd('/')
        var conn: HttpURLConnection? = null
        try {
            conn = (URL("$base/api/status").openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = 8000
                readTimeout = 8000
            }
            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val body = stream?.bufferedReader()?.use { it.readText() } ?: ""
            if (code !in 200..299) {
                return@withContext ServerStatus(
                    ok = false,
                    brainState = "error",
                    brainModel = "",
                    voiceState = "error",
                    voiceEngine = "",
                    detail = "HTTP $code: ${body.take(120)}",
                )
            }
            val json = JSONObject(body)
            val brain = json.optJSONObject("brain") ?: JSONObject()
            val voice = json.optJSONObject("voice") ?: JSONObject()
            val brainState = brain.optString("state", "unknown")
            val voiceState = voice.optString("state", "unknown")
            ServerStatus(
                ok = brainState == "ready" && voiceState == "ready",
                brainState = brainState,
                brainModel = brain.optString("model", ""),
                voiceState = voiceState,
                voiceEngine = voice.optString("engine", voice.optString("mode", "")),
                detail = brain.optString("detail", voice.optString("detail", "")),
            )
        } catch (e: Exception) {
            ServerStatus(
                ok = false,
                brainState = "offline",
                brainModel = "",
                voiceState = "offline",
                voiceEngine = "",
                detail = e.message ?: "Connection failed",
            )
        } finally {
            conn?.disconnect()
        }
    }

    suspend fun syncAgentName(serverUrl: String, name: String): Result<String> =
        withContext(Dispatchers.IO) {
            val base = serverUrl.trim().trimEnd('/')
            var conn: HttpURLConnection? = null
            try {
                val payload = JSONObject().put("name", name.trim()).toString()
                conn = (URL("$base/api/agent_name").openConnection() as HttpURLConnection).apply {
                    requestMethod = "POST"
                    doOutput = true
                    connectTimeout = 8000
                    readTimeout = 8000
                    setRequestProperty("Content-Type", "application/json")
                }
                OutputStreamWriter(conn.outputStream, Charsets.UTF_8).use { it.write(payload) }
                val code = conn.responseCode
                val body = (if (code in 200..299) conn.inputStream else conn.errorStream)
                    ?.bufferedReader()?.use { it.readText() } ?: ""
                if (code !in 200..299) {
                    Result.failure(RuntimeException("HTTP $code: ${body.take(120)}"))
                } else {
                    val saved = JSONObject(body).optString("name", name.trim().ifEmpty { "Kaki" })
                    Result.success(saved)
                }
            } catch (e: Exception) {
                Result.failure(e)
            } finally {
                conn?.disconnect()
            }
        }

    suspend fun streamChat(
        serverUrl: String,
        text: String,
        sessionId: String,
        onText: (String) -> Unit,
        onAudio: (ByteArray, Int) -> Unit,
        onError: (String) -> Unit,
        onDone: () -> Unit,
        onStatus: (String) -> Unit = {},
    ) = withContext(Dispatchers.IO) {
        val base = serverUrl.trim().trimEnd('/')
        var conn: HttpURLConnection? = null
        try {
            val payload = JSONObject()
                .put("text", text)
                .put("session_id", sessionId)
                .toString()

            val payloadBytes = payload.toByteArray(Charsets.UTF_8)
            conn = (URL("$base/api/stream_chat").openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                doOutput = true
                connectTimeout = 10000
                readTimeout = 90000
                setRequestProperty("Content-Type", "application/json")
                setRequestProperty("Accept", "text/event-stream")
                setFixedLengthStreamingMode(payloadBytes.size)
            }
            conn.outputStream.use { it.write(payloadBytes) }

            val code = conn.responseCode
            if (code !in 200..299) {
                val errBody = conn.errorStream?.bufferedReader()?.use { it.readText() } ?: ""
                val msg = try {
                    JSONObject(errBody).optString("detail").ifEmpty { "HTTP $code" }
                } catch (_: Exception) {
                    "HTTP $code"
                }
                onError(msg)
                return@withContext
            }

            BufferedReader(InputStreamReader(conn.inputStream, Charsets.UTF_8)).use { reader ->
                val dataBuffer = StringBuilder()
                while (true) {
                    currentCoroutineContext().ensureActive()
                    val line = reader.readLine() ?: break
                    if (line.startsWith("data: ")) {
                        dataBuffer.append(line.substring(6))
                    } else if (line.isEmpty() && dataBuffer.isNotEmpty()) {
                        val raw = dataBuffer.toString()
                        dataBuffer.clear()
                        try {
                            val ev = JSONObject(raw)
                            when (ev.optString("type")) {
                                "status" -> {
                                    val msg = ev.optString("text", "")
                                    if (msg.isNotEmpty()) onStatus(msg)
                                }
                                "text" -> {
                                    val chunk = ev.optString("text", "")
                                    if (chunk.isNotEmpty()) onText(chunk)
                                }
                                "audio" -> {
                                    val b64 = ev.optString("pcm", "")
                                    val sr = ev.optInt("sample_rate", 24000)
                                    if (b64.isNotEmpty()) {
                                        val pcm = Base64.decode(b64, Base64.DEFAULT)
                                        onAudio(pcm, sr)
                                    }
                                }
                                "error" -> {
                                    onError(ev.optString("message", "Generation failed"))
                                    return@withContext
                                }
                                "done" -> {
                                    onDone()
                                    return@withContext
                                }
                            }
                        } catch (_: Exception) {
                            // ignore malformed chunk
                        }
                    }
                }
            }
            onDone()
        } catch (e: kotlinx.coroutines.CancellationException) {
            throw e
        } catch (e: Exception) {
            onError(e.message ?: "Request failed")
        } finally {
            conn?.disconnect()
        }
    }

    suspend fun fetchPendingApprovals(serverUrl: String): List<PendingToolAction> =
        withContext(Dispatchers.IO) {
            val base = serverUrl.trim().trimEnd('/')
            var conn: HttpURLConnection? = null
            try {
                conn = (URL("$base/api/tools/pending").openConnection() as HttpURLConnection).apply {
                    requestMethod = "GET"
                    connectTimeout = 6000
                    readTimeout = 6000
                }
                if (conn.responseCode !in 200..299) return@withContext emptyList()
                val body = conn.inputStream.bufferedReader().use { it.readText() }
                val arr = JSONObject(body).optJSONArray("pending") ?: return@withContext emptyList()
                val out = ArrayList<PendingToolAction>(arr.length())
                for (i in 0 until arr.length()) {
                    val obj = arr.optJSONObject(i) ?: continue
                    val id = obj.optString("id", "")
                    if (id.isNotEmpty()) {
                        out.add(
                            PendingToolAction(
                                id = id,
                                tool = obj.optString("tool", "tool"),
                                summary = obj.optString("summary", ""),
                            ),
                        )
                    }
                }
                out
            } catch (_: Exception) {
                emptyList()
            } finally {
                conn?.disconnect()
            }
        }

    suspend fun approvePending(serverUrl: String, id: String): Result<Pair<String, String>> =
        withContext(Dispatchers.IO) {
            val base = serverUrl.trim().trimEnd('/')
            var conn: HttpURLConnection? = null
            try {
                conn = (URL("$base/api/tools/pending/$id/approve").openConnection() as HttpURLConnection).apply {
                    requestMethod = "POST"
                    doOutput = true
                    connectTimeout = 8000
                    readTimeout = 35000
                    setFixedLengthStreamingMode(0)
                }
                val code = conn.responseCode
                val body = (if (code in 200..299) conn.inputStream else conn.errorStream)
                    ?.bufferedReader()?.use { it.readText() } ?: ""
                if (code !in 200..299) {
                    val detail = try {
                        JSONObject(body).optString("detail").ifEmpty { "HTTP $code" }
                    } catch (_: Exception) {
                        "HTTP $code"
                    }
                    Result.failure(RuntimeException(detail))
                } else {
                    val json = JSONObject(body)
                    Result.success(
                        json.optString("tool", "tool") to json.optString("result", ""),
                    )
                }
            } catch (e: Exception) {
                Result.failure(e)
            } finally {
                conn?.disconnect()
            }
        }

    suspend fun denyPending(serverUrl: String, id: String): Boolean =
        withContext(Dispatchers.IO) {
            val base = serverUrl.trim().trimEnd('/')
            var conn: HttpURLConnection? = null
            try {
                conn = (URL("$base/api/tools/pending/$id/deny").openConnection() as HttpURLConnection).apply {
                    requestMethod = "POST"
                    doOutput = true
                    connectTimeout = 6000
                    readTimeout = 6000
                    setFixedLengthStreamingMode(0)
                }
                conn.responseCode in 200..299
            } catch (_: Exception) {
                false
            } finally {
                conn?.disconnect()
            }
        }

    fun checkWakeWordSync(
        serverUrl: String,
        wavBytes: ByteArray,
        agentName: String,
        aliases: String,
    ): WakeCheckResult {
        val base = serverUrl.trim().trimEnd('/')
        var conn: HttpURLConnection? = null
        return try {
            val payload = JSONObject()
                .put("audio_b64", Base64.encodeToString(wavBytes, Base64.NO_WRAP))
                .put("agent_name", agentName)
                .put("aliases", aliases)
                .toString()
                .toByteArray(Charsets.UTF_8)
            conn = (URL("$base/api/wake_check").openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                doOutput = true
                connectTimeout = 5000
                readTimeout = 8000
                setRequestProperty("Content-Type", "application/json")
                setFixedLengthStreamingMode(payload.size)
            }
            conn.outputStream.use { it.write(payload) }
            if (conn.responseCode !in 200..299) {
                WakeCheckResult(false, "", "")
            } else {
                val body = conn.inputStream.bufferedReader().use { it.readText() }
                val json = JSONObject(body)
                WakeCheckResult(
                    matched = json.optBoolean("matched", false),
                    transcript = json.optString("transcript", ""),
                    prompt = json.optString("prompt", ""),
                )
            }
        } catch (_: Exception) {
            WakeCheckResult(false, "", "")
        } finally {
            conn?.disconnect()
        }
    }

    suspend fun transcribeAudio(serverUrl: String, wavBytes: ByteArray): Result<String> =
        withContext(Dispatchers.IO) {
            val base = serverUrl.trim().trimEnd('/')
            var conn: HttpURLConnection? = null
            try {
                val payload = JSONObject()
                    .put("audio_b64", Base64.encodeToString(wavBytes, Base64.NO_WRAP))
                    .put("mime_type", "audio/wav")
                    .toString()
                    .toByteArray(Charsets.UTF_8)
                conn = (URL("$base/api/transcribe").openConnection() as HttpURLConnection).apply {
                    requestMethod = "POST"
                    doOutput = true
                    connectTimeout = 8000
                    readTimeout = 20000
                    setRequestProperty("Content-Type", "application/json")
                    setFixedLengthStreamingMode(payload.size)
                }
                conn.outputStream.use { it.write(payload) }
                val code = conn.responseCode
                val body = (if (code in 200..299) conn.inputStream else conn.errorStream)
                    ?.bufferedReader()?.use { it.readText() } ?: ""
                if (code !in 200..299) {
                    Result.failure(RuntimeException("HTTP $code"))
                } else {
                    Result.success(JSONObject(body).optString("text", "").trim())
                }
            } catch (e: Exception) {
                Result.failure(e)
            } finally {
                conn?.disconnect()
            }
        }
}
