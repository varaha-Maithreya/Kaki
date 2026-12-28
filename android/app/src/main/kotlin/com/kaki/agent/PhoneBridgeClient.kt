package com.kaki.agent

import android.content.Context
import android.os.Build
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import org.json.JSONObject
import java.io.OutputStreamWriter
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder
import java.util.concurrent.atomic.AtomicBoolean

object PhoneBridgeClient {

    private val running = AtomicBoolean(false)
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

    fun ensureRunning(context: Context) {
        if (!running.compareAndSet(false, true)) return
        val appCtx = context.applicationContext
        val deviceName = "${Build.MANUFACTURER} ${Build.MODEL}".trim().ifEmpty { "android" }

        scope.launch {
            while (isActive) {
                try {
                    val prefs = Prefs(appCtx)
                    val base = prefs.serverUrl.trim().trimEnd('/')
                    if (base.isEmpty()) {
                        delay(2000L)
                        continue
                    }
                    val encDevice = URLEncoder.encode(deviceName, "UTF-8")
                    val acc = KakiAccessibilityService.isConnected
                    val ctrl = prefs.phoneControlEnabled
                    val overlay = URLEncoder.encode(FloatingBubbleController.lastAttachStatus, "UTF-8")
                    val url = "$base/api/phone/next?device=$encDevice&accessibility=$acc&control_enabled=$ctrl&overlay=$overlay"

                    val conn = (URL(url).openConnection() as HttpURLConnection).apply {
                        requestMethod = "GET"
                        connectTimeout = 8000
                        readTimeout = 32000
                    }
                    try {
                        val code = conn.responseCode
                        if (code == 200) {
                            val body = conn.inputStream.bufferedReader().use { it.readText() }
                            if (body.isNotBlank()) {
                                val cmd = JSONObject(body)
                                val id = cmd.optString("id", "")
                                val action = cmd.optString("action", "")
                                val args = cmd.optJSONObject("args") ?: JSONObject()
                                val (ok, result) = PhoneActions.execute(appCtx, action, args)
                                if (id.isNotEmpty()) {
                                    postResult(base, id, ok, result)
                                }
                            }
                        } else if (code != 204) {
                            delay(2000L)
                        }
                    } finally {
                        conn.disconnect()
                    }
                } catch (_: Exception) {
                    delay(2000L)
                }
            }
        }
    }

    private fun postResult(base: String, cmdId: String, ok: Boolean, result: String) {
        var conn: HttpURLConnection? = null
        try {
            val payload = JSONObject()
                .put("ok", ok)
                .put("result", result.take(18000))
                .toString()
            conn = (URL("$base/api/phone/result/$cmdId").openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                doOutput = true
                connectTimeout = 8000
                readTimeout = 10000
                setRequestProperty("Content-Type", "application/json")
            }
            OutputStreamWriter(conn.outputStream, Charsets.UTF_8).use { it.write(payload) }
            conn.responseCode // flush request
        } catch (_: Exception) {
        } finally {
            conn?.disconnect()
        }
    }
}
