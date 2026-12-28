package com.kaki.agent

import android.content.Context
import android.content.SharedPreferences

class Prefs(context: Context) {
    private val sp: SharedPreferences =
        context.applicationContext.getSharedPreferences("kaki_agent_prefs", Context.MODE_PRIVATE)

    var serverUrl: String
        get() = sp.getString(KEY_SERVER_URL, DEFAULT_SERVER_URL) ?: DEFAULT_SERVER_URL
        set(value) = sp.edit().putString(KEY_SERVER_URL, value.trim().trimEnd('/')).apply()

    var agentName: String
        get() = (sp.getString(KEY_AGENT_NAME, DEFAULT_AGENT_NAME) ?: DEFAULT_AGENT_NAME)
            .trim()
            .ifEmpty { DEFAULT_AGENT_NAME }
        set(value) = sp.edit()
            .putString(KEY_AGENT_NAME, value.trim().ifEmpty { DEFAULT_AGENT_NAME })
            .apply()

    var wakeAliases: String
        get() {
            val saved = sp.getString(KEY_WAKE_ALIASES, null)
            return if (saved != null) saved
            else if (agentName.equals("kaki", ignoreCase = true)) "khaki, cocky"
            else ""
        }
        set(value) = sp.edit().putString(KEY_WAKE_ALIASES, value.trim()).apply()

    var wakeWordEnabled: Boolean
        get() = sp.getBoolean(KEY_WAKE_WORD_ENABLED, false)
        set(value) = sp.edit().putBoolean(KEY_WAKE_WORD_ENABLED, value).apply()

    var phoneControlEnabled: Boolean
        get() = sp.getBoolean(KEY_PHONE_CONTROL_ENABLED, true)
        set(value) = sp.edit().putBoolean(KEY_PHONE_CONTROL_ENABLED, value).apply()

    var floatingBubbleEnabled: Boolean
        get() = sp.getBoolean(KEY_FLOATING_BUBBLE_ENABLED, true)
        set(value) = sp.edit().putBoolean(KEY_FLOATING_BUBBLE_ENABLED, value).apply()

    var speechLang: String
        get() = when (val v = sp.getString(KEY_SPEECH_LANG, "auto") ?: "auto") {
            "en-US", "te-IN" -> v
            else -> "auto"
        }
        set(value) {
            val clean = when (value) {
                "en-US", "te-IN" -> value
                else -> "auto"
            }
            sp.edit().putString(KEY_SPEECH_LANG, clean).apply()
        }

    var alarmEnabled: Boolean
        get() = sp.getBoolean(KEY_ALARM_ENABLED, false)
        set(value) = sp.edit().putBoolean(KEY_ALARM_ENABLED, value).apply()

    var alarmHour: Int
        get() = sp.getInt(KEY_ALARM_HOUR, 7)
        set(value) = sp.edit().putInt(KEY_ALARM_HOUR, value.coerceIn(0, 23)).apply()

    var alarmMinute: Int
        get() = sp.getInt(KEY_ALARM_MINUTE, 0)
        set(value) = sp.edit().putInt(KEY_ALARM_MINUTE, value.coerceIn(0, 59)).apply()

    var alarmRepeatDaily: Boolean
        get() = sp.getBoolean(KEY_ALARM_REPEAT, true)
        set(value) = sp.edit().putBoolean(KEY_ALARM_REPEAT, value).apply()

    var alarmPrompt: String
        get() = sp.getString(KEY_ALARM_PROMPT, DEFAULT_ALARM_PROMPT) ?: DEFAULT_ALARM_PROMPT
        set(value) = sp.edit()
            .putString(KEY_ALARM_PROMPT, value.trim().ifEmpty { DEFAULT_ALARM_PROMPT })
            .apply()

    fun wakeTriggers(): List<String> {
        val base = mutableListOf(agentName.lowercase())
        wakeAliases.split(",")
            .map { it.trim().lowercase() }
            .filter { it.isNotEmpty() }
            .forEach { base.add(it) }

        val phrases = linkedSetOf<String>()
        for (term in base.distinct()) {
            phrases.add("hey $term")
            phrases.add("hi $term")
            phrases.add("ok $term")
            phrases.add("okay $term")
            phrases.add(term)
        }
        return phrases.toList()
    }

    companion object {
        const val DEFAULT_SERVER_URL = "http://127.0.0.1:8000"
        const val DEFAULT_AGENT_NAME = "Kaki"
        const val DEFAULT_ALARM_PROMPT =
            "Good morning! Give me a warm, energetic wake-up call and ask how I slept."

        private const val KEY_SERVER_URL = "server_url"
        private const val KEY_AGENT_NAME = "agent_name"
        private const val KEY_WAKE_ALIASES = "wake_aliases"
        private const val KEY_WAKE_WORD_ENABLED = "wake_word_enabled"
        private const val KEY_PHONE_CONTROL_ENABLED = "phone_control_enabled"
        private const val KEY_FLOATING_BUBBLE_ENABLED = "floating_bubble_enabled"
        private const val KEY_SPEECH_LANG = "speech_lang"
        private const val KEY_ALARM_ENABLED = "alarm_enabled"
        private const val KEY_ALARM_HOUR = "alarm_hour"
        private const val KEY_ALARM_MINUTE = "alarm_minute"
        private const val KEY_ALARM_REPEAT = "alarm_repeat"
        private const val KEY_ALARM_PROMPT = "alarm_prompt"
    }
}
