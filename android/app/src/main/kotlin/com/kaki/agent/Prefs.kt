package com.kaki.agent

import android.content.Context
import android.content.SharedPreferences

class Prefs(context: Context) {
    private val sp: SharedPreferences =
        context.applicationContext.getSharedPreferences("kaki_agent_prefs", Context.MODE_PRIVATE)

    var standaloneMode: Boolean
        get() = sp.getBoolean(KEY_STANDALONE_MODE, true)
        set(value) = sp.edit().putBoolean(KEY_STANDALONE_MODE, value).apply()

    var laptopBridgeEnabled: Boolean
        get() = sp.getBoolean(KEY_LAPTOP_BRIDGE_ENABLED, false)
        set(value) = sp.edit().putBoolean(KEY_LAPTOP_BRIDGE_ENABLED, value).apply()

    var geminiApiKey: String
        get() = sp.getString(KEY_GEMINI_API_KEY, "") ?: ""
        set(value) = sp.edit().putString(KEY_GEMINI_API_KEY, value.trim()).apply()

    var geminiModel: String
        get() = (sp.getString(KEY_GEMINI_MODEL, DEFAULT_GEMINI_MODEL) ?: DEFAULT_GEMINI_MODEL)
            .trim()
            .ifEmpty { DEFAULT_GEMINI_MODEL }
        set(value) = sp.edit()
            .putString(KEY_GEMINI_MODEL, value.trim().ifEmpty { DEFAULT_GEMINI_MODEL })
            .apply()

    var plannerModel: String
        get() = (sp.getString(KEY_PLANNER_MODEL, DEFAULT_PLANNER_MODEL) ?: DEFAULT_PLANNER_MODEL)
            .trim()
            .ifEmpty { DEFAULT_PLANNER_MODEL }
        set(value) = sp.edit()
            .putString(KEY_PLANNER_MODEL, value.trim().ifEmpty { DEFAULT_PLANNER_MODEL })
            .apply()

    var kokoroSpeakerId: Int
        get() = sp.getInt(KEY_KOKORO_SPEAKER_ID, 3).coerceIn(0, 53)
        set(value) = sp.edit().putInt(KEY_KOKORO_SPEAKER_ID, value.coerceIn(0, 53)).apply()

    var kokoroBaseSpeed: Float
        get() = sp.getFloat(KEY_KOKORO_BASE_SPEED, 1.0f).coerceIn(0.8f, 1.25f)
        set(value) = sp.edit().putFloat(KEY_KOKORO_BASE_SPEED, value.coerceIn(0.8f, 1.25f)).apply()

    var bargeInEnabled: Boolean
        get() = sp.getBoolean(KEY_BARGE_IN_ENABLED, false)
        set(value) = sp.edit().putBoolean(KEY_BARGE_IN_ENABLED, value).apply()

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
        const val DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
        const val DEFAULT_PLANNER_MODEL = "gemini-3.5-flash-lite"
        const val DEFAULT_ALARM_PROMPT =
            "Good morning! Give me a warm, energetic wake-up call and ask how I slept."

        private const val KEY_STANDALONE_MODE = "standalone_mode"
        private const val KEY_LAPTOP_BRIDGE_ENABLED = "laptop_bridge_enabled"
        private const val KEY_GEMINI_API_KEY = "gemini_api_key"
        private const val KEY_GEMINI_MODEL = "gemini_model"
        private const val KEY_PLANNER_MODEL = "gemini_planner_model"
        private const val KEY_KOKORO_SPEAKER_ID = "kokoro_speaker_id"
        private const val KEY_KOKORO_BASE_SPEED = "kokoro_base_speed"
        private const val KEY_BARGE_IN_ENABLED = "barge_in_enabled"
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
