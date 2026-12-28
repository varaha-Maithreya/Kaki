package com.kaki.agent

import android.os.Handler
import android.os.Looper
import java.util.concurrent.CopyOnWriteArrayList

enum class AgentVisualState {
    HIDDEN,
    STANDBY,
    LISTENING,
    THINKING,
    ACTING,
    SPEAKING,
}

object AgentUiBus {
    private val mainHandler = Handler(Looper.getMainLooper())
    private val listeners = CopyOnWriteArrayList<(AgentVisualState, String) -> Unit>()
    private val voiceLevelListeners = CopyOnWriteArrayList<(Float) -> Unit>()

    @Volatile
    var currentState: AgentVisualState = AgentVisualState.HIDDEN
        private set

    @Volatile
    var currentLabel: String = ""
        private set

    @Volatile
    var currentVoiceLevel: Float = 0f
        private set

    @Volatile
    var currentPartial: String = ""
        private set

    @Volatile
    var appInForeground: Boolean = false
        private set

    @Volatile
    var onBubbleTap: (() -> Unit)? = null

    @Volatile
    var onBubbleDismiss: (() -> Unit)? = null

    fun addListener(listener: (AgentVisualState, String) -> Unit) {
        listeners.add(listener)
        val st = currentState
        val lbl = currentLabel
        mainHandler.post { listener(st, lbl) }
    }

    fun removeListener(listener: (AgentVisualState, String) -> Unit) {
        listeners.remove(listener)
    }

    fun addVoiceLevelListener(listener: (Float) -> Unit) {
        voiceLevelListeners.add(listener)
        val lvl = currentVoiceLevel
        mainHandler.post { listener(lvl) }
    }

    fun removeVoiceLevelListener(listener: (Float) -> Unit) {
        voiceLevelListeners.remove(listener)
    }

    fun update(state: AgentVisualState, label: String = "") {
        currentState = state
        currentLabel = label
        if (state == AgentVisualState.HIDDEN || state == AgentVisualState.STANDBY) {
            currentVoiceLevel = 0f
            if (state == AgentVisualState.HIDDEN) {
                currentPartial = ""
            }
            mainHandler.post {
                for (listener in voiceLevelListeners) {
                    listener(0f)
                }
            }
        }
        mainHandler.post {
            for (listener in listeners) {
                listener(state, label)
            }
        }
    }

    fun updateVoiceLevel(level: Float) {
        val clamped = level.coerceIn(0f, 1f)
        currentVoiceLevel = clamped
        mainHandler.post {
            for (listener in voiceLevelListeners) {
                listener(clamped)
            }
        }
    }

    fun updatePartial(partial: String) {
        currentPartial = partial
        val st = currentState
        val lbl = currentLabel
        mainHandler.post {
            for (listener in listeners) {
                listener(st, lbl)
            }
        }
    }

    fun setAppForeground(inFg: Boolean) {
        appInForeground = inFg
        val st = currentState
        val lbl = currentLabel
        mainHandler.post {
            for (listener in listeners) {
                listener(st, lbl)
            }
        }
    }
}
