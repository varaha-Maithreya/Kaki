package com.kaki.agent

import android.content.Context
import android.content.Intent
import android.media.AudioManager
import android.net.Uri
import android.provider.AlarmClock
import android.provider.CalendarContract
import android.view.KeyEvent
import org.json.JSONObject

object PhoneActions {

    fun execute(context: Context, action: String, args: JSONObject): Pair<Boolean, String> {
        val prefs = Prefs(context)
        if (!prefs.phoneControlEnabled) {
            return false to "Phone control is turned off in Settings."
        }

        val actionLabel = when (action) {
            "set_alarm" -> "Setting alarm"
            "set_timer" -> "Setting timer"
            "open_app" -> "Opening app"
            "list_apps" -> "Checking apps"
            "open_url" -> "Opening link"
            "media" -> "Media control"
            "add_calendar_event" -> "Adding calendar event"
            "read_notifications" -> "Reading notifications"
            "read_screen" -> "Reading screen"
            "tap" -> "Tapping"
            "type" -> "Typing"
            "swipe" -> "Swiping"
            "nav" -> "Navigating"
            else -> "Acting"
        }
        AgentUiBus.update(AgentVisualState.ACTING, actionLabel)

        return try {
            when (action) {
                "set_alarm" -> setAlarm(context, args)
                "set_timer" -> setTimer(context, args)
                "open_app" -> openApp(context, args)
                "list_apps" -> listApps(context, args)
                "open_url" -> openUrl(context, args)
                "media" -> mediaControl(context, args)
                "add_calendar_event" -> addCalendarEvent(context, args)
                "read_notifications" -> readNotifications()
                "read_screen" -> readScreen()
                "tap" -> tap(args)
                "type" -> typeText(args)
                "swipe" -> swipe(args)
                "nav" -> nav(args)
                else -> false to "Unknown phone action: $action"
            }
        } catch (e: Exception) {
            false to (e.message ?: "Phone action '$action' failed")
        } finally {
            AgentUiBus.update(AgentVisualState.THINKING, "Thinking")
        }
    }

    private fun setAlarm(context: Context, args: JSONObject): Pair<Boolean, String> {
        val hour = args.optInt("hour", -1)
        val minute = args.optInt("minute", -1)
        val label = args.optString("label", "")
        if (hour !in 0..23 || minute !in 0..59) {
            return false to "Invalid alarm time: $hour:$minute"
        }
        val intent = Intent(AlarmClock.ACTION_SET_ALARM).apply {
            putExtra(AlarmClock.EXTRA_HOUR, hour)
            putExtra(AlarmClock.EXTRA_MINUTES, minute)
            if (label.isNotBlank()) putExtra(AlarmClock.EXTRA_MESSAGE, label)
            putExtra(AlarmClock.EXTRA_SKIP_UI, true)
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        context.startActivity(intent)
        val time = String.format("%02d:%02d", hour, minute)
        val suffix = if (label.isNotBlank()) " ($label)" else ""
        return true to "Alarm set for $time$suffix"
    }

    private fun setTimer(context: Context, args: JSONObject): Pair<Boolean, String> {
        val seconds = args.optInt("seconds", 0)
        val label = args.optString("label", "")
        if (seconds <= 0) return false to "Timer length must be positive seconds."
        val intent = Intent(AlarmClock.ACTION_SET_TIMER).apply {
            putExtra(AlarmClock.EXTRA_LENGTH, seconds)
            if (label.isNotBlank()) putExtra(AlarmClock.EXTRA_MESSAGE, label)
            putExtra(AlarmClock.EXTRA_SKIP_UI, true)
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        context.startActivity(intent)
        val suffix = if (label.isNotBlank()) " ($label)" else ""
        return true to "Timer started for ${seconds}s$suffix"
    }

    private fun launchableApps(context: Context): List<Pair<String, String>> {
        val pm = context.packageManager
        val mainIntent = Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER)
        val infos = pm.queryIntentActivities(mainIntent, 0)
        return infos.mapNotNull { ri ->
            val pkg = ri.activityInfo?.packageName ?: return@mapNotNull null
            val label = ri.loadLabel(pm)?.toString()?.trim().orEmpty().ifEmpty { pkg }
            label to pkg
        }.distinctBy { it.second }.sortedBy { it.first.lowercase() }
    }

    private fun openApp(context: Context, args: JSONObject): Pair<Boolean, String> {
        val query = args.optString("app_name", "").trim()
        if (query.isEmpty()) return false to "Provide an app name."
        val pm = context.packageManager

        // Direct package match first
        val direct = pm.getLaunchIntentForPackage(query)
        val chosenPkg: String
        val chosenLabel: String
        if (direct != null) {
            chosenPkg = query
            chosenLabel = query
            direct.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            context.startActivity(direct)
        } else {
            val apps = launchableApps(context)
            val lower = query.lowercase()
            val hit = apps.firstOrNull { it.first.lowercase() == lower }
                ?: apps.firstOrNull { it.first.lowercase().startsWith(lower) }
                ?: apps.firstOrNull { it.first.lowercase().contains(lower) || it.second.lowercase().contains(lower) }
                ?: return false to "App \"$query\" not found. Try phone_list_apps to check installed apps."
            chosenLabel = hit.first
            chosenPkg = hit.second
            val launch = pm.getLaunchIntentForPackage(chosenPkg)
                ?: return false to "Couldn't launch $chosenLabel ($chosenPkg)."
            launch.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            context.startActivity(launch)
        }

        val svc = KakiAccessibilityService.instance
        return if (svc != null) {
            Thread.sleep(600L)
            true to "Opened $chosenLabel ($chosenPkg)\n\n${svc.readScreen()}"
        } else {
            true to "Opened $chosenLabel ($chosenPkg)"
        }
    }

    private fun listApps(context: Context, args: JSONObject): Pair<Boolean, String> {
        val query = args.optString("query", "").trim().lowercase()
        val apps = launchableApps(context).filter {
            query.isEmpty() || it.first.lowercase().contains(query) || it.second.lowercase().contains(query)
        }
        if (apps.isEmpty()) return true to "No matching apps found."
        val shown = apps.take(80).joinToString("\n") { "${it.first} (${it.second})" }
        return true to "Installed apps (${apps.size}):\n$shown"
    }

    private fun openUrl(context: Context, args: JSONObject): Pair<Boolean, String> {
        val url = args.optString("url", "").trim()
        if (url.isEmpty()) return false to "Provide a URL."
        val intent = Intent(Intent.ACTION_VIEW, Uri.parse(url)).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        context.startActivity(intent)
        return true to "Opened $url"
    }

    private fun mediaControl(context: Context, args: JSONObject): Pair<Boolean, String> {
        val cmd = args.optString("command", "").trim().lowercase()
        val am = context.getSystemService(Context.AUDIO_SERVICE) as AudioManager
        return when (cmd) {
            "volume_up" -> {
                am.adjustStreamVolume(AudioManager.STREAM_MUSIC, AudioManager.ADJUST_RAISE, AudioManager.FLAG_SHOW_UI)
                true to "Raised media volume"
            }
            "volume_down" -> {
                am.adjustStreamVolume(AudioManager.STREAM_MUSIC, AudioManager.ADJUST_LOWER, AudioManager.FLAG_SHOW_UI)
                true to "Lowered media volume"
            }
            "mute" -> {
                am.adjustStreamVolume(AudioManager.STREAM_MUSIC, AudioManager.ADJUST_TOGGLE_MUTE, AudioManager.FLAG_SHOW_UI)
                true to "Toggled media mute"
            }
            "play_pause" -> dispatchMediaKey(am, KeyEvent.KEYCODE_MEDIA_PLAY_PAUSE, "Toggled play/pause")
            "next" -> dispatchMediaKey(am, KeyEvent.KEYCODE_MEDIA_NEXT, "Skipped to next track")
            "previous" -> dispatchMediaKey(am, KeyEvent.KEYCODE_MEDIA_PREVIOUS, "Went to previous track")
            else -> false to "Unknown media command: $cmd"
        }
    }

    private fun dispatchMediaKey(am: AudioManager, keyCode: Int, msg: String): Pair<Boolean, String> {
        am.dispatchMediaKeyEvent(KeyEvent(KeyEvent.ACTION_DOWN, keyCode))
        am.dispatchMediaKeyEvent(KeyEvent(KeyEvent.ACTION_UP, keyCode))
        return true to msg
    }

    private fun requireAccessibility(): KakiAccessibilityService {
        return KakiAccessibilityService.instance
            ?: throw IllegalStateException(
                "Screen control needs Accessibility enabled. Open Settings > Enable Screen Control (Accessibility) on your phone.",
            )
    }

    private fun addCalendarEvent(context: Context, args: JSONObject): Pair<Boolean, String> {
        val title = args.optString("title", "").trim().ifEmpty { return false to "Provide an event title." }
        val intent = Intent(Intent.ACTION_INSERT).apply {
            data = CalendarContract.Events.CONTENT_URI
            putExtra(CalendarContract.Events.TITLE, title)
            val desc = args.optString("description", "").trim()
            if (desc.isNotEmpty()) putExtra(CalendarContract.Events.DESCRIPTION, desc)
            val loc = args.optString("location", "").trim()
            if (loc.isNotEmpty()) putExtra(CalendarContract.Events.EVENT_LOCATION, loc)
            val beginMs = args.optLong("begin_ms", 0L)
            if (beginMs > 0L) putExtra(CalendarContract.EXTRA_EVENT_BEGIN_TIME, beginMs)
            val endMs = args.optLong("end_ms", 0L)
            if (endMs > 0L) putExtra(CalendarContract.EXTRA_EVENT_END_TIME, endMs)
            if (args.has("all_day")) {
                putExtra(CalendarContract.EXTRA_EVENT_ALL_DAY, args.optBoolean("all_day", false))
            }
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        context.startActivity(intent)
        return true to "Opened calendar event draft: $title"
    }

    private fun readNotifications(): Pair<Boolean, String> {
        val svc = requireAccessibility()
        val (ok, msg) = svc.nav("notifications")
        if (!ok) return false to msg
        Thread.sleep(500L)
        return true to svc.readScreen()
    }

    private fun readScreen(): Pair<Boolean, String> {
        val svc = requireAccessibility()
        return true to svc.readScreen()
    }

    private fun tap(args: JSONObject): Pair<Boolean, String> {
        val svc = requireAccessibility()
        val (ok, msg) = svc.tap(
            elementId = args.optInt("element_id", 0),
            text = args.optString("text", ""),
            x = args.optInt("x", 0),
            y = args.optInt("y", 0),
            longPress = args.optBoolean("long_press", false),
        )
        if (!ok) return false to msg
        Thread.sleep(480L)
        return true to "$msg\n\n${svc.readScreen()}"
    }

    private fun typeText(args: JSONObject): Pair<Boolean, String> {
        val svc = requireAccessibility()
        val (ok, msg) = svc.typeText(
            text = args.optString("text", ""),
            elementId = args.optInt("element_id", 0),
            clear = args.optBoolean("clear", false),
            submit = args.optBoolean("submit", false),
        )
        if (!ok) return false to msg
        Thread.sleep(500L)
        return true to "$msg\n\n${svc.readScreen()}"
    }

    private fun swipe(args: JSONObject): Pair<Boolean, String> {
        val svc = requireAccessibility()
        val (ok, msg) = svc.swipe(
            direction = args.optString("direction", "up"),
            distance = args.optString("distance", "medium"),
            x1 = args.optInt("x1", 0),
            y1 = args.optInt("y1", 0),
            x2 = args.optInt("x2", 0),
            y2 = args.optInt("y2", 0),
        )
        if (!ok) return false to msg
        Thread.sleep(480L)
        return true to "$msg\n\n${svc.readScreen()}"
    }

    private fun nav(args: JSONObject): Pair<Boolean, String> {
        val svc = requireAccessibility()
        val (ok, msg) = svc.nav(args.optString("action", ""))
        if (!ok) return false to msg
        Thread.sleep(450L)
        return true to "$msg\n\n${svc.readScreen()}"
    }
}
