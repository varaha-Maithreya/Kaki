package com.kaki.agent

import android.Manifest
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat

class WakeUpReceiver : BroadcastReceiver() {

    override fun onReceive(context: Context, intent: Intent) {
        val prefs = Prefs(context)
        when (intent.action) {
            Intent.ACTION_BOOT_COMPLETED,
            Intent.ACTION_MY_PACKAGE_REPLACED,
            -> {
                if (prefs.alarmEnabled) {
                    WakeUpAlarmManager.schedule(context, prefs.alarmHour, prefs.alarmMinute)
                }
                if (prefs.wakeWordEnabled &&
                    ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) ==
                    PackageManager.PERMISSION_GRANTED
                ) {
                    WakeWordService.start(context)
                }
            }
            WakeUpAlarmManager.ACTION_WAKE_UP_ALARM -> {
                if (prefs.alarmEnabled && prefs.alarmRepeatDaily) {
                    WakeUpAlarmManager.schedule(context, prefs.alarmHour, prefs.alarmMinute)
                } else {
                    prefs.alarmEnabled = false
                }
                showIncomingCall(context, prefs)
            }
        }
    }

    companion object {
        const val CHANNEL_ID = "kaki_wake_up_call"
        const val NOTIFICATION_ID = 2001

        fun showIncomingCall(context: Context, prefs: Prefs) {
            val nm = context.getSystemService(NotificationManager::class.java)
            if (nm != null) {
                val channel = NotificationChannel(
                    CHANNEL_ID,
                    "Wake-Up Calls",
                    NotificationManager.IMPORTANCE_HIGH,
                ).apply {
                    description = "Full-screen incoming wake-up calls from your AI agent."
                    lockscreenVisibility = NotificationCompat.VISIBILITY_PUBLIC
                    enableVibration(true)
                }
                nm.createNotificationChannel(channel)
            }

            val callIntent = Intent(context, WakeUpCallActivity::class.java).apply {
                addFlags(
                    Intent.FLAG_ACTIVITY_NEW_TASK or
                        Intent.FLAG_ACTIVITY_CLEAR_TOP or
                        Intent.FLAG_ACTIVITY_SINGLE_TOP,
                )
            }
            val fullScreenPending = PendingIntent.getActivity(
                context,
                NOTIFICATION_ID,
                callIntent,
                PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
            )

            val notification = NotificationCompat.Builder(context, CHANNEL_ID)
                .setSmallIcon(android.R.drawable.ic_lock_idle_alarm)
                .setContentTitle("${prefs.agentName} is calling")
                .setContentText("Tap to answer your wake-up call")
                .setCategory(NotificationCompat.CATEGORY_CALL)
                .setPriority(NotificationCompat.PRIORITY_MAX)
                .setVisibility(NotificationCompat.VISIBILITY_PUBLIC)
                .setAutoCancel(true)
                .setOngoing(true)
                .setFullScreenIntent(fullScreenPending, true)
                .setContentIntent(fullScreenPending)
                .build()

            nm?.notify(NOTIFICATION_ID, notification)
            try {
                context.startActivity(callIntent)
            } catch (_: Exception) {
            }
        }
    }
}
