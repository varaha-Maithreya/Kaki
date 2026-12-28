package com.kaki.agent

import android.app.AlarmManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import java.util.Calendar

object WakeUpAlarmManager {

    const val ACTION_WAKE_UP_ALARM = "com.kaki.agent.ACTION_WAKE_UP_ALARM"
    private const val REQUEST_CODE = 4201

    private fun alarmPendingIntent(context: Context): PendingIntent {
        val intent = Intent(context, WakeUpReceiver::class.java).setAction(ACTION_WAKE_UP_ALARM)
        return PendingIntent.getBroadcast(
            context,
            REQUEST_CODE,
            intent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
    }

    private fun showIntent(context: Context): PendingIntent {
        val intent = Intent(context, MainActivity::class.java)
        return PendingIntent.getActivity(
            context,
            REQUEST_CODE + 1,
            intent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
    }

    fun nextTriggerMillis(hour: Int, minute: Int): Long {
        val cal = Calendar.getInstance().apply {
            set(Calendar.HOUR_OF_DAY, hour)
            set(Calendar.MINUTE, minute)
            set(Calendar.SECOND, 0)
            set(Calendar.MILLISECOND, 0)
            if (timeInMillis <= System.currentTimeMillis() + 1000L) {
                add(Calendar.DAY_OF_YEAR, 1)
            }
        }
        return cal.timeInMillis
    }

    fun schedule(context: Context, hour: Int, minute: Int): Long {
        val triggerAt = nextTriggerMillis(hour, minute)
        scheduleAt(context, triggerAt)
        return triggerAt
    }

    fun snooze(context: Context, minutes: Int = 5) {
        val triggerAt = System.currentTimeMillis() + minutes * 60_000L
        scheduleAt(context, triggerAt)
    }

    private fun scheduleAt(context: Context, triggerAtMillis: Long) {
        val am = context.getSystemService(Context.ALARM_SERVICE) as AlarmManager
        val info = AlarmManager.AlarmClockInfo(triggerAtMillis, showIntent(context))
        am.setAlarmClock(info, alarmPendingIntent(context))
    }

    fun cancel(context: Context) {
        val am = context.getSystemService(Context.ALARM_SERVICE) as AlarmManager
        am.cancel(alarmPendingIntent(context))
    }
}
