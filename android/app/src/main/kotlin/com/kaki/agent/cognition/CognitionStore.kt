package com.kaki.agent.cognition

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import java.util.UUID

data class EpisodicTurn(
    val isUser: Boolean,
    val text: String,
    val ts: Long,
)

data class AgentTaskRecord(
    val id: String,
    val goal: String,
    val status: String,
    val summary: String,
    val createdAt: Long,
    val updatedAt: Long,
)

data class AgentTaskStepRecord(
    val stepNum: Int,
    val toolName: String,
    val argsSummary: String,
    val ok: Boolean,
    val resultSummary: String,
    val ts: Long,
)

/**
 * Local SQLite persistence for Kaki's on-device expectation-vs-outcome appraisal state,
 * prediction-error traces, and standalone episodic memory.
 */
class CognitionStore(context: Context) :
    SQLiteOpenHelper(context.applicationContext, DB_NAME, null, DB_VERSION) {

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS appraisal_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                valence REAL NOT NULL,
                arousal REAL NOT NULL,
                repair_drive REAL NOT NULL,
                engagement REAL NOT NULL,
                curiosity REAL NOT NULL,
                cognitive_load REAL NOT NULL,
                coherence REAL NOT NULL,
                last_pred_err REAL NOT NULL,
                last_goal_err REAL NOT NULL,
                last_align_err REAL NOT NULL,
                exp_goal REAL NOT NULL,
                exp_align REAL NOT NULL,
                exp_cont REAL NOT NULL,
                exp_intent TEXT NOT NULL,
                exp_ts INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            )
            """.trimIndent(),
        )
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS prediction_traces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts INTEGER NOT NULL,
                user_text TEXT NOT NULL,
                reply_text TEXT NOT NULL,
                goal_err REAL NOT NULL,
                align_err REAL NOT NULL,
                cont_err REAL NOT NULL,
                total_err REAL NOT NULL,
                barge_in INTEGER NOT NULL,
                agency TEXT NOT NULL,
                repair_drive REAL NOT NULL,
                engagement REAL NOT NULL,
                curiosity REAL NOT NULL,
                summary_note TEXT NOT NULL
            )
            """.trimIndent(),
        )
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS episodic_turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts INTEGER NOT NULL,
                is_user INTEGER NOT NULL,
                text TEXT NOT NULL
            )
            """.trimIndent(),
        )
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS agent_tasks (
                id TEXT PRIMARY KEY,
                goal TEXT NOT NULL,
                status TEXT NOT NULL,
                summary TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            )
            """.trimIndent(),
        )
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS agent_task_steps (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id TEXT NOT NULL,
                step_num INTEGER NOT NULL,
                tool_name TEXT NOT NULL,
                args_summary TEXT NOT NULL,
                ok INTEGER NOT NULL,
                result_summary TEXT NOT NULL,
                ts INTEGER NOT NULL
            )
            """.trimIndent(),
        )
        db.execSQL(
            "CREATE INDEX IF NOT EXISTS idx_agent_task_steps_task_id ON agent_task_steps(task_id, id)",
        )
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        onCreate(db)
    }

    fun loadState(): AppraisalState {
        val db = readableDatabase
        db.rawQuery("SELECT * FROM appraisal_state WHERE id = 1", null).use { c ->
            if (!c.moveToFirst()) return AppraisalState()
            return AppraisalState(
                valence = c.getFloat(c.getColumnIndexOrThrow("valence")),
                arousal = c.getFloat(c.getColumnIndexOrThrow("arousal")),
                repairDrive = c.getFloat(c.getColumnIndexOrThrow("repair_drive")),
                engagement = c.getFloat(c.getColumnIndexOrThrow("engagement")),
                epistemicCuriosity = c.getFloat(c.getColumnIndexOrThrow("curiosity")),
                cognitiveLoad = c.getFloat(c.getColumnIndexOrThrow("cognitive_load")),
                coherence = c.getFloat(c.getColumnIndexOrThrow("coherence")),
                lastPredictionError = c.getFloat(c.getColumnIndexOrThrow("last_pred_err")),
                lastGoalError = c.getFloat(c.getColumnIndexOrThrow("last_goal_err")),
                lastAlignmentError = c.getFloat(c.getColumnIndexOrThrow("last_align_err")),
                activeExpectation = ExpectationState(
                    expectedGoalProgress = c.getFloat(c.getColumnIndexOrThrow("exp_goal")),
                    expectedUserAlignment = c.getFloat(c.getColumnIndexOrThrow("exp_align")),
                    expectedContinuity = c.getFloat(c.getColumnIndexOrThrow("exp_cont")),
                    activeIntent = c.getString(c.getColumnIndexOrThrow("exp_intent")),
                    timestampMs = c.getLong(c.getColumnIndexOrThrow("exp_ts")),
                ),
                updatedAtMs = c.getLong(c.getColumnIndexOrThrow("updated_at")),
            )
        }
    }

    fun saveState(s: AppraisalState) {
        val cv = ContentValues().apply {
            put("id", 1)
            put("valence", s.valence)
            put("arousal", s.arousal)
            put("repair_drive", s.repairDrive)
            put("engagement", s.engagement)
            put("curiosity", s.epistemicCuriosity)
            put("cognitive_load", s.cognitiveLoad)
            put("coherence", s.coherence)
            put("last_pred_err", s.lastPredictionError)
            put("last_goal_err", s.lastGoalError)
            put("last_align_err", s.lastAlignmentError)
            put("exp_goal", s.activeExpectation.expectedGoalProgress)
            put("exp_align", s.activeExpectation.expectedUserAlignment)
            put("exp_cont", s.activeExpectation.expectedContinuity)
            put("exp_intent", s.activeExpectation.activeIntent)
            put("exp_ts", s.activeExpectation.timestampMs)
            put("updated_at", s.updatedAtMs)
        }
        writableDatabase.insertWithOnConflict("appraisal_state", null, cv, SQLiteDatabase.CONFLICT_REPLACE)
    }

    fun recordTrace(
        ts: Long,
        userText: String,
        replyText: String,
        report: PredictionErrorReport,
        bargedIn: Boolean,
    ) {
        val s = report.updatedState
        val cv = ContentValues().apply {
            put("ts", ts)
            put("user_text", userText.take(500))
            put("reply_text", replyText.take(500))
            put("goal_err", report.goalError)
            put("align_err", report.alignmentError)
            put("cont_err", report.continuityError)
            put("total_err", report.signedPredictionError)
            put("barge_in", if (bargedIn) 1 else 0)
            put("agency", report.agency.name)
            put("repair_drive", s.repairDrive)
            put("engagement", s.engagement)
            put("curiosity", s.epistemicCuriosity)
            put("summary_note", report.summaryNote.take(120))
        }
        val db = writableDatabase
        db.insert("prediction_traces", null, cv)
        db.execSQL("DELETE FROM prediction_traces WHERE id NOT IN (SELECT id FROM prediction_traces ORDER BY id DESC LIMIT 200)")
    }

    fun appendTurn(isUser: Boolean, text: String, ts: Long = System.currentTimeMillis()) {
        val clean = text.trim()
        if (clean.isEmpty()) return
        val cv = ContentValues().apply {
            put("ts", ts)
            put("is_user", if (isUser) 1 else 0)
            put("text", clean.take(2000))
        }
        val db = writableDatabase
        db.insert("episodic_turns", null, cv)
        db.execSQL("DELETE FROM episodic_turns WHERE id NOT IN (SELECT id FROM episodic_turns ORDER BY id DESC LIMIT 40)")
    }

    fun recentTurns(limit: Int = 14): List<EpisodicTurn> {
        val out = mutableListOf<EpisodicTurn>()
        readableDatabase.rawQuery(
            "SELECT is_user, text, ts FROM episodic_turns ORDER BY id DESC LIMIT ?",
            arrayOf(limit.toString()),
        ).use { c ->
            while (c.moveToNext()) {
                out.add(
                    EpisodicTurn(
                        isUser = c.getInt(0) == 1,
                        text = c.getString(1),
                        ts = c.getLong(2),
                    ),
                )
            }
        }
        return out.reversed()
    }

    fun createTask(goal: String): String {
        val now = System.currentTimeMillis()
        val id = UUID.randomUUID().toString().replace("-", "")
        val cleanGoal = goal.trim().take(1000).ifEmpty { "Unnamed task" }
        val cv = ContentValues().apply {
            put("id", id)
            put("goal", cleanGoal)
            put("status", STATUS_RUNNING)
            put("summary", "")
            put("created_at", now)
            put("updated_at", now)
        }
        val db = writableDatabase
        db.insert("agent_tasks", null, cv)
        db.execSQL(
            """
            DELETE FROM agent_tasks
            WHERE id NOT IN (SELECT id FROM agent_tasks ORDER BY updated_at DESC LIMIT 50)
            """.trimIndent(),
        )
        db.execSQL(
            """
            DELETE FROM agent_task_steps
            WHERE task_id NOT IN (SELECT id FROM agent_tasks)
            """.trimIndent(),
        )
        return id
    }

    fun updateTaskStatus(taskId: String, status: String, summary: String = "") {
        if (taskId.isBlank()) return
        val now = System.currentTimeMillis()
        val cv = ContentValues().apply {
            put("status", status.trim().ifEmpty { STATUS_RUNNING })
            put("updated_at", now)
            val cleanSummary = summary.trim().take(1000)
            if (cleanSummary.isNotEmpty()) {
                put("summary", cleanSummary)
            }
        }
        writableDatabase.update("agent_tasks", cv, "id = ?", arrayOf(taskId))
    }

    fun appendTaskStep(
        taskId: String,
        stepNum: Int,
        toolName: String,
        argsSummary: String,
        ok: Boolean,
        resultSummary: String,
        ts: Long = System.currentTimeMillis(),
    ) {
        if (taskId.isBlank()) return
        val cv = ContentValues().apply {
            put("task_id", taskId)
            put("step_num", stepNum)
            put("tool_name", toolName.take(80))
            put("args_summary", argsSummary.take(240))
            put("ok", if (ok) 1 else 0)
            put("result_summary", resultSummary.take(400))
            put("ts", ts)
        }
        val db = writableDatabase
        db.insert("agent_task_steps", null, cv)
        val taskTouch = ContentValues().apply { put("updated_at", ts) }
        db.update("agent_tasks", taskTouch, "id = ?", arrayOf(taskId))
        db.execSQL(
            """
            DELETE FROM agent_task_steps
            WHERE task_id = ? AND id NOT IN (
                SELECT id FROM agent_task_steps WHERE task_id = ? ORDER BY id DESC LIMIT 60
            )
            """.trimIndent(),
            arrayOf(taskId, taskId),
        )
    }

    fun getActiveOrRecentTask(): AgentTaskRecord? {
        val db = readableDatabase
        db.rawQuery(
            """
            SELECT id, goal, status, summary, created_at, updated_at
            FROM agent_tasks
            WHERE status IN ('RUNNING', 'PAUSED', 'AWAITING_USER')
            ORDER BY updated_at DESC
            LIMIT 1
            """.trimIndent(),
            null,
        ).use { c ->
            if (c.moveToFirst()) return readTaskRecord(c)
        }
        db.rawQuery(
            """
            SELECT id, goal, status, summary, created_at, updated_at
            FROM agent_tasks
            ORDER BY updated_at DESC
            LIMIT 1
            """.trimIndent(),
            null,
        ).use { c ->
            if (c.moveToFirst()) return readTaskRecord(c)
        }
        return null
    }

    fun recentTaskSteps(taskId: String, limit: Int = 15): List<AgentTaskStepRecord> {
        if (taskId.isBlank() || limit <= 0) return emptyList()
        val out = mutableListOf<AgentTaskStepRecord>()
        readableDatabase.rawQuery(
            """
            SELECT step_num, tool_name, args_summary, ok, result_summary, ts
            FROM agent_task_steps
            WHERE task_id = ?
            ORDER BY id DESC
            LIMIT ?
            """.trimIndent(),
            arrayOf(taskId, limit.toString()),
        ).use { c ->
            while (c.moveToNext()) {
                out.add(
                    AgentTaskStepRecord(
                        stepNum = c.getInt(0),
                        toolName = c.getString(1),
                        argsSummary = c.getString(2),
                        ok = c.getInt(3) == 1,
                        resultSummary = c.getString(4),
                        ts = c.getLong(5),
                    ),
                )
            }
        }
        return out.reversed()
    }

    fun buildActiveTaskContextBlock(): String {
        val task = getActiveOrRecentTask() ?: return ""
        val steps = recentTaskSteps(task.id, 12)
        return buildString {
            append("<ACTIVE_TASK>\n")
            append("id=").append(task.id).append(" status=").append(task.status).append("\n")
            append("goal: ").append(task.goal.replace('\n', ' ')).append("\n")
            if (task.summary.isNotBlank()) {
                append("summary: ").append(task.summary.replace('\n', ' ')).append("\n")
            }
            if (steps.isEmpty()) {
                append("steps: (none recorded yet)\n")
            } else {
                append("recent_steps:\n")
                for (step in steps) {
                    val outcome = if (step.ok) "OK" else "ERR"
                    val cleanArgs = step.argsSummary.replace('\n', ' ').take(100)
                    val cleanRes = step.resultSummary.replace('\n', ' ').take(160)
                    append("  #").append(step.stepNum)
                        .append(' ').append(step.toolName)
                        .append('(').append(cleanArgs).append(") -> ")
                        .append(outcome).append(": ").append(cleanRes)
                        .append('\n')
                }
            }
            append("</ACTIVE_TASK>")
        }
    }

    private fun readTaskRecord(c: android.database.Cursor): AgentTaskRecord =
        AgentTaskRecord(
            id = c.getString(0),
            goal = c.getString(1),
            status = c.getString(2),
            summary = c.getString(3),
            createdAt = c.getLong(4),
            updatedAt = c.getLong(5),
        )

    companion object {
        private const val DB_NAME = "kaki_cognition.db"
        private const val DB_VERSION = 2
        const val STATUS_RUNNING = "RUNNING"
        const val STATUS_COMPLETED = "COMPLETED"
        const val STATUS_AWAITING_USER = "AWAITING_USER"
        const val STATUS_PAUSED = "PAUSED"
        const val STATUS_FAILED = "FAILED"
    }
}
