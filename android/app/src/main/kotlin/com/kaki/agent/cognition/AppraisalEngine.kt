package com.kaki.agent.cognition

import org.json.JSONObject
import kotlin.math.abs
import kotlin.math.exp

enum class Agency { SELF, USER, EXTERNAL }

data class ExpectationState(
    val expectedGoalProgress: Float = 0.25f,
    val expectedUserAlignment: Float = 0.55f,
    val expectedContinuity: Float = 0.80f,
    val activeIntent: String = "open conversation",
    val timestampMs: Long = 0L,
)

data class BehavioralSignals(
    val bargedIn: Boolean = false,
    val bargeInProgressRatio: Float = 1.0f,
    val turnLatencyMs: Long = 0L,
    val userPauseBeforeSpeakMs: Long = 0L,
    val toolOrApiError: Boolean = false,
    val repeatedOrCorrectedTurn: Boolean = false,
)

data class CognitiveEvaluation(
    val goalCongruence: Float,
    val observedGoalProgress: Float,
    val observedAlignment: Float,
    val observedContinuity: Float,
    val controllability: Float,
    val novelty: Float,
    val agency: Agency,
    val nextExpectation: ExpectationState,
    val summaryNote: String,
    val endConversation: Boolean = false,
)

data class AppraisalState(
    val valence: Float = 0.10f,
    val arousal: Float = 0.25f,
    val repairDrive: Float = 0.0f,
    val engagement: Float = 0.35f,
    val epistemicCuriosity: Float = 0.25f,
    val cognitiveLoad: Float = 0.15f,
    val coherence: Float = 0.75f,
    val lastPredictionError: Float = 0.0f,
    val lastGoalError: Float = 0.0f,
    val lastAlignmentError: Float = 0.0f,
    val activeExpectation: ExpectationState = ExpectationState(),
    val updatedAtMs: Long = 0L,
)

data class PredictionErrorReport(
    val goalError: Float,
    val alignmentError: Float,
    val continuityError: Float,
    val signedPredictionError: Float,
    val agency: Agency,
    val summaryNote: String,
    val updatedState: AppraisalState,
)

data class KokoroProsody(
    val speed: Float,
    val speakerId: Int,
    val registerLabel: String,
)

/**
 * Genuine expectation-vs-outcome EMA/OCC cognitive appraisal engine.
 *
 * No keyword regexes and no defensive masking: every state change comes from
 * signed discrepancies between prior [ExpectationState] and observed outcome
 * (behavioral phone signals + structured same-turn LLM evaluation).
 */
class AppraisalEngine(initialState: AppraisalState = AppraisalState()) {

    @Volatile
    var state: AppraisalState = initialState
        private set

    fun restore(saved: AppraisalState) {
        state = saved
    }

    /**
     * Decay all drives exponentially toward homeostatic calm baselines.
     */
    fun decayTo(nowMs: Long): AppraisalState {
        val cur = state
        if (cur.updatedAtMs <= 0L || nowMs <= cur.updatedAtMs) {
            state = cur.copy(updatedAtMs = nowMs)
            return state
        }
        val dtSec = ((nowMs - cur.updatedAtMs).coerceAtLeast(0L)) / 1000.0
        val fast = exp(-dtSec / 180.0).toFloat()     // 3 min tau
        val medium = exp(-dtSec / 420.0).toFloat()   // 7 min tau
        val slow = exp(-dtSec / 900.0).toFloat()     // 15 min tau

        val decayed = cur.copy(
            valence = lerp(0.08f, cur.valence, medium),
            arousal = lerp(0.22f, cur.arousal, fast),
            repairDrive = lerp(0.0f, cur.repairDrive, fast),
            engagement = lerp(0.30f, cur.engagement, slow),
            epistemicCuriosity = lerp(0.20f, cur.epistemicCuriosity, medium),
            cognitiveLoad = lerp(0.12f, cur.cognitiveLoad, fast),
            coherence = lerp(0.75f, cur.coherence, slow),
            updatedAtMs = nowMs,
        )
        state = decayed
        return decayed
    }

    /**
     * Evaluate discrepancy between prior expectation and observed outcome.
     */
    fun evaluateTurn(
        behavioral: BehavioralSignals,
        llmEval: CognitiveEvaluation?,
        nowMs: Long,
    ): PredictionErrorReport {
        val base = decayTo(nowMs)
        val expState = base.activeExpectation

        // Base observation from structured LLM appraisal, or neutral behavioral-only estimate.
        var obsGoal = llmEval?.observedGoalProgress ?: if (behavioral.toolOrApiError) -0.75f else expState.expectedGoalProgress
        var obsAlign = llmEval?.observedAlignment ?: expState.expectedUserAlignment
        var obsCont = llmEval?.observedContinuity ?: expState.expectedContinuity
        val goalCongruence = llmEval?.goalCongruence ?: if (behavioral.toolOrApiError) -0.6f else 0.0f
        val controllability = (llmEval?.controllability ?: 0.55f).coerceIn(0f, 1f)
        val novelty = (llmEval?.novelty ?: 0.2f).coerceIn(0f, 1f)
        val agency = llmEval?.agency ?: if (behavioral.toolOrApiError) Agency.EXTERNAL else Agency.SELF

        // Fold real, ground-truth phone behavioral signals directly into observed outcomes.
        if (behavioral.bargedIn) {
            val earlyPenalty = (1.0f - behavioral.bargeInProgressRatio.coerceIn(0f, 1f)).coerceAtLeast(0.25f)
            obsAlign = (obsAlign - 0.55f * earlyPenalty).coerceIn(-1f, 1f)
            obsCont = (obsCont - 0.65f * earlyPenalty).coerceIn(0f, 1f)
        }
        if (behavioral.toolOrApiError) {
            obsGoal = (obsGoal - 0.60f).coerceIn(-1f, 1f)
        }
        if (behavioral.repeatedOrCorrectedTurn) {
            obsAlign = (obsAlign - 0.45f).coerceIn(-1f, 1f)
            obsGoal = (obsGoal - 0.40f).coerceIn(-1f, 1f)
        }

        // Signed prediction errors: observed - expected
        val precisionWeight = if (behavioral.repeatedOrCorrectedTurn || behavioral.bargedIn) 1.35f else 1.0f
        val goalErr = ((obsGoal - expState.expectedGoalProgress) * precisionWeight).coerceIn(-1.5f, 1.5f)
        val alignErr = ((obsAlign - expState.expectedUserAlignment) * precisionWeight).coerceIn(-1.5f, 1.5f)
        val contErr = ((obsCont - expState.expectedContinuity) * precisionWeight).coerceIn(-1.5f, 1.5f)

        val combinedErr = (0.45f * goalErr + 0.40f * alignErr + 0.15f * contErr).coerceIn(-1.5f, 1.5f)
        val negMismatch = (-combinedErr).coerceAtLeast(0f)
        val posMismatch = combinedErr.coerceAtLeast(0f)

        // Functional EMA/OCC drive updates — never defensive masking.
        var repair = base.repairDrive
        var engagement = base.engagement
        var curiosity = base.epistemicCuriosity
        var valence = base.valence
        var arousal = base.arousal
        var load = base.cognitiveLoad
        var coherence = base.coherence

        if (negMismatch > 0.10f) {
            val selfWeight = when (agency) {
                Agency.SELF -> 1.0f
                Agency.EXTERNAL -> 0.55f
                Agency.USER -> 0.25f
            }
            repair = (repair + 0.55f * negMismatch * selfWeight).coerceIn(0f, 1f)
            valence = (valence - 0.35f * negMismatch + 0.10f * goalCongruence).coerceIn(-1f, 1f)
            arousal = (arousal + 0.28f * negMismatch).coerceIn(0f, 1f)
            coherence = (coherence - 0.30f * negMismatch).coerceIn(0f, 1f)
        }
        if (posMismatch > 0.08f) {
            engagement = (engagement + 0.42f * posMismatch).coerceIn(0f, 1f)
            valence = (valence + 0.38f * posMismatch + 0.12f * goalCongruence).coerceIn(-1f, 1f)
            repair = (repair * 0.55f).coerceIn(0f, 1f)
            coherence = (coherence + 0.22f * posMismatch).coerceIn(0f, 1f)
            arousal = (arousal + 0.12f * posMismatch).coerceIn(0f, 1f)
        }

        // Epistemic curiosity responds to novelty under lower controllability (don't guess, ask clearly).
        val epistemicPull = novelty * (1.1f - controllability * 0.6f)
        if (epistemicPull > 0.25f) {
            curiosity = (curiosity + 0.45f * epistemicPull).coerceIn(0f, 1f)
        }

        // Cognitive load tracks latency, barge-in interruptions, and prediction-error magnitude.
        val latencyLoad = (behavioral.turnLatencyMs / 6000f).coerceIn(0f, 0.35f)
        load = (load * 0.5f + 0.35f * abs(combinedErr) + latencyLoad + if (behavioral.bargedIn) 0.20f else 0f)
            .coerceIn(0f, 1f)

        val nextExp = llmEval?.nextExpectation?.copy(timestampMs = nowMs)
            ?: ExpectationState(
                expectedGoalProgress = (obsGoal * 0.5f + 0.15f).coerceIn(-1f, 1f),
                expectedUserAlignment = (obsAlign * 0.5f + 0.35f).coerceIn(-1f, 1f),
                expectedContinuity = if (behavioral.bargedIn) 0.55f else 0.80f,
                activeIntent = expState.activeIntent,
                timestampMs = nowMs,
            )

        val note = buildString {
            val llmNote = llmEval?.summaryNote?.trim()
            if (!llmNote.isNullOrEmpty()) {
                append(llmNote)
            } else if (behavioral.bargedIn) {
                append("User interrupted mid-turn (${(behavioral.bargeInProgressRatio * 100).toInt()}%)")
            } else if (behavioral.toolOrApiError) {
                append("Execution/API failure caused negative goal error")
            } else {
                append("Behavioral update")
            }
        }

        val updated = AppraisalState(
            valence = valence,
            arousal = arousal,
            repairDrive = repair,
            engagement = engagement,
            epistemicCuriosity = curiosity,
            cognitiveLoad = load,
            coherence = coherence,
            lastPredictionError = combinedErr,
            lastGoalError = goalErr,
            lastAlignmentError = alignErr,
            activeExpectation = nextExp,
            updatedAtMs = nowMs,
        )
        state = updated

        return PredictionErrorReport(
            goalError = goalErr,
            alignmentError = alignErr,
            continuityError = contErr,
            signedPredictionError = combinedErr,
            agency = agency,
            summaryNote = note,
            updatedState = updated,
        )
    }

    /**
     * Map live cognitive appraisal drives into Kokoro-82M speech prosody.
     */
    fun toKokoroProsody(baseSpeed: Float, baseSpeakerId: Int): KokoroProsody {
        val s = state
        val delta = when {
            s.repairDrive >= 0.40f -> -0.07f    // Deliberate, accountable pacing
            s.cognitiveLoad >= 0.65f -> -0.04f
            s.engagement >= 0.55f && s.valence > 0.15f -> +0.05f // Engaged, brisk cadence
            s.epistemicCuriosity >= 0.55f -> -0.01f
            else -> 0.0f
        }
        val label = when {
            s.repairDrive >= 0.40f -> "repair"
            s.epistemicCuriosity >= 0.55f -> "curious"
            s.engagement >= 0.55f && s.valence > 0.15f -> "engaged"
            s.valence < -0.20f -> "grounded"
            else -> "calm"
        }
        return KokoroProsody(
            speed = (baseSpeed + delta).coerceIn(0.88f, 1.12f),
            speakerId = baseSpeakerId,
            registerLabel = label,
        )
    }

    /**
     * Inject current expectation register and functional behavioral policy into the LLM system prompt.
     */
    fun buildSystemContextBlock(): String {
        val s = state
        val exp = s.activeExpectation
        val policy = when {
            s.repairDrive >= 0.40f ->
                "High repairDrive: prior expectation missed. Acknowledge the mismatch plainly without defending or rationalizing, stay concise, and verify what the user actually wants."
            s.epistemicCuriosity >= 0.55f ->
                "High epistemicCuriosity: uncertainty/novelty is elevated. Ask one sharp clarifying question rather than guessing."
            s.engagement >= 0.55f && s.valence > 0.15f ->
                "High engagement: alignment is strong. Be crisp, natural, and build directly on the shared thread."
            else ->
                "Steady state: respond naturally and concisely in spoken conversational prose."
        }
        return """
<COGNITIVE_APPRAISAL>
expectation: goal=${fmt(exp.expectedGoalProgress)}, align=${fmt(exp.expectedUserAlignment)}, cont=${fmt(exp.expectedContinuity)}, intent="${exp.activeIntent.take(64)}"
last_prediction_error: total=${fmt(s.lastPredictionError)}, goal=${fmt(s.lastGoalError)}, align=${fmt(s.lastAlignmentError)}
drives: valence=${fmt(s.valence)}, arousal=${fmt(s.arousal)}, repair=${fmt(s.repairDrive)}, engage=${fmt(s.engagement)}, curious=${fmt(s.epistemicCuriosity)}, load=${fmt(s.cognitiveLoad)}, coherence=${fmt(s.coherence)}
policy: $policy
At the very END of your reply, on a new line, output EXACTLY one compact tag (never mention it in speech):
<APPRAISAL_JSON>{"gc":0.0,"og":0.0,"oa":0.0,"oc":0.8,"ctrl":0.7,"nov":0.2,"agency":"SELF","ng":0.3,"na":0.6,"nc":0.8,"intent":"short intent","note":"<=12 words","end":false}</APPRAISAL_JSON>
Keys: gc=goalCongruence[-1..1], og=observedGoalProgress[-1..1], oa=observedAlignment[-1..1], oc=observedContinuity[0..1], ctrl=controllability[0..1], nov=novelty[0..1], agency=SELF|USER|EXTERNAL, ng/na/nc=next expectation for the user's next turn, end=true ONLY when the user is dismissing you, saying goodbye, telling you to go away/stop/leave them alone, or closing the conversation (any phrasing or language); otherwise false.
</COGNITIVE_APPRAISAL>
""".trimIndent()
    }

    companion object {
        private const val OPEN_TAG = "<APPRAISAL_JSON>"
        private const val CLOSE_TAG = "</APPRAISAL_JSON>"

        fun parseAndStripAppraisalTrailer(rawReply: String): Pair<String, CognitiveEvaluation?> {
            val openIdx = rawReply.indexOf(OPEN_TAG)
            if (openIdx < 0) return rawReply.trim() to null
            val spoken = rawReply.substring(0, openIdx).trim()
            val closeIdx = rawReply.indexOf(CLOSE_TAG, openIdx + OPEN_TAG.length)
            if (closeIdx < 0) return spoken to null
            val jsonStr = rawReply.substring(openIdx + OPEN_TAG.length, closeIdx).trim()
            val eval = try {
                val o = JSONObject(jsonStr)
                val agencyStr = o.optString("agency", "SELF").uppercase()
                val agency = when (agencyStr) {
                    "USER" -> Agency.USER
                    "EXTERNAL" -> Agency.EXTERNAL
                    else -> Agency.SELF
                }
                CognitiveEvaluation(
                    goalCongruence = o.optDouble("gc", 0.0).toFloat().coerceIn(-1f, 1f),
                    observedGoalProgress = o.optDouble("og", 0.0).toFloat().coerceIn(-1f, 1f),
                    observedAlignment = o.optDouble("oa", 0.3).toFloat().coerceIn(-1f, 1f),
                    observedContinuity = o.optDouble("oc", 0.8).toFloat().coerceIn(0f, 1f),
                    controllability = o.optDouble("ctrl", 0.6).toFloat().coerceIn(0f, 1f),
                    novelty = o.optDouble("nov", 0.2).toFloat().coerceIn(0f, 1f),
                    agency = agency,
                    nextExpectation = ExpectationState(
                        expectedGoalProgress = o.optDouble("ng", 0.25).toFloat().coerceIn(-1f, 1f),
                        expectedUserAlignment = o.optDouble("na", 0.55).toFloat().coerceIn(-1f, 1f),
                        expectedContinuity = o.optDouble("nc", 0.80).toFloat().coerceIn(0f, 1f),
                        activeIntent = o.optString("intent", "open conversation").take(64),
                    ),
                    summaryNote = o.optString("note", "").take(96),
                    endConversation = o.optBoolean("end", false),
                )
            } catch (_: Exception) {
                null
            }
            return spoken to eval
        }

        private fun lerp(target: Float, current: Float, factor: Float): Float =
            target + (current - target) * factor

        private fun fmt(v: Float): String = String.format(java.util.Locale.US, "%.2f", v)
    }
}
