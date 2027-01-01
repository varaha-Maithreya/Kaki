package com.kaki.agent

import com.kaki.agent.audio.ClauseChunker
import com.kaki.agent.audio.EndOfTurnDetector
import com.kaki.agent.cognition.Agency
import com.kaki.agent.cognition.AppraisalEngine
import com.kaki.agent.cognition.AppraisalState
import com.kaki.agent.cognition.BehavioralSignals
import com.kaki.agent.cognition.CognitiveEvaluation
import com.kaki.agent.cognition.ExpectationState
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class AppraisalAndTurnTests {

    @Test
    fun negative_self_agency_discrepancy_raises_repair_drive_without_defensive_mask() {
        val engine = AppraisalEngine(
            AppraisalState(
                activeExpectation = ExpectationState(
                    expectedGoalProgress = 0.7f,
                    expectedUserAlignment = 0.8f,
                    expectedContinuity = 0.9f,
                    activeIntent = "configure audio",
                    timestampMs = 1_000L,
                ),
                updatedAtMs = 1_000L,
            ),
        )
        val report = engine.evaluateTurn(
            behavioral = BehavioralSignals(repeatedOrCorrectedTurn = true),
            llmEval = CognitiveEvaluation(
                goalCongruence = -0.6f,
                observedGoalProgress = -0.4f,
                observedAlignment = -0.2f,
                observedContinuity = 0.5f,
                controllability = 0.8f,
                novelty = 0.1f,
                agency = Agency.SELF,
                nextExpectation = ExpectationState(0.2f, 0.4f, 0.7f, "fix mismatch"),
                summaryNote = "Missed user request",
            ),
            nowMs = 2_000L,
        )
        assertTrue("Expected negative prediction error", report.signedPredictionError < -0.5f)
        assertTrue("Expected repairDrive elevated", report.updatedState.repairDrive >= 0.40f)
        assertTrue("Expected valence reduced", report.updatedState.valence < 0f)
        val policy = engine.buildSystemContextBlock()
        assertTrue(policy.contains("without defending"))
        val prosody = engine.toKokoroProsody(1.0f, 0)
        assertEquals("repair", prosody.registerLabel)
        assertTrue("Repair speed should slow slightly", prosody.speed < 1.0f)
    }

    @Test
    fun barge_in_increases_alignment_and_continuity_discrepancy() {
        val engine = AppraisalEngine(AppraisalState(updatedAtMs = 1_000L))
        val baseline = engine.evaluateTurn(
            behavioral = BehavioralSignals(bargedIn = false),
            llmEval = null,
            nowMs = 2_000L,
        )
        val engine2 = AppraisalEngine(AppraisalState(updatedAtMs = 1_000L))
        val barged = engine2.evaluateTurn(
            behavioral = BehavioralSignals(bargedIn = true, bargeInProgressRatio = 0.2f),
            llmEval = null,
            nowMs = 2_000L,
        )
        assertTrue(barged.alignmentError < baseline.alignmentError)
        assertTrue(barged.continuityError < baseline.continuityError)
        assertTrue(barged.updatedState.repairDrive > baseline.updatedState.repairDrive)
    }

    @Test
    fun positive_discrepancy_raises_engagement_and_novelty_raises_curiosity() {
        val engine = AppraisalEngine(AppraisalState(updatedAtMs = 1_000L))
        val report = engine.evaluateTurn(
            behavioral = BehavioralSignals(),
            llmEval = CognitiveEvaluation(
                goalCongruence = 0.8f,
                observedGoalProgress = 0.9f,
                observedAlignment = 0.95f,
                observedContinuity = 0.95f,
                controllability = 0.2f,
                novelty = 0.9f,
                agency = Agency.SELF,
                nextExpectation = ExpectationState(0.6f, 0.8f, 0.9f, "explore"),
                summaryNote = "Strong alignment on novel idea",
            ),
            nowMs = 2_000L,
        )
        assertTrue(report.signedPredictionError > 0.3f)
        assertTrue(report.updatedState.engagement > 0.45f)
        assertTrue(report.updatedState.epistemicCuriosity > 0.50f)
    }

    @Test
    fun exponential_decay_returns_drives_toward_baseline() {
        val engine = AppraisalEngine(
            AppraisalState(
                valence = -0.8f,
                arousal = 0.95f,
                repairDrive = 0.9f,
                updatedAtMs = 1_000L,
            ),
        )
        val decayed = engine.decayTo(1_000L + 1_200_000L) // +20 min
        assertTrue(decayed.repairDrive < 0.05f)
        assertTrue(decayed.arousal < 0.30f)
        assertTrue(decayed.valence > -0.1f)
    }

    @Test
    fun parse_and_strip_appraisal_trailer_works_cleanly() {
        val raw = "Got it, let's check the audio logs.\n<APPRAISAL_JSON>{\"gc\":0.5,\"og\":0.6,\"oa\":0.8,\"oc\":0.9,\"ctrl\":0.8,\"nov\":0.2,\"agency\":\"SELF\",\"ng\":0.5,\"na\":0.7,\"nc\":0.9,\"intent\":\"check logs\",\"note\":\"clear pivot\"}</APPRAISAL_JSON>"
        val (spoken, eval) = AppraisalEngine.parseAndStripAppraisalTrailer(raw)
        assertEquals("Got it, let's check the audio logs.", spoken)
        assertNotNull(eval)
        assertEquals(Agency.SELF, eval!!.agency)
        assertEquals("check logs", eval.nextExpectation.activeIntent)
        assertFalse(eval.endConversation)

        val dismissRaw = "Alright, catch you later!\n<APPRAISAL_JSON>{\"gc\":0.5,\"og\":0.8,\"oa\":0.9,\"oc\":0.9,\"ctrl\":0.9,\"nov\":0.0,\"agency\":\"USER\",\"ng\":0.0,\"na\":0.5,\"nc\":0.5,\"intent\":\"dismiss\",\"note\":\"user ended chat\",\"end\":true}</APPRAISAL_JSON>"
        val (dismissSpoken, dismissEval) = AppraisalEngine.parseAndStripAppraisalTrailer(dismissRaw)
        assertEquals("Alright, catch you later!", dismissSpoken)
        assertNotNull(dismissEval)
        assertTrue(dismissEval!!.endConversation)
    }

    @Test
    fun end_of_turn_detector_holds_incomplete_clause_and_fast_closes_question() {
        assertTrue(EndOfTurnDetector.shouldFinalizeTurn("What do you think?", 350L, 1200L))
        assertFalse(
            "Incomplete trailing 'that' must hold past old 950ms RMS cutoff",
            EndOfTurnDetector.shouldFinalizeTurn("Is there a Kokoro pretrained version that", 1100L, 2500L),
        )
        assertTrue(
            EndOfTurnDetector.shouldFinalizeTurn("Is there a Kokoro pretrained version that", 1900L, 3500L),
        )
    }

    @Test
    fun clause_chunker_streams_sentences_and_suppresses_appraisal_trailer() {
        // Default cohesive sentence-merging (firstClauseMinChars = 40, minClauseChars = 160).
        val defaultChunker = ClauseChunker()
        assertTrue(defaultChunker.push("Okay, got it. ").isEmpty())
        val mergedFirst = defaultChunker.push("Let's run Kokoro locally.\n<APPRAI")
        assertEquals(listOf("Okay, got it. Let's run Kokoro locally."), mergedFirst)
        assertTrue(defaultChunker.push("SAL_JSON>{\"gc\":0.5}</APPRAISAL_JSON>").isEmpty())
        assertTrue(defaultChunker.finish().isEmpty())

        // Subsequent short sentence after first emission stays buffered below minClauseChars = 160 until finish().
        val mergingChunker = ClauseChunker()
        val first = mergingChunker.push("This first sentence is definitely long enough to flush right now. ")
        assertEquals(listOf("This first sentence is definitely long enough to flush right now."), first)
        assertTrue(mergingChunker.push("Short follow-up. ").isEmpty())
        assertEquals(listOf("Short follow-up."), mergingChunker.finish())

        // Low-threshold chunker emits short sentences immediately while still suppressing split trailer.
        val eagerChunker = ClauseChunker(minClauseChars = 16, firstClauseMinChars = 10)
        assertEquals(listOf("Okay, got it."), eagerChunker.push("Okay, got it. "))
        assertEquals(listOf("Let's run Kokoro locally."), eagerChunker.push("Let's run Kokoro locally.\n<APPRAI"))
        assertTrue(eagerChunker.push("SAL_JSON>{\"gc\":0.5}</APPRAISAL_JSON>").isEmpty())
        assertTrue(eagerChunker.finish().isEmpty())
    }
}
