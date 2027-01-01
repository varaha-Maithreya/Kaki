package com.kaki.agent

import com.kaki.agent.audio.KokoroTtsEngine
import com.kaki.agent.llm.AgentContinuationPolicy
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class AgentCoreTests {

    @Test
    fun wakeWord_exactTrigger_matchesWithEmptyPrompt() {
        val res = WakeWordMatcher.match("Kaki", "Kaki", "khaki, cocky")
        assertTrue(res.matched)
        assertEquals("", res.remainingPrompt)

        val prefixed = WakeWordMatcher.match("hey kaki", "Kaki", "khaki, cocky")
        assertTrue(prefixed.matched)
        assertEquals("", prefixed.remainingPrompt)
    }

    @Test
    fun wakeWord_prefixWithCommand_extractsRemainingPrompt() {
        val res = WakeWordMatcher.match("hey jasmine open whatsapp", "Jasmine", "")
        assertTrue(res.matched)
        assertEquals("open whatsapp", res.remainingPrompt)
    }

    @Test
    fun wakeWord_aliasesCsv_matchesAliasAndExtractsCommand() {
        val res = WakeWordMatcher.match("hi khaki set a timer for five minutes", "Kaki", "khaki, cocky")
        assertTrue(res.matched)
        assertEquals("set a timer for five minutes", res.remainingPrompt)

        val secondAlias = WakeWordMatcher.match("okay cocky what time is it", "Kaki", "khaki, cocky")
        assertTrue(secondAlias.matched)
        assertEquals("what time is it", secondAlias.remainingPrompt)
    }

    @Test
    fun wakeWord_nonTrigger_isRejected() {
        val res = WakeWordMatcher.match("open whatsapp and check my messages", "Kaki", "khaki, cocky")
        assertFalse(res.matched)
        assertEquals("", res.remainingPrompt)

        val substring = WakeWordMatcher.match("stop kaking around", "Kaki", "khaki")
        assertFalse(substring.matched)
        assertEquals("", substring.remainingPrompt)
    }

    @Test
    fun wakeWord_punctuationAndCase_areNormalized() {
        val res = WakeWordMatcher.match("HEY, Jasmine!! Open WhatsApp?", "Jasmine", "")
        assertTrue(res.matched)
        assertEquals("open whatsapp", res.remainingPrompt)

        val upper = WakeWordMatcher.match("OKAY, KAKI... check weather.", "Kaki", "khaki")
        assertTrue(upper.matched)
        assertEquals("check weather", upper.remainingPrompt)
    }

    @Test
    fun continuationPolicy_deferredPromises_requireNudge() {
        assertTrue(
            AgentContinuationPolicy.needsContinuationNudge(
                stepText = "I'll open WhatsApp and check",
                userText = "Check WhatsApp for messages from Mom",
                executedToolCount = 0,
                hasActiveTask = false,
            ),
        )
        assertTrue(
            AgentContinuationPolicy.needsContinuationNudge(
                stepText = "Let me set that alarm",
                userText = "Set an alarm for 7 AM",
                executedToolCount = 0,
                hasActiveTask = false,
            ),
        )
        assertTrue(
            AgentContinuationPolicy.needsContinuationNudge(
                stepText = "Hang on, checking now",
                userText = "Check my notifications",
                executedToolCount = 0,
                hasActiveTask = false,
            ),
        )
    }

    @Test
    fun continuationPolicy_shortFactualReply_doesNotRequireNudge() {
        assertFalse(
            AgentContinuationPolicy.needsContinuationNudge(
                stepText = "It is 3:45 PM.",
                userText = "What time is it?",
                executedToolCount = 0,
                hasActiveTask = false,
            ),
        )
    }

    @Test
    fun continuationPolicy_unfinishedActiveTask_requiresNudge() {
        assertTrue(
            AgentContinuationPolicy.needsContinuationNudge(
                stepText = "I tapped the search icon.",
                userText = "Find the latest message from Alex",
                executedToolCount = 2,
                hasActiveTask = true,
            ),
        )
    }

    @Test
    fun continuationPolicy_idleNonToolReply_doesNotRequireNudge() {
        assertFalse(
            AgentContinuationPolicy.needsContinuationNudge(
                stepText = "Good morning! How can I help you today?",
                userText = "Hi",
                executedToolCount = 0,
                hasActiveTask = false,
            ),
        )
    }

    @Test
    fun continuationPolicy_conversationalFarewells_doNotRequireNudge() {
        assertFalse(
            AgentContinuationPolicy.needsContinuationNudge(
                stepText = "Alright, I'll catch you later! Have a great one!",
                userText = "Nothing much you can go away.",
                executedToolCount = 0,
                hasActiveTask = true,
            ),
        )
        assertFalse(
            AgentContinuationPolicy.needsContinuationNudge(
                stepText = "I'll be here whenever you need me.",
                userText = "Thanks, that's all",
                executedToolCount = 0,
                hasActiveTask = true,
            ),
        )
        assertFalse(
            AgentContinuationPolicy.needsContinuationNudge(
                stepText = "Alright, catching you later!",
                userText = "Bye",
                executedToolCount = 0,
                hasActiveTask = true,
            ),
        )
    }

    @Test
    fun dualRegisterVoice_usesEnergeticByDefaultAndWarmOnlyForRepairOrGrounded() {
        assertTrue(KokoroTtsEngine.shouldUseEnergeticVoice("engaged"))
        assertTrue(KokoroTtsEngine.shouldUseEnergeticVoice("ENGAGED"))
        assertTrue(KokoroTtsEngine.shouldUseEnergeticVoice("calm"))
        assertTrue(KokoroTtsEngine.shouldUseEnergeticVoice("curious"))
        assertFalse(KokoroTtsEngine.shouldUseEnergeticVoice("repair"))
        assertFalse(KokoroTtsEngine.shouldUseEnergeticVoice("REPAIR"))
        assertFalse(KokoroTtsEngine.shouldUseEnergeticVoice("grounded"))
    }

    @Test
    fun dualRegisterVoice_padsEnergeticSentenceOnsetsWithEllipsis() {
        assertEquals(
            "What would you like to do?",
            KokoroTtsEngine.prepareTextForRegister("What would you like to do?", useEnergetic = false),
        )
        assertEquals(
            "... What would you like to do?",
            KokoroTtsEngine.prepareTextForRegister("What would you like to do?", useEnergetic = true),
        )
        assertEquals(
            "... Two options visible. ... What would you like to do next?",
            KokoroTtsEngine.prepareTextForRegister(
                "Two options visible. What would you like to do next?",
                useEnergetic = true,
            ),
        )
    }
}
