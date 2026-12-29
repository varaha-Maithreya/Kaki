package com.kaki.agent.audio

/**
 * Semantic / syntactic End-of-Turn (EOT) gate paired with Silero VAD v5.
 *
 * Replaces the single hardcoded 950 ms RMS cutoff:
 * - Complete question/statement punctuation -> finalize in ~320 ms.
 * - Neutral utterance -> finalize in ~620 ms.
 * - Incomplete trailing connector/preposition/filler -> hold up to 1,850 ms
 *   so natural thinking pauses are never chopped mid-thought.
 */
object EndOfTurnDetector {

    const val FAST_END_MS = 320L
    const val NORMAL_END_MS = 620L
    const val INCOMPLETE_HOLD_MS = 1850L
    const val MAX_SPEECH_MS = 20000L

    private val TRAILING_INCOMPLETE_WORDS = setOf(
        "that", "which", "who", "whom", "whose", "where", "when", "while",
        "and", "or", "but", "so", "because", "if", "though", "although", "unless",
        "to", "for", "of", "with", "about", "into", "from", "at", "by", "on", "in",
        "the", "a", "an", "this", "these", "those", "my", "your", "our", "its",
        "is", "are", "was", "were", "be", "been", "being", "will", "would", "should", "could", "can", "might",
        "um", "uh", "hmm", "er", "like", "maybe", "actually", "just", "well",
    )

    private val COMPLETE_SHORT_REPLIES = setOf(
        "yes", "yeah", "yep", "no", "nope", "okay", "ok", "sure", "thanks", "thank you",
        "stop", "cancel", "done", "bye", "goodbye", "got it", "sounds good", "go ahead",
    )

    fun requiredSilenceMs(partialTranscript: String): Long {
        val raw = partialTranscript.trim()
        if (raw.isEmpty()) return NORMAL_END_MS

        if (raw.endsWith("?") || raw.endsWith("!") || raw.endsWith(".")) {
            return FAST_END_MS
        }

        val normalized = raw.lowercase()
            .replace(Regex("[^a-z0-9'\\s]"), " ")
            .replace(Regex("\\s+"), " ")
            .trim()
        if (normalized.isEmpty()) return NORMAL_END_MS

        if (COMPLETE_SHORT_REPLIES.contains(normalized)) {
            return FAST_END_MS
        }

        val lastWord = normalized.substringAfterLast(' ')
        if (TRAILING_INCOMPLETE_WORDS.contains(lastWord)) {
            return INCOMPLETE_HOLD_MS
        }
        return NORMAL_END_MS
    }

    fun shouldFinalizeTurn(
        partialTranscript: String,
        vadSilenceMs: Long,
        speechDurationMs: Long,
    ): Boolean {
        if (speechDurationMs >= MAX_SPEECH_MS) return true
        val needMs = requiredSilenceMs(partialTranscript)
        return vadSilenceMs >= needMs
    }
}
