package com.kaki.agent.audio

/**
 * Incremental streaming clause chunker that:
 * 1. Suppresses `<APPRAISAL_JSON>...</APPRAISAL_JSON>` trailers so metadata is never spoken.
 * 2. Emits speakable clauses immediately on sentence boundaries or natural pauses (>= 36 chars)
 *    so on-device Kokoro-82M starts synthesizing while the LLM is still streaming tokens.
 */
class ClauseChunker(
    private val minClauseChars: Int = 36,
) {
    private val raw = StringBuilder()
    private val emittedVisible = StringBuilder()
    private var suppressTrailer = false
    private var scanPos = 0

    fun push(delta: String): List<String> {
        if (delta.isEmpty() || suppressTrailer) return emptyList()
        raw.append(delta)

        val out = mutableListOf<String>()
        while (scanPos < raw.length) {
            val tagIdx = raw.indexOf("<", scanPos)
            if (tagIdx >= 0) {
                val tail = raw.substring(tagIdx)
                if (TRAILER_OPEN.startsWith(tail)) {
                    // Partial `<APPRAISAL_JSON>` tag still arriving — hold until resolved.
                    if (tagIdx > scanPos) {
                        val safe = raw.substring(scanPos, tagIdx)
                        scanPos = tagIdx
                        appendSafe(safe, out)
                    }
                    break
                }
                if (tail.startsWith(TRAILER_OPEN)) {
                    if (tagIdx > scanPos) {
                        val safe = raw.substring(scanPos, tagIdx)
                        appendSafe(safe, out)
                    }
                    suppressTrailer = true
                    scanPos = raw.length
                    break
                }
                val next = raw.substring(scanPos, tagIdx + 1)
                scanPos = tagIdx + 1
                appendSafe(next, out)
            } else {
                val safe = raw.substring(scanPos)
                scanPos = raw.length
                appendSafe(safe, out)
            }
        }
        return out
    }

    fun finish(): List<String> {
        val out = mutableListOf<String>()
        if (!suppressTrailer && scanPos < raw.length) {
            val rem = raw.substring(scanPos)
            val tagIdx = rem.indexOf(TRAILER_OPEN)
            val safe = if (tagIdx >= 0) rem.substring(0, tagIdx) else rem
            if (safe.isNotEmpty()) {
                emittedVisible.append(safe)
            }
            scanPos = raw.length
        }
        val tail = emittedVisible.toString().trim()
        emittedVisible.clear()
        if (tail.isNotEmpty()) {
            out.add(tail)
        }
        return out
    }

    private fun appendSafe(chunk: String, out: MutableList<String>) {
        for (ch in chunk) {
            emittedVisible.append(ch)
            val len = emittedVisible.length
            val isSentenceEnd = ch == '.' || ch == '?' || ch == '!' || ch == '\n'
            val isPauseBreak = (ch == ',' || ch == ';' || ch == ':' || ch == '—') && len >= minClauseChars
            if (isSentenceEnd && len >= 2) {
                val candidate = emittedVisible.toString().trim()
                if (candidate.isNotEmpty() && !candidate.endsWith("Mr.") && !candidate.endsWith("Dr.") && !candidate.endsWith("e.g.")) {
                    out.add(candidate)
                    emittedVisible.clear()
                }
            } else if (isPauseBreak) {
                val candidate = emittedVisible.toString().trim()
                if (candidate.isNotEmpty()) {
                    out.add(candidate)
                    emittedVisible.clear()
                }
            }
        }
    }

    companion object {
        const val TRAILER_OPEN = "<APPRAISAL_JSON>"
    }
}
