package com.kaki.agent.audio

import android.content.Context
import java.io.File
import java.io.FileOutputStream

data class SherpaModelPaths(
    val vadModel: String,
    val pocketLmFlow: String,
    val pocketLmMain: String,
    val pocketEncoder: String,
    val pocketDecoder: String,
    val pocketTextConditioner: String,
    val pocketVocabJson: String,
    val pocketTokenScoresJson: String,
    val pocketReferenceWav: String,
    val pocketReferenceEnergeticWav: String,
    val isCustomKokoro: Boolean,
    val asrEncoder: String,
    val asrDecoder: String,
    val asrJoiner: String,
    val asrTokens: String,
)

/**
 * Extracts bundled ONNX models (`silero_vad.onnx`, FP32 `sherpa-onnx-pocket-tts-2026-01-26`
 * with a Sesame CSM-1B generated `reference.wav`, and `sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8`)
 * from APK assets into `filesDir/models/`.
 *
 * Drop-in custom voice hook: if `filesDir/models/pocket/custom_override` exists,
 * user-placed `reference.wav` / custom Pocket TTS files are preserved and loaded instead.
 */
object SherpaAssetProvisioner {

    private const val SENTINEL_NAME = ".provisioned_v8"
    private const val CUSTOM_OVERRIDE_MARKER = "custom_override"

    fun ensureProvisioned(context: Context): SherpaModelPaths {
        val root = File(context.filesDir, "models")
        val sentinel = File(root, SENTINEL_NAME)
        val legacyKokoroDir = File(root, "kokoro")
        val pocketDir = File(root, "pocket")
        val hasCustomVoice = File(pocketDir, CUSTOM_OVERRIDE_MARKER).exists()
        val vadModel = File(root, "vad/silero_vad.onnx")
        val asrDir = File(root, "asr")
        val asrEncoder = File(asrDir, "encoder.int8.onnx")
        val asrDecoder = File(asrDir, "decoder.int8.onnx")
        val asrJoiner = File(asrDir, "joiner.int8.onnx")
        val asrTokens = File(asrDir, "tokens.txt")

        val lmFlow = File(pocketDir, "lm_flow.onnx")
        val lmMain = File(pocketDir, "lm_main.onnx")
        val encoder = File(pocketDir, "encoder.onnx")
        val decoder = File(pocketDir, "decoder.onnx")
        val textConditioner = File(pocketDir, "text_conditioner.onnx")
        val vocabJson = File(pocketDir, "vocab.json")
        val tokenScoresJson = File(pocketDir, "token_scores.json")
        val referenceWav = File(pocketDir, "reference.wav")
        val referenceEnergeticWav = File(pocketDir, "reference_energetic.wav")

        val allPresent = sentinel.exists()
            && vadModel.exists()
            && asrEncoder.exists()
            && asrDecoder.exists()
            && asrJoiner.exists()
            && asrTokens.exists()
            && lmFlow.exists()
            && lmMain.exists()
            && encoder.exists()
            && decoder.exists()
            && textConditioner.exists()
            && vocabJson.exists()
            && tokenScoresJson.exists()
            && referenceWav.exists()
            && (hasCustomVoice || referenceEnergeticWav.exists())

        if (!allPresent) {
            if (legacyKokoroDir.exists()) {
                legacyKokoroDir.deleteRecursively()
            }
            if (asrDir.exists()) {
                asrDir.deleteRecursively()
            }
            if (!hasCustomVoice) {
                pocketDir.deleteRecursively()
            }
            copyAssetTree(context, "models/vad", File(root, "vad"), skipIfExists = true)
            copyAssetTree(context, "models/asr", asrDir, skipIfExists = false)
            if (!hasCustomVoice) {
                copyAssetTree(context, "models/pocket", pocketDir, skipIfExists = false)
            }
            root.mkdirs()
            sentinel.writeText("ok")
        }

        return SherpaModelPaths(
            vadModel = vadModel.absolutePath,
            pocketLmFlow = lmFlow.absolutePath,
            pocketLmMain = lmMain.absolutePath,
            pocketEncoder = encoder.absolutePath,
            pocketDecoder = decoder.absolutePath,
            pocketTextConditioner = textConditioner.absolutePath,
            pocketVocabJson = vocabJson.absolutePath,
            pocketTokenScoresJson = tokenScoresJson.absolutePath,
            pocketReferenceWav = referenceWav.absolutePath,
            pocketReferenceEnergeticWav = referenceEnergeticWav.absolutePath,
            isCustomKokoro = hasCustomVoice,
            asrEncoder = asrEncoder.absolutePath,
            asrDecoder = asrDecoder.absolutePath,
            asrJoiner = asrJoiner.absolutePath,
            asrTokens = asrTokens.absolutePath,
        )
    }

    private fun copyAssetTree(
        context: Context,
        assetPath: String,
        targetDir: File,
        skipIfExists: Boolean,
    ) {
        val am = context.assets
        val children = am.list(assetPath) ?: emptyArray()
        if (children.isEmpty()) {
            val outFile = targetDir
            if (skipIfExists && outFile.exists()) return
            outFile.parentFile?.mkdirs()
            am.open(assetPath).use { input ->
                FileOutputStream(outFile).use { output ->
                    input.copyTo(output, bufferSize = 64 * 1024)
                }
            }
            return
        }
        targetDir.mkdirs()
        for (name in children) {
            copyAssetTree(context, "$assetPath/$name", File(targetDir, name), skipIfExists)
        }
    }
}
