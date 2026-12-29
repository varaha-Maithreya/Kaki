package com.kaki.agent.audio

import android.content.Context
import java.io.File
import java.io.FileOutputStream

data class SherpaModelPaths(
    val vadModel: String,
    val kokoroModel: String,
    val kokoroVoices: String,
    val kokoroTokens: String,
    val kokoroDataDir: String,
    val isCustomKokoro: Boolean,
    val asrEncoder: String,
    val asrDecoder: String,
    val asrJoiner: String,
    val asrTokens: String,
)

/**
 * Extracts bundled INT8 ONNX models (`silero_vad.onnx`, `kokoro-int8-en-v0_19`,
 * and `streaming-zipformer-en-20M`) from APK assets into `filesDir/models/` once.
 *
 * Drop-in fine-tune hook: if `filesDir/models/kokoro/custom_override` exists,
 * user-placed `model.onnx` / `model.int8.onnx` and `voices.bin` (e.g. from your
 * GTX 1080 Sesame-distilled Kokoro training run) are preserved and loaded instead.
 */
object SherpaAssetProvisioner {

    private const val SENTINEL_NAME = ".provisioned_v2"
    private const val CUSTOM_OVERRIDE_MARKER = "custom_override"

    fun ensureProvisioned(context: Context): SherpaModelPaths {
        val root = File(context.filesDir, "models")
        val sentinel = File(root, SENTINEL_NAME)
        val kokoroDir = File(root, "kokoro")
        val hasCustomKokoro = File(kokoroDir, CUSTOM_OVERRIDE_MARKER).exists()
        val vadModel = File(root, "vad/silero_vad.onnx")
        val asrDir = File(root, "asr")
        val asrTokens = File(asrDir, "tokens.txt")
        val espeakEnDict = File(kokoroDir, "espeak-ng-data/en_dict")

        val allPresent = sentinel.exists()
            && vadModel.exists()
            && asrTokens.exists()
            && File(kokoroDir, "voices.bin").exists()
            && File(kokoroDir, "tokens.txt").exists()
            && espeakEnDict.exists()
            && (File(kokoroDir, "model.int8.onnx").exists() || File(kokoroDir, "model.onnx").exists())

        if (!allPresent) {
            copyAssetTree(context, "models/vad", File(root, "vad"), skipIfExists = false)
            copyAssetTree(context, "models/asr", asrDir, skipIfExists = false)
            if (!hasCustomKokoro) {
                copyAssetTree(context, "models/kokoro", kokoroDir, skipIfExists = false)
            }
            root.mkdirs()
            sentinel.writeText("ok")
        }

        val encoder = findFile(asrDir, "encoder", ".onnx")
        val decoder = findFile(asrDir, "decoder", ".onnx")
        val joiner = findFile(asrDir, "joiner", ".onnx")

        val customModel = listOf(
            File(kokoroDir, "model.int8.onnx"),
            File(kokoroDir, "model.onnx"),
        ).firstOrNull { it.exists() } ?: error("Kokoro ONNX model missing in ${kokoroDir.absolutePath}")

        return SherpaModelPaths(
            vadModel = vadModel.absolutePath,
            kokoroModel = customModel.absolutePath,
            kokoroVoices = File(kokoroDir, "voices.bin").absolutePath,
            kokoroTokens = File(kokoroDir, "tokens.txt").absolutePath,
            kokoroDataDir = File(kokoroDir, "espeak-ng-data").absolutePath,
            isCustomKokoro = hasCustomKokoro,
            asrEncoder = encoder.absolutePath,
            asrDecoder = decoder.absolutePath,
            asrJoiner = joiner.absolutePath,
            asrTokens = asrTokens.absolutePath,
        )
    }

    private fun findFile(dir: File, prefix: String, suffix: String): File {
        val match = dir.listFiles()?.firstOrNull {
            it.isFile && it.name.startsWith(prefix) && it.name.endsWith(suffix)
        }
        return match ?: error("Missing model file matching $prefix*$suffix in ${dir.absolutePath}")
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
