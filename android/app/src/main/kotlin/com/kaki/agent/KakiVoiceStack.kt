package com.kaki.agent

import android.content.Context
import com.kaki.agent.audio.DuplexAudioEngine
import com.kaki.agent.audio.KokoroTtsEngine
import com.kaki.agent.audio.SherpaAssetProvisioner
import com.kaki.agent.cognition.AppraisalEngine
import com.kaki.agent.cognition.CognitionStore
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

/**
 * Process-wide singleton hosting the single loaded `sherpa-onnx` native stack
 * (Silero VAD v5 + Streaming Zipformer-20M INT8 + Kokoro-82M INT8) and SQLite-backed
 * expectation-vs-outcome cognitive appraisal engine.
 *
 * Shared across [MainActivity], [OverlayVoiceController], and [KakiAssistSessionService]
 * so RAM is allocated once and switching surfaces is instantaneous.
 */
object KakiVoiceStack {

    private val initMutex = Mutex()

    @Volatile
    var ready: Boolean = false
        private set

    @Volatile
    var isCustomKokoro: Boolean = false
        private set

    @Volatile
    var initError: String = ""
        private set

    lateinit var cognitionStore: CognitionStore
        private set
    lateinit var appraisalEngine: AppraisalEngine
        private set
    lateinit var audioPlayer: PcmAudioPlayer
        private set
    lateinit var kokoroTts: KokoroTtsEngine
        private set
    lateinit var duplexAudio: DuplexAudioEngine
        private set

    suspend fun ensureInitialized(context: Context): Result<Unit> = withContext(Dispatchers.IO) {
        if (ready) return@withContext Result.success(Unit)
        initMutex.withLock {
            if (ready) return@withContext Result.success(Unit)
            val appCtx = context.applicationContext
            try {
                cognitionStore = CognitionStore(appCtx)
                appraisalEngine = AppraisalEngine(cognitionStore.loadState())
                audioPlayer = PcmAudioPlayer(sampleRate = 24000)
                val paths = SherpaAssetProvisioner.ensureProvisioned(appCtx)
                isCustomKokoro = paths.isCustomKokoro
                kokoroTts = KokoroTtsEngine(paths, audioPlayer)
                duplexAudio = DuplexAudioEngine(paths)
                ready = true
                initError = ""
                Result.success(Unit)
            } catch (e: Exception) {
                initError = e.message ?: "Voice stack init failed"
                Result.failure(e)
            }
        }
    }
}
