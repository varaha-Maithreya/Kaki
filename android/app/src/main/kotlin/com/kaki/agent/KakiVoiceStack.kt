package com.kaki.agent

import android.content.Context
import android.util.Log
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
 * (Silero VAD v5 + Streaming Zipformer-20M INT8 + Kokoro-82M INT8 with built-in espeak-ng)
 * and SQLite-backed expectation-vs-outcome cognitive appraisal engine.
 */
object KakiVoiceStack {

    private const val TAG = "KakiVoiceStack"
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

    @Volatile
    var vadModelPath: String = ""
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
            var phase = "Cognition"
            try {
                cognitionStore = CognitionStore(appCtx)
                appraisalEngine = AppraisalEngine(cognitionStore.loadState())
                audioPlayer = PcmAudioPlayer(sampleRate = 24000)

                phase = "Provision"
                Log.i(TAG, "[$phase] ensuring bundled ONNX assets...")
                val paths = SherpaAssetProvisioner.ensureProvisioned(appCtx)
                vadModelPath = paths.vadModel
                isCustomKokoro = paths.isCustomKokoro

                phase = "PocketTTS"
                Log.i(TAG, "[$phase] loading ${paths.pocketLmMain} (ref=${paths.pocketReferenceWav})")
                kokoroTts = KokoroTtsEngine(paths, audioPlayer)
                Log.i(TAG, "[$phase] ready sr=${kokoroTts.sampleRate} custom=$isCustomKokoro")

                phase = "VAD/ASR"
                Log.i(TAG, "[$phase] loading Silero VAD + Parakeet-TDT-110M-EN INT8...")
                duplexAudio = DuplexAudioEngine(paths)
                Log.i(TAG, "[$phase] ready")

                ready = true
                initError = ""
                Result.success(Unit)
            } catch (e: Throwable) {
                val msg = "[$phase] ${e.message ?: e::class.java.simpleName}"
                Log.e(TAG, "Init failed: $msg", e)
                initError = msg
                Result.failure(RuntimeException(msg, e))
            }
        }
    }
}
