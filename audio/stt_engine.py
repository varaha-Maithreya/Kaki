from faster_whisper import WhisperModel
import numpy as np

class STTEngine:
    def __init__(self, model_size="base", device="cuda"):
        print(f"Loading Whisper model ({model_size}) on {device}...")
        self.model = WhisperModel(model_size, device=device, compute_type="float32")
        print("Whisper model loaded.")

    def transcribe(self, audio_array: np.ndarray, sample_rate: int = 16000) -> str:
        """Transcribe an audio array directly in memory."""
        # Faster-whisper expects float32 array normalized between -1.0 and 1.0
        audio_array = audio_array.flatten()
        
        # We can pass the numpy array directly
        segments, info = self.model.transcribe(audio_array, beam_size=5)
        
        text = " ".join([segment.text for segment in segments])
        return text.strip()
