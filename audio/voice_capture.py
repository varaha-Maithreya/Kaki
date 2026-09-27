import sounddevice as sd
import numpy as np
import queue
import sys
import torch

class VoiceDetector:
    def __init__(self, sample_rate=16000, chunk_duration_ms=30):
        self.sample_rate = sample_rate
        self.chunk_size = int(sample_rate * chunk_duration_ms / 1000)
        self.q = queue.Queue()
        
        # Load Silero VAD model
        print("Loading VAD model...")
        self.model, utils = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False,
            onnx=False
        )
        (self.get_speech_timestamps, self.save_audio, self.read_audio, self.VADIterator, self.collect_chunks) = utils
        print("VAD model loaded.")

    def audio_callback(self, indata, frames, time, status):
        """This is called for each audio block by sounddevice."""
        if status:
            print(status, file=sys.stderr)
        # Store a copy of the audio block in the queue
        self.q.put(indata.copy())

    def listen(self, silence_threshold_seconds=1.0):
        """Listens to the mic and yields speech chunks when a pause is detected."""
        print("Listening for speech...")
        
        buffer = []
        is_speaking = False
        silence_chunks = 0
        chunks_per_second = self.sample_rate / self.chunk_size
        silence_threshold_chunks = int(silence_threshold_seconds * chunks_per_second)
        
        with sd.InputStream(samplerate=self.sample_rate, blocksize=self.chunk_size,
                            dtype='float32', channels=1, callback=self.audio_callback):
            while True:
                # Wait for next audio chunk
                chunk = self.q.get()
                
                # Convert chunk to torch tensor for VAD
                audio_tensor = torch.from_numpy(chunk.squeeze())
                
                # Get speech confidence (0.0 to 1.0)
                speech_prob = self.model(audio_tensor, self.sample_rate).item()
                
                if speech_prob > 0.5:
                    if not is_speaking:
                        print("\n[Speech Detected]")
                    is_speaking = True
                    silence_chunks = 0
                    buffer.append(chunk)
                elif is_speaking:
                    silence_chunks += 1
                    buffer.append(chunk)
                    
                    if silence_chunks > silence_threshold_chunks:
                        print("[Silence Detected - Processing Audio]")
                        is_speaking = False
                        
                        # Concatenate buffer to full audio array
                        full_audio = np.concatenate(buffer, axis=0)
                        
                        # Clear buffer
                        buffer = []
                        silence_chunks = 0
                        
                        yield full_audio
