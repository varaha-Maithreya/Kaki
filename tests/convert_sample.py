import soundfile as sf
import librosa
from stt_engine import STTEngine

def main():
    print("Loading sample.mp3...")
    y, sr = librosa.load("sample.mp3", sr=24000)
    print("Saving to persona.wav...")
    sf.write("persona.wav", y, sr)
    
    print("Transcribing persona.wav...")
    stt = STTEngine("base", "cuda")
    text = stt.transcribe(y)
    print(f"Transcript: {text}")
    
    with open("persona.txt", "w", encoding="utf-8") as f:
        f.write(text.strip())
    print("Saved transcript to persona.txt")

if __name__ == "__main__":
    main()
