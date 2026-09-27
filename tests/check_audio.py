import soundfile as sf
from stt_engine import STTEngine

def main():
    stt = STTEngine('base', 'cuda')
    for i in range(1, 4):
        file_path = f'test_emotion_{i}.wav'
        try:
            y, sr = sf.read(file_path)
            txt = stt.transcribe(y)
            print(f'Test Emotion {i}: {txt}')
        except Exception as e:
            print(f'Error reading {file_path}: {e}')

if __name__ == '__main__':
    main()
