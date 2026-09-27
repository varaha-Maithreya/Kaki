import soundfile as sf
from datasets import load_dataset
import os

print("Downloading dataset...")
ds = load_dataset("hf-internal-testing/dailytalk-dummy", split="train")

# We use the first speaker's audio (speaker_id: 0)
sample = ds[0]

text = sample["text"]
audio_array = sample["audio"]["array"]
sr = sample["audio"]["sampling_rate"]

print(f"Sample text: {text}")

sf.write("persona.wav", audio_array, sr)
with open("persona.txt", "w") as f:
    f.write(text)

print("Saved persona.wav and persona.txt!")
