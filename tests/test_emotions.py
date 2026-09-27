import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import soundfile as sf
from model import Jasmine2Pipeline

def main():
    api_key = os.environ["GEMINI_API_KEY"]
    print("Initializing Jasmine Pipeline for Emotion Testing...")
    pipeline = Jasmine2Pipeline(gemini_api_key=api_key)
    
    sys_prompt = "You are Jasmine, a highly expressive, natural-sounding, and slightly sarcastic AI assistant. Keep responses brief and conversational. Speak directly like a human with strong emotions. Use expressive punctuation like '...', '!', '?', and em-dashes to convey prosody and pauses. DO NOT use asterisks for physical actions (e.g. no *sighs*)."
    history = [{"role": "system", "content": sys_prompt}]
    
    reference_audio = "persona/jasmine.wav" if os.path.exists("persona/jasmine.wav") else None
    reference_text = None
    if reference_audio and os.path.exists("persona/jasmine.txt"):
        with open("persona/jasmine.txt", "r", encoding="utf-8") as f:
            reference_text = f.read().strip()
    
    test_queries = [
        "Hey Jasmine, I just accidentally deleted the entire production database.",
        "I finally got that promotion I've been working for!",
        "Can you believe they are serving broccoli pizza in the cafeteria?"
    ]
    
    for i, query in enumerate(test_queries):
        print(f"\n--- Test {i+1} ---")
        print(f"User (Mock Audio): {query}")
        
        messages = history + [{"role": "user", "content": query}]
        
        full_response = ""
        full_audio_list = []
        
        print("Jasmine Streaming Response:")
        for chunk in pipeline.llm.chat_stream(messages):
            print(chunk, end=" ", flush=True)
            full_response += chunk + " "
            
            # Detect emotion for chunk
            emotion = pipeline._detect_emotion(chunk)
            
            # Generate audio chunk
            audio = pipeline.csm.generate(
                chunk, 
                emotion=emotion, 
                reference_audio_path=reference_audio,
                reference_text=reference_text
            )
            
            if audio is not None:
                # Convert from CUDA tensor to numpy array
                if isinstance(audio, tuple) or isinstance(audio, list):
                    audio_tensor = audio[0]
                else:
                    audio_tensor = audio
                    
                if hasattr(audio_tensor, 'cpu'):
                    audio_np = audio_tensor.detach().cpu().float().numpy()
                else:
                    audio_np = audio_tensor
                full_audio_list.append(audio_np)
                
        print() # Newline
        
        # Save output for user to listen
        if full_audio_list:
            import numpy as np
            final_audio = np.concatenate(full_audio_list, axis=-1)
            output_file = f"test_emotion_{i+1}.wav"
            sf.write(output_file, final_audio.squeeze(), 24000)
            print(f"-> Saved combined audio chunk to {output_file}")
            
if __name__ == "__main__":
    main()
