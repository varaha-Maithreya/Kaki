import yaml
import json
import os
from openai import OpenAI
from tqdm import tqdm

INPUT_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "datasets.yaml.txt")
OUTPUT_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "processed_dialogue_llm.jsonl")

# Configuration for local inference (MiniMax 2.5 via vLLM/Ollama)
# If using Ollama, change base_url to "http://localhost:11434/v1"
# Configuration for local inference
# Set USE_VLLM to False if you are using LM Studio (easier on Windows)
USE_VLLM = False 

if USE_VLLM:
    # vLLM Configuration (Port 8000)
    BASE_URL = "http://localhost:8000/v1"
    API_KEY = "EMPTY"
    MODEL_NAME = "lukealonso/MiniMax-M2.5-NVFP4" 
else:
    # LM Studio Configuration (Port 1234)
    # Ensure you start the Local Server in LM Studio
    BASE_URL = "http://localhost:1234/v1"
    API_KEY = "lm-studio"
    MODEL_NAME = "local-model"

CLIENT = OpenAI(
    base_url=BASE_URL, 
    api_key=API_KEY
)
def format_with_llm(dialogue_block):
    prompt = f"""You are a data processing agent for the Kaki AI project. 
    Convert the following raw dialogue data into a clean script format.
    
    Rules:
    1. Output ONLY the formatted dialogue lines. No intro/outro.
    2. Format each line exactly as: <Speaker|Emotion>: Text
    3. Remove any stage directions (text in parentheses) from the utterance.
    4. Fix obvious typos if any.

    Raw Data:
    {dialogue_block}
    """
    
    try:
        response = CLIENT.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1, # Low temperature for deterministic formatting
            max_tokens=2048
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"LLM Error: {e}")
        return None

def process_dataset():
    print(f"Reading from {INPUT_FILE}...")
    
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        # The file has a .txt extension but contains YAML content
        try:
            data = yaml.safe_load(f)
        except yaml.YAMLError as e:
            print(f"Error parsing YAML: {e}")
            return

    conversations = []
    
    # Iterate through datasets (e.g., 'dev', 'test', 'train')
    for split_name, dialogues in data.items():
        print(f"Processing split: {split_name}...")
        
        # Group utterances by Dialogue_ID to reconstruct the flow
        grouped_dialogues = {}
        
        for key, entry in dialogues.items():
            dia_id = entry.get('Dialogue_ID')
            if dia_id not in grouped_dialogues:
                grouped_dialogues[dia_id] = []
            
            grouped_dialogues[dia_id].append(entry)

        # Sort and format
        print(f"Sending {len(grouped_dialogues)} dialogues to {MODEL_NAME} for processing...")
        
        for dia_id, entries in tqdm(grouped_dialogues.items(), desc=f"Processing {split_name}"):
            # Sort by SrNo or Utterance_ID to ensure chronological order
            entries.sort(key=lambda x: int(x.get('SrNo', 0)))
            
            # Prepare raw block for LLM
            raw_lines = []
            for entry in entries:
                speaker = entry.get('Speaker', 'Unknown')
                text = entry.get('Utterance', '')
                emotion = entry.get('Emotion', 'neutral')
                raw_lines.append(f"Speaker: {speaker}, Emotion: {emotion}, Text: {text}")
            
            raw_block = "\n".join(raw_lines)
            
            # Use LLM to clean and format
            formatted_text = format_with_llm(raw_block)
            
            if formatted_text:
                conversations.append({
                    "dialogue_id": dia_id, 
                    "split": split_name, 
                    "text": formatted_text,
                    "model_processed": True
                })

    # Save to JSONL
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        for conv in conversations:
            f.write(json.dumps(conv) + '\n')
            
    print(f"Successfully processed {len(conversations)} dialogues into {OUTPUT_FILE}")

if __name__ == "__main__":
    # Ensure directory exists
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    process_dataset()