"""
Jasmine 2.0 - CSM + LLM Architecture

This module integrates:
- CSM-1B for audio generation
- Qwen2.5-1.5B (or Llama) for reasoning
- Tool calling layer
- LoRA adapters for emotion/fillers/Telugu
"""

import torch
import torch.nn as nn
from transformers import AutoModelForTextToWaveform, AutoProcessor, AutoConfig, AutoTokenizer, AutoModelForCausalLM
from typing import List, Dict, Optional, Any
import torchaudio
import json
import os

from core.config import get_env
from core.chunker import SentenceChunker

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None


class CSMAudioGenerator:
    """CSM 1B audio generation wrapper"""
    
    def __init__(self, model_path: str = "sesame/csm-1b", device: str = "cuda"):
        self.device = device
        print(f"Loading CSM-1B from {model_path}...")
        # Token comes from HF_TOKEN / `huggingface-cli login`; never hardcode it.
        # CSM is natively supported in transformers>=4.52, so no remote code is executed.
        hf_token = get_env("HF_TOKEN")
        self.processor = AutoProcessor.from_pretrained(model_path, token=hf_token)
        self.model = AutoModelForTextToWaveform.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            token=hf_token
        )

        self.sample_rate = 24000
        self.audio_buffer = []
        if hasattr(self.processor, "audio_config"):
            self.sample_rate = self.processor.audio_config.get("sampling_rate", 24000)
            
        self.persona_burned = False
        self.jacobi_decoupler = None
        print(f"CSM loaded! Sample rate: {self.sample_rate}Hz")
        
    def burn_persona(self, reference_audio_path: str, reference_text: str):
        """Burn the reference voice directly into the model weights to eliminate KV cache overhead"""
        if self.persona_burned:
            print("Persona already burned, skipping.")
            return
            
        from audio.voice_burner import VoiceBurner
        burner = VoiceBurner(self.model, device=self.device)
        
        # We temporarily override the processor in VoiceBurner because it loads a new one by default,
        # but we already have one. Actually VoiceBurner loads its own, which is fine, 
        # but we pass the existing model.
        kv_states = burner.extract_reference_kv(reference_audio_path, reference_text)
        burner.burn_voice(kv_states)
        
        self.persona_burned = True
        print("Persona successfully burned into model weights!")
        
    def calibrate_jacobi(self, reference_audio_path: str = None, reference_text: str = None, num_frames=500):
        """Calibrate the Jacobi RVQ decoupler to bypass the depth decoder"""
        from audio.jacobi_rvq import JacobiRVQDecoupler
        if self.jacobi_decoupler is None:
            self.jacobi_decoupler = JacobiRVQDecoupler(self.model)
            
        # Use a rich text corpus to calibrate
        calibration_text = "The quick brown fox jumps over the lazy dog. It's a beautiful day outside, the sun is shining, and the birds are singing. Here is some more text to ensure we get a wide variety of acoustic frames."
        
        self.jacobi_decoupler.calibrate(
            text=calibration_text,
            speaker_id=0,
            processor=self.processor,
            reference_audio_path=reference_audio_path,
            reference_text=reference_text,
            num_frames=num_frames
        )
        
    def apply_jacobi(self):
        """Enable O(1) parallel codebook generation (Legacy Linear)"""
        if self.jacobi_decoupler is None or self.jacobi_decoupler.W is None:
            print("Cannot apply Jacobi decoupling without calibrating first!")
            return
        self.jacobi_decoupler.apply_decoupling()
        
    def apply_jacobi_head(self, checkpoint_path: str):
        """
        Loads the trained MLP JacobiRVQHead and dynamically patches the Depth Decoder's 
        `generate` method to run in O(1) time.
        """
        import torch
        from audio.jacobi_mlp import JacobiRVQHead
        
        print(f"Loading JacobiRVQHead from {checkpoint_path}...")
        self.jacobi_head = JacobiRVQHead(hidden_dim=2048, num_residual_codebooks=31, vocab_size=2048).to(self.device)
        self.jacobi_head.load_state_dict(torch.load(checkpoint_path, map_location=self.device, weights_only=True))
        self.jacobi_head.eval()
        
        # We hook into depth_decoder.generate
        self._original_depth_generate = self.model.depth_decoder.generate
        
        def patched_generate(*args, **kwargs):
            h = kwargs.get('backbone_last_hidden_state')
            if h is None:
                return self._original_depth_generate(*args, **kwargs)
                
            cb0 = kwargs['input_ids'][:, 0:1] # [B, 1] (The Codebook 0 token that triggered this)
            h_unsqueeze = h.unsqueeze(1).to(torch.float32) # [B, 1, 2048]
            
            with torch.no_grad():
                logits = self.jacobi_head(h_unsqueeze) # [B, 1, 31, 2048]
                
            tokens = torch.argmax(logits, dim=-1) # [B, 1, 31]
            tokens = tokens.squeeze(1) # [B, 31]
            
            # The depth decoder is passed `depth_decoder_input_ids` of shape [B, 2] (placeholder + cb0).
            # It expects to return a sequence of shape [B, 33] (placeholder + cb0 + cb1..cb31).
            # Our `tokens` are [cb1..cb31] of shape [B, 31].
            # So we just concatenate the input_ids with our generated tokens.
            final_seq = torch.cat([kwargs['input_ids'], tokens], dim=1) # [B, 33]
            
            # Wrap in an object if needed, or just return the tensor
            # generation_csm handles both
            return final_seq
            
        self.model.depth_decoder.generate = patched_generate
        print("Depth Decoder successfully patched with JacobiRVQHead (O(1) inference active).")
        
    def apply_fast_depth(self, use_graph: bool = True):
        """
        Replace the depth decoder's HF `generate` (31 launch-bound steps per frame) with a
        CUDA-graphed equivalent that uses the same weights. Same greedy output, ~10x faster.
        """
        from audio.fast_depth import FastDepthDecoder

        dd = self.model.depth_decoder
        if getattr(self, "_fast_depth", None) is not None:
            return
        self._fast_depth = FastDepthDecoder(
            dd, backbone_hidden_size=self.model.config.hidden_size, use_graph=use_graph
        )
        self._stock_depth_generate = dd.generate
        fast, stock = self._fast_depth, self._stock_depth_generate

        def patched_generate(*args, **kwargs):
            ids = kwargs.get("input_ids")
            h = kwargs.get("backbone_last_hidden_state")
            if ids is None or h is None or ids.shape[0] != 1:
                return stock(*args, **kwargs)
            tokens = fast(h, ids[:, 1])                       # ids = [placeholder, codebook0]
            return torch.cat([ids, tokens.to(ids.device)], dim=1)

        dd.generate = patched_generate
        print("Depth decoder replaced with CUDA-graph FastDepthDecoder.")

    def disable_fast_depth(self):
        if getattr(self, "_fast_depth", None) is not None:
            self.model.depth_decoder.generate = self._stock_depth_generate
            self._fast_depth = None

    def generate_audio_single_shot(self, text: str):
        """
        Generates audio using the patched model.
        Returns the raw numpy audio array directly (for the DualEnginePipeline).
        """
        import numpy as np
        audio_tensor = self.generate(text)
        if audio_tensor is None:
            return np.zeros(0, dtype=np.float32)
            
        if isinstance(audio_tensor, list) or isinstance(audio_tensor, tuple):
            audio_tensor = audio_tensor[0]
            
        audio_np = audio_tensor.cpu().numpy()
        if audio_np.dtype == np.float16:
            audio_np = audio_np.astype(np.float32)
        if audio_np.ndim > 1:
            audio_np = audio_np.squeeze()
            
        return audio_np
    
    def _clean_sentences(self, text: str):
        """Normalize text for CSM and split it into sentences (CSM handles ~10s per call)."""
        import re

        # Convert em-dashes and double dashes to commas
        clean_text = text.replace('—', ', ').replace('--', ', ')
        # Remove trailing ellipses which cause gibberish, but keep internal ones for pauses!
        clean_text = re.sub(r'\.\.\.\s*$', '.', clean_text)
        clean_text = re.sub(r'…\s*$', '.', clean_text)
        # Remove anything between asterisks (like *sighs*)
        clean_text = re.sub(r'\*.*?\*', '', clean_text)
        # Delete any stray asterisks
        clean_text = clean_text.replace('*', '')
        # Replace non-pronounceable characters with a space to prevent merging
        clean_text = re.sub(r'[^a-zA-Z0-9\s.,!?\'"-]', ' ', clean_text)
        # Collapse multiple spaces
        clean_text = re.sub(r'\s+', ' ', clean_text).strip()
        # Ensure it ends cleanly to prevent hallucinated continuation
        if clean_text and not clean_text[-1] in ['.', '?', '!']:
            clean_text += '.'

        sentences = re.split(r'(?<=[.!?])\s+', clean_text)
        return [s.strip() for s in sentences if s.strip()]

    def _build_inputs(self, sentence: str, speaker: int = 0, reference_audio_path: str = None, reference_text: str = None):
        """Tokenize one sentence (plus optional reference-voice context) into model inputs."""
        import numpy as np
        import soundfile as sf

        conversation = []

        # Always anchor to the clean original reference audio,
        # rather than updating sliding_audio_np with synthetic output.
        if reference_audio_path and os.path.exists(reference_audio_path):
            if self.persona_burned:
                # Pass a tiny dummy audio to satisfy the prompt format, since voice is in the weights
                audio_array = np.zeros(1920, dtype=np.float32)  # 1 frame (1D array)
            else:
                audio_array, _ = sf.read(reference_audio_path)

            msg = {"role": str(speaker), "content": []}
            if reference_text:
                msg["content"].append({"type": "text", "text": reference_text})
            msg["content"].append({"type": "audio", "path": audio_array})
            conversation.append(msg)

        conversation.append(
            {"role": str(speaker), "content": [{"type": "text", "text": sentence}]}
        )

        inputs = self.processor.apply_chat_template(
            conversation,
            tokenize=True,
            return_dict=True,
        ).to(self.device)

        for k, v in inputs.items():
            if torch.is_tensor(v) and v.is_floating_point():
                inputs[k] = v.to(self.model.dtype)
        return inputs

    def set_persona(self, reference_audio_path: str, reference_text: str, speaker: int = 0):
        """Use this reference voice for every utterance that doesn't pass its own."""
        self.prepare_persona(reference_audio_path, reference_text, speaker)
        self._default_ref = (reference_audio_path, reference_text, speaker)

    def prepare_persona(self, reference_audio_path: str, reference_text: str, speaker: int = 0):
        """
        Prefill the reference-voice turn once and keep its backbone KV cache. Every later
        utterance only pays for its own tokens instead of re-encoding ~6 s of reference audio
        (~170 ms per sentence on a GTX 1080).
        """
        import soundfile as sf

        audio_array, _ = sf.read(reference_audio_path)
        content = ([{"type": "text", "text": reference_text}] if reference_text else []) + [
            {"type": "audio", "path": audio_array}]
        pref = self.processor.apply_chat_template(
            [{"role": str(speaker), "content": content}], tokenize=True, return_dict=True
        ).to(self.device)
        for k, v in pref.items():
            if torch.is_tensor(v) and v.is_floating_point():
                pref[k] = v.to(self.model.dtype)
        with torch.inference_mode():
            out = self.model(**pref, use_cache=True)
        self._persona = {
            "key": (reference_audio_path, reference_text, speaker),
            "cache": out.past_key_values,
            "ids": pref["input_ids"][0].clone(),
        }
        print(f"Persona prefilled ({self._persona['ids'].shape[0]} tokens cached).")

    def generate_stream(self, text: str, on_audio, cancel=None, speaker: int = 0,
                        reference_audio_path: str = None, reference_text: str = None,
                        first_group_frames: int = 2, group_frames: int = 4, temperature: float = 0.9):
        """
        Streaming synthesis: calls on_audio(int16 PCM bytes) as soon as each small group of
        codec frames exists (first audio after ~first_group_frames * 80ms of generated speech),
        instead of after the whole sentence. Blocking; run it on the GPU thread.
        """
        from audio.csm_stream import CodecStreamer, StreamCancelled

        default_ref = getattr(self, "_default_ref", None)
        if reference_audio_path is None and default_ref is not None:
            reference_audio_path, reference_text, speaker = default_ref

        for sentence in self._clean_sentences(text):
            if cancel is not None and cancel.is_set():
                return
            inputs = self._build_inputs(sentence, speaker, reference_audio_path, reference_text)
            gen_kwargs = dict(inputs)
            persona = getattr(self, "_persona", None)
            prefix_len = None
            if (persona is not None and persona["key"] == (reference_audio_path, reference_text, speaker)
                    and inputs["input_ids"].shape[1] > persona["ids"].shape[0]
                    and torch.equal(inputs["input_ids"][0, : persona["ids"].shape[0]], persona["ids"])):
                # The reference turn is already in the KV cache: feed only the new turn's tokens.
                # (CSM re-merges the *full* input_ids each call, so passing the suffix is required.)
                prefix_len = persona["ids"].shape[0]
                gen_kwargs = {
                    "input_ids": inputs["input_ids"][:, prefix_len:],
                    "attention_mask": inputs["attention_mask"],
                    "past_key_values": persona["cache"],
                }
            streamer = CodecStreamer(
                self.model.codec_model, on_audio,
                eos_token_id=self.model.config.codebook_eos_token_id,
                num_codebooks=self.model.config.num_codebooks,
                first_group_frames=first_group_frames, group_frames=group_frames,
                cancel=cancel,
            )
            # Safety cap: ~0.6 s/word + 1 s is well above natural speech, so a runaway
            # (no end-of-audio) is cut off instead of producing 40 s of babble.
            max_frames = min(500, int(12.5 * (1.0 + 0.6 * len(sentence.split()))))
            try:
                with torch.inference_mode():
                    # Sampling (temp 0.9, top-k 50) as in the reference CSM; greedy can fall
                    # into a repeated-token loop and never emit end-of-audio.
                    self.model.generate(
                        **gen_kwargs, output_audio=False, do_sample=True, temperature=temperature,
                        top_k=50, max_new_tokens=max_frames, streamer=streamer,
                    )
            except StreamCancelled:
                pass  # end-of-audio (normal) or barge-in
            finally:
                if prefix_len is not None:
                    persona["cache"].crop(prefix_len)   # drop this utterance, keep the persona
            streamer.end()
            if cancel is not None and cancel.is_set():
                return

    def generate(self, text: str, speaker: int = 0, emotion: str = None, reference_audio_path: str = None, reference_text: str = None):
        """Generate audio from text, optionally matching a reference emotion/speaker"""
        sentences = self._clean_sentences(text)

        if not sentences:
            return None

        all_audio_chunks = []
        import numpy as np
        import librosa

        for sentence in sentences:
            inputs = self._build_inputs(sentence, speaker, reference_audio_path, reference_text)

            with torch.no_grad():
                chunk_audio = self.model.generate(
                    **inputs,
                    output_audio=True,
                    do_sample=False,
                    max_new_tokens=500
                )
                
            if isinstance(chunk_audio, list) or isinstance(chunk_audio, tuple):
                chunk_audio = chunk_audio[0]
                
            # Strip silence from ends of chunk using librosa to prevent robotic seams
            audio_np = chunk_audio.cpu().numpy().astype(np.float32)
            if audio_np.ndim > 1:
                audio_np = audio_np.squeeze()
                
            trimmed_audio_np, _ = librosa.effects.trim(audio_np, top_db=15)
            
            # Add a tiny 0.05s natural pause (1200 samples at 24kHz)
            pause = np.zeros(int(self.sample_rate * 0.05), dtype=np.float32)
            trimmed_audio_np = np.concatenate([trimmed_audio_np, pause])
            
            # Convert back to tensor of shape [1, L]
            trimmed_chunk_tensor = torch.from_numpy(trimmed_audio_np).unsqueeze(0).to(self.device)
            
            all_audio_chunks.append(trimmed_chunk_tensor)
            

        
        # Concatenate along time dimension (dim=-1)
        final_audio = torch.cat(all_audio_chunks, dim=-1)
        return final_audio
    
    def save_audio(self, audio, filepath: str):
        """Save audio tensor to file"""
        import soundfile as sf
        import numpy as np
        if isinstance(audio, list):
            audio = audio[0]
        audio_np = audio.cpu().numpy()
        if audio_np.dtype == np.float16:
            audio_np = audio_np.astype(np.float32)
        if audio_np.ndim > 1:
            audio_np = audio_np.squeeze()
        sf.write(filepath, audio_np, self.sample_rate)

    def generate_audio(self, text: str, speed: float = 1.0, pitch: int = 0, emotion_conditioning: dict = None,
                       temperature: float = 0.9):
        """Used by AudioPuppeteer to generate and play immediately with dynamic params."""
        # CSM-1B doesn't support pitch/speed natively, so we just log the modulation
        import numpy as np
        print(f" [TTS] Generating chunk: '{text}' (Speed: {speed:.2f}, Pitch: {pitch})")
        if not hasattr(self, 'player'):
            from audio.voice_player import AudioPlayer
            self.player = AudioPlayer(self.sample_rate)

        def on_audio(pcm):
            # Playback starts after the first ~0.16s of speech is decoded, not after the sentence.
            self.player.play_pcm(pcm)
            self.audio_buffer.append(np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0)

        self.generate_stream(text, on_audio, temperature=temperature)

    def insert_silence(self, duration: float):
        """Insert silence for a specified duration in seconds."""
        print(f" [TTS] Inserting silence ({duration}s)")
        import numpy as np
        if not hasattr(self, 'player'):
            from audio.voice_player import AudioPlayer
            self.player = AudioPlayer(self.sample_rate)
        silence = np.zeros(int(self.sample_rate * duration), dtype=np.float32)
        self.player.play(silence)
        self.audio_buffer.append(silence)

    def play_audio_file(self, filepath: str):
        """Plays a pre-recorded paralinguistic sound (sigh, breath)."""
        import soundfile as sf
        import os
        if os.path.exists(filepath):
            print(f" [TTS] Playing paralinguistic sound: {filepath}")
            if not hasattr(self, 'player'):
                from audio.voice_player import AudioPlayer
                self.player = AudioPlayer(self.sample_rate)
            audio_data, sr = sf.read(filepath)
            self.player.play(audio_data)
            
            # Resample if needed? For now just append assuming 24k
            self.audio_buffer.append(audio_data)
        else:
            # Fallback to a small silence if file not found
            self.insert_silence(0.3)
            
    def save_buffer(self, filepath: str):
        """Saves all accumulated audio in the buffer to a single wav file."""
        import numpy as np
        import soundfile as sf
        if not self.audio_buffer:
            return
            
        full_audio = np.concatenate(self.audio_buffer)
        sf.write(filepath, full_audio, self.sample_rate)
        print(f" [TTS] Saved full audio stream to {filepath}")
        
        # Clear buffer after saving
        self.audio_buffer = []


class ReasoningLLM:
    """Reasoning LLM with function calling (Qwen/Llama)"""
    
    def __init__(
        self, 
        model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        device: str = "cuda"
    ):
        self.device = device
        print(f"Loading LLM: {model_name}...")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map=device
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        print(f"LLM loaded!")
    
    def chat(
        self, 
        messages: List[Dict], 
        tools: Optional[List[Dict]] = None
    ) -> Dict:
        """Generate response with optional tool calling"""
        if tools:
            # Use function calling
            response = self.model.chat(
                self.tokenizer,
                messages,
                tools=tools
            )
        else:
            # Regular chat
            inputs = self.tokenizer.apply_chat_template(
                messages, 
                return_tensors="pt"
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs,
                    max_new_tokens=512,
                    temperature=0.7
                )
            
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        return {"content": response}
    
    def determine_intent(self, text: str) -> Dict:
        """Classify intent: local vs cloud"""
        prompt = f"""Classify this user request:
{text}

Categories:
- execute_action: Task that requires writing and running code (e.g., system info, read files, home automation)
- simple_fact: Quick factual questions
- memory_query: Remember or recall facts about the user
- complex_reasoning: Needs multi-step reasoning
- emotional: User needs emotional support

Respond with JSON: {{"intent": "...", "confidence": 0.0-1.0}}"""
        
        messages = [{"role": "user", "content": prompt}]
        result = self.chat(messages)
        # Parse JSON from result (mocked here for base LLM)
        return {"intent": "complex_reasoning", "confidence": 0.5}

class GeminiReasoningLLM:
    """Reasoning LLM using Google Gemini API"""
    
    def __init__(self, api_key: str, model_name: str = "gemini-3.5-flash"):
        if genai is None:
            raise ImportError("Please install google-genai to use GeminiReasoningLLM")
        print(f"Loading Gemini API model: {model_name}...")
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name
        
    def chat(self, messages: List[Dict], tools: Optional[List[Dict]] = None) -> Dict:
        gemini_messages = []
        system_instruction = None
        for msg in messages:
            if msg["role"] == "system":
                system_instruction = msg["content"]
            else:
                role = "user" if msg["role"] == "user" else "model"
                gemini_messages.append(types.Content(role=role, parts=[types.Part.from_text(text=msg["content"])]))
        
        config_kwargs = {}
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction
            
        config = types.GenerateContentConfig(**config_kwargs)
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=gemini_messages,
            config=config
        )
        return {"content": response.text}

    def chat_stream(self, messages: List[Dict], tools: Optional[List[Dict]] = None):
        """Yields chunks of text as they are generated by the model."""
        gemini_messages = []
        system_instruction = None
        for msg in messages:
            if msg["role"] == "system":
                system_instruction = msg["content"]
            else:
                role = "user" if msg["role"] == "user" else "model"
                gemini_messages.append(types.Content(role=role, parts=[types.Part.from_text(text=msg["content"])]))
        
        config_kwargs = {}
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction
            
        config = types.GenerateContentConfig(**config_kwargs)
        response_stream = self.client.models.generate_content_stream(
            model=self.model_name,
            contents=gemini_messages,
            config=config
        )
        
        chunker = SentenceChunker()
        for chunk in response_stream:
            text = chunk.text
            if text:
                yield from chunker.push(text)
        yield from chunker.flush()

    def determine_intent(self, text: str) -> Dict:
        prompt = f"""Classify this user request:
{text}

Categories:
- execute_action: Task that requires writing and running code (e.g., system info, read files, home automation)
- simple_fact: Quick factual questions
- memory_query: Remember or recall facts about the user
- complex_reasoning: Needs multi-step reasoning
- emotional: User needs emotional support

Respond with JSON: {{"intent": "...", "confidence": 0.0-1.0}}"""
        
        gemini_messages = [types.Content(role="user", parts=[types.Part.from_text(text=prompt)])]
        config = types.GenerateContentConfig(response_mime_type="application/json")
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=gemini_messages,
                config=config
            )
            result = json.loads(response.text)
            if "intent" not in result:
                result["intent"] = "complex_reasoning"
            return result
        except Exception as e:
            print(f"Gemini intent routing failed: {e}")
            return {"intent": "complex_reasoning", "confidence": 0.5}


class ToolRouter:
    """Routes requests between local and cloud execution"""
    
    def __init__(self, llm: ReasoningLLM, cloud_client=None):
        self.llm = llm
        self.cloud_client = cloud_client
        self.local_tools = self._register_local_tools()
    
    def _register_local_tools(self) -> Dict:
        """Define local executable tools"""
        return {
            "device_control": {
                "description": "Control smart home devices",
                "parameters": {
                    "device": "string",
                    "action": "on|off|toggle",
                    "room": "string"
                }
            },
            "get_time": {
                "description": "Get current time",
                "parameters": {}
            },
            "get_date": {
                "description": "Get current date",
                "parameters": {}
            }
        }
    
    def route(self, user_text: str) -> Dict:
        """Route request to appropriate handler"""
        intent = self.llm.determine_intent(user_text)
        
        if intent["intent"] == "execute_action":
            return {"mode": "dynamic_skill", "handler": "dynamic_agent"}
        elif intent["intent"] == "simple_fact":
            return {"mode": "local", "handler": "knowledge_base"}
        elif intent["intent"] == "memory_query":
            return {"mode": "memory", "handler": "memory_subagent"}
        elif intent["intent"] in ["complex_reasoning", "emotional"]:
            return {"mode": "cloud", "handler": "minimax"}
        
        # Default to cloud if uncertain
        return {"mode": "cloud", "handler": "minimax"}


class Jasmine2Pipeline:
    """Main pipeline: LLM + Tool Calling + CSM Audio"""
    
    def __init__(
        self,
        csm_model: str = "sesame/csm-1b",
        llm_model: str = "Qwen/Qwen2.5-1.5B-Instruct",
        device: str = "cuda",
        gemini_api_key: str = None
    ):
        self.csm = CSMAudioGenerator(csm_model, device)
        if device == "cuda" and get_env("JASMINE_USE_JACOBI") != "1":
            self.csm.apply_fast_depth()
        if gemini_api_key:
            self.llm = GeminiReasoningLLM(api_key=gemini_api_key)
        else:
            self.llm = ReasoningLLM(llm_model, device)
        self.router = ToolRouter(self.llm)
        self.device = device
        
        try:
            from memory.memory_manager import MemoryManager
            from core.subagents import DynamicSkillAgent, MemorySubagent
            self.memory_manager = MemoryManager()
            self.dynamic_agent = DynamicSkillAgent()
            self.memory_agent = MemorySubagent(self.memory_manager)
        except ImportError as e:
            print(f"Warning: subagents not available: {e}")
            self.dynamic_agent = None
            self.memory_agent = None
    
    def chat(self, user_text: str, history: List[Dict] = [], reference_audio_path: Optional[str] = None, reference_text: Optional[str] = None) -> Dict:
        """Main chat interface"""
        # Enforce quirky and smart persona
        if not history or history[0].get("role") != "system":
            sys_prompt = "You are Jasmine, a highly expressive, natural-sounding, and slightly sarcastic AI assistant. Speak directly like a human with strong emotions. Use expressive punctuation like '...', '!', '?', and em-dashes to convey prosody and pauses. DO NOT use asterisks for physical actions (e.g. no *sighs*). You may use verbal tics like 'Um...', 'Ah!', or 'Oh...' if it makes you sound more natural."
            history = [{"role": "system", "content": sys_prompt}] + history
            
        # 1. Route to local or cloud
        route = self.router.route(user_text)
        
        # 2. Get text response
        if route["mode"] == "local":
            # Local processing
            text_response = self._handle_local(user_text)
        elif route["mode"] == "dynamic_skill" and self.dynamic_agent:
            text_response = self.dynamic_agent.execute(user_text)
        elif route["mode"] == "memory" and self.memory_agent:
            action = "store" if "remember" in user_text.lower() else "retrieve"
            text_response = self.memory_agent.execute(action, {"user_id": "default", "content": user_text})
        else:
            # Cloud processing (MiniMax or local LLM)
            messages = history + [{"role": "user", "content": user_text}]
            text_response = self.llm.chat(messages)["content"]
        
        # 3. Detect emotion (simple rule-based for now) based on the RESPONSE, not the user text
        emotion = self._detect_emotion(text_response)
        
        # 4. The voice is fixed: emotion changes delivery (tags, pauses, temperature), never the reference.
        actual_audio_path = reference_audio_path
        actual_ref_text = reference_text
        
        # 5. Generate audio
        audio = self.csm.generate(
            text=text_response,
            speaker=0,
            emotion=emotion,
            reference_audio_path=actual_audio_path,
            reference_text=actual_ref_text
        )
        
        return {
            "text": text_response,
            "audio": audio,
            "emotion": emotion,
            "route": route["mode"]
        }
    
    def chat_async(self, user_text: str, history: List[Dict] = [], reference_audio_path: Optional[str] = None, reference_text: Optional[str] = None) -> Dict:
        """Asynchronous main chat interface that streams text and audio for low latency."""
        import concurrent.futures
        import random
        import glob
        
        # Enforce quirky and smart persona
        if not history or history[0].get("role") != "system":
            sys_prompt = "You are Jasmine, a highly expressive, natural-sounding, and slightly sarcastic AI assistant. Speak directly like a human with strong emotions. Use expressive punctuation like '...', '!', '?', and em-dashes to convey prosody and pauses. DO NOT use asterisks for physical actions (e.g. no *sighs*). You may use verbal tics like 'Um...', 'Ah!', or 'Oh...' if it makes you sound more natural."
            history = [{"role": "system", "content": sys_prompt}] + history
            
        # 1. Route to local or cloud
        route = self.router.route(user_text)
        
        # 2. Play filler audio immediately to mask latency
        fillers = glob.glob("persona/fillers/*.wav")
        if fillers:
            filler = random.choice(fillers)
            self.csm.play_audio_file(filler)
        
        # Setup thread pool for chunk generation
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        
        def process_chunk(sentence, emotion):
            # The voice is fixed to the persona seed; emotion never swaps the reference.
            actual_audio_path = reference_audio_path
            actual_ref_text = reference_text

            audio = self.csm.generate(
                text=sentence,
                speaker=0,
                emotion=emotion,
                reference_audio_path=actual_audio_path,
                reference_text=actual_ref_text
            )
            
            if audio is not None:
                if not hasattr(self.csm, 'player'):
                    from audio.voice_player import AudioPlayer
                    self.csm.player = AudioPlayer(self.csm.sample_rate)
                self.csm.player.play(audio)

        full_response = ""
        emotion = None
        
        if route["mode"] == "cloud" and isinstance(self.llm, GeminiReasoningLLM):
            messages = history + [{"role": "user", "content": user_text}]
            for chunk in self.llm.chat_stream(messages):
                full_response += " " + chunk
                if not emotion:
                    emotion = self._detect_emotion(full_response)
                # Dispatch audio generation to background thread
                executor.submit(process_chunk, chunk, emotion)
        else:
            # Fallback to non-streaming if local or not Gemini
            result = self.chat(user_text, history, reference_audio_path, reference_text)
            full_response = result['text']
            emotion = result['emotion']
            if result['audio'] is not None:
                if not hasattr(self.csm, 'player'):
                    from audio.voice_player import AudioPlayer
                    self.csm.player = AudioPlayer(self.csm.sample_rate)
                self.csm.player.play(result['audio'])
                
        executor.shutdown(wait=False)
        return {
            "text": full_response.strip(),
            "emotion": emotion,
            "route": route["mode"]
        }

    def _handle_local(self, text: str) -> str:
        """Handle local-only requests"""
        text_lower = text.lower()
        
        if "time" in text_lower:
            from datetime import datetime
            return f"It's currently {datetime.now().strftime('%I:%M %p')}."
        elif "date" in text_lower:
            from datetime import datetime
            return f"Today is {datetime.now().strftime('%B %d, %Y')}."
        else:
            return "I'm handling this locally."
    
    def _detect_emotion(self, text: str, affect_state: dict = None) -> Optional[str]:
        """
        Theory of Constructed Emotion:
        Construct emotion based on simulated physical Affect (Valence/Arousal)
        and the semantic context of the response.
        """
        if not affect_state:
            return None
            
        valence = affect_state.get("valence", 0.0)
        arousal = affect_state.get("arousal", 0.0)
        
        # High arousal, Negative valence
        if arousal > 0.3 and valence < -0.3:
            return "angry"
        # High arousal, Positive valence
        elif arousal > 0.3 and valence > 0.3:
            return "excited" # or "happy"
        # Low arousal, Negative valence
        elif arousal < -0.2 and valence < -0.2:
            return "sad"
        # Low arousal, Positive valence
        elif arousal < -0.2 and valence > 0.3:
            return "happy" # calm/content
        
        # Fallback to semantic context if affect is neutral
        text_lower = text.lower()
        if any(w in text_lower for w in ["sad", "unhappy", "depressed", "upset"]):
            return "sad"
        elif any(w in text_lower for w in ["angry", "mad", "furious"]):
            return "angry"
        elif any(w in text_lower for w in ["happy", "excited", "glad"]):
            return "happy"
            
        return None


# Example usage
if __name__ == "__main__":
    # Initialize pipeline
    pipeline = Jasmine2Pipeline(
        csm_model="sesame/csm-1b",
        llm_model="Qwen/Qwen2.5-1.5B-Instruct",
        device="cuda" if torch.cuda.is_available() else "cpu"
    )
    
    # Test
    result = pipeline.chat("Hello, how are you?")
    print(f"Text: {result['text']}")
    print(f"Route: {result['route']}")
    
    # Save audio
    pipeline.csm.save_audio(result['audio'], "test_output.wav")
