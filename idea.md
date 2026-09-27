# Jasmine 2.0: Supercharged Voice AI with CSM

**Goal: Beat Sesame CSM with local, emotional, tool-capable voice AI using CSM + LLM**

---

## 1. Why CSM + LLM?

| Feature | Sesame CSM | CSM + LLM | Our Advantage |
|---------|-----------|-----------|---------------|
| Latency | ~300ms | ~100ms | ✅ Faster |
| Voice quality | Good | Good | Same |
| Tool calling | ❌ | ✅ Native | + Function calling |
| Local device control | ❌ | ✅ Native | + Offline capable |
| Telugu support | ❌ | ✅ Native | + Bilingual |
| Flexibility | Fixed | ✅ Swap LLM anytime | + Modular |
| Open source | ❌ | ✅ | Free to customize |

**CSM + LLM is simpler, more flexible, and easier to build tool-capable voice AI.**

---

## 2. Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           JASMINE 2.0                                        │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │                      REASONING LLM                                    │   │
│  │  ┌──────────────────────────────────────────────────────────────┐   │   │
│  │  │         Qwen2.5-1.5B (or similar with function calling)      │   │   │
│  │  │     Reasoning, intent understanding, tool execution          │   │   │
│  │  └──────────────────────────────────────────────────────────────┘   │   │
│  │                                    ↓                                        │
│  │  ┌────────────────────────────────────────────────────────────────┐   │   │
│  │  │              TOOL CALLING LAYER                                │   │   │
│  │  │  ┌────────────────┐  ┌────────────────┐  ┌────────────────┐  │   │   │
│  │  │  │  Intent        │  │  Local Tools   │  │  Cloud Fallback│  │   │   │
│  │  │  │  Classifier    │  │  (device ctrl) │  │  (MiniMax 2.5) │  │   │   │
│  │  │  └────────────────┘  └────────────────┘  └────────────────┘  │   │   │
│  │  └────────────────────────────────────────────────────────────────┘   │   │
│  └──────────────────────────────────────────────────────────────────────┘   │
│                                    ↓                                        │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │                      CSM 1B AUDIO MODEL                               │   │
│  │  ┌──────────────────────────────────────────────────────────────┐   │   │
│  │  │         CSM-1B (from HuggingFace)                            │   │   │
│  │  │     Text → Audio generation (24kHz)                         │   │   │
│  │  └──────────────────────────────────────────────────────────────┘   │   │
│  │                                    ↓                                        │
│  │  ┌──────────────────────────────────────────────────────────────┐   │   │
│  │  │              FINE-TUNING LAYERS (What We Add)                │   │   │
│  │  │  ┌────────────────┐  ┌────────────────┐  ┌────────────────┐  │   │   │
│  │  │  │  Emotion      │  │  Filler       │  │  Telugu       │  │   │   │
│  │  │  │  LoRA Adapter │  │  LoRA Adapter │  │  LoRA Adapter │  │   │   │
│  │  │  │(MELD+IEMOCAP) │  │(PodcastFillers)│  │(OpenSLR SLR66)│  │   │   │
│  │  │  └────────────────┘  └────────────────┘  └────────────────┘  │   │   │
│  │  └──────────────────────────────────────────────────────────────┘   │   │
│  └──────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
├──────────────────────────────────────────────────────────────────────────────┤
│                          DECISION LAYER                                       │
│  ┌─────────────────────────────┐    ┌───────────────────────────────────┐   │
│  │      LOCAL (No Cloud)        │    │         CLOUD (MiniMax 2.5)       │   │
│  │  • Simple commands           │    │  • Complex reasoning               │   │
│  │  • Device control           │    │  • Tool execution                 │   │
│  │  • Quick responses          │    │  • Knowledge queries              │   │
│  │  • Emotional responses      │    │  • Multi-step tasks               │   │
│  └─────────────────────────────┘    └───────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Core Components

### A. CSM 1B (Audio Generation)
- **Model**: `sesame/csm-1b` (HuggingFace)
- **Architecture**: Llama backbone + Mimi audio decoder
- **Audio**: 24kHz streaming
- **What it does**: Text → Audio codes → Waveform

### B. Reasoning LLM
- **Model**: Qwen2.5-1.5B (with function calling)
- **Alternative**: Llama-3.2-1B, Phi-3.5-mini
- **What it does**: Text understanding, reasoning, tool selection

### C. Emotion Tracker (LoRA Adapter)
**Training data**: MELD + IEMOCAP

**What it learns**:
- Detect user emotion from audio (valence, arousal)
- Generate appropriate emotional response
- Match emotional latency (quick response to anger, slow to sadness)
- Non-verbal cues (breaths, sighs, voice cracks)

**Implementation**:
- LoRA rank 16-32 on CSM attention layers
- Train on emotion-labeled utterances
- Predict emotion-conditioned audio tokens

### D. Speech Fillers (Reflex Engine)
**Training data**: PodcastFillers (145h)

**What it learns**:
- "Hmm", "uhh", "let me think" during reasoning
- Context-appropriate filler types (sassy vs sympathetic)
- Low-latency filler start (<20ms from user silence)
- Barge-in handling

### E. Tool Calling Router
**Two modes**:

1. **Local (no cloud)**:
   - Simple keyword detection
   - Device control commands
   - Quick factual queries (local knowledge base)

2. **Cloud (MiniMax 2.5)**:
   - Complex reasoning
   - Multi-step tool calls
   - Web search, API calls

**Router logic**:
```
IF intent == "device_control" → execute locally
IF intent == "simple_fact"   → check local KB
IF intent == "complex"       → route to MiniMax 2.5
IF confidence < threshold     → route to MiniMax 2.5
```

### F. Telugu Support (LoRA Adapter)
**Training data**: OpenSLR SLR66 (Telugu)

**What it learns**:
- Telugu phonemes and prosody
- Tanglish code-switching
- Native Telugu generation

---

## 4. Training Plan

### Phase 1: Base Setup (Week 1-2)

- [ ] Install CSM: `pip install transformers>=4.52.1`
- [ ] Download CSM-1B: `huggingface-cli download sesame/csm-1b`
- [ ] Download Llama-3.2-1B: `huggingface-cli download meta-llama/Llama-3.2-1B`
- [ ] Set up Qwen2.5-1.5B with function calling
- [ ] Verify basic inference works
- [ ] Test CSM audio generation

### Phase 2: Emotion Training (Week 3-5)

- [ ] Download MELD dataset
- [ ] Download IEMOCAP dataset
- [ ] Extract emotion labels per utterance
- [ ] Train LoRA adapter for emotion injection on CSM
- [ ] Evaluate emotion matching quality

**Training objective**:
```
L_emotion = CrossEntropy(predicted_emotion, ground_truth)
+ MatchingLoss(generated_audio_emotion, target_emotion)
```

### Phase 3: Filler Training (Week 6-7)

- [ ] Download PodcastFillers dataset
- [ ] Train filler head during "reasoning" state
- [ ] Implement vacuum penalty
- [ ] Test low-latency filler generation

### Phase 4: Tool Calling (Week 8-9)

- [ ] Build intent classifier
- [ ] Define local command schema
- [ ] Integrate MiniMax 2.5 API
- [ ] Test routing between local/cloud

### Phase 5: Telugu Enhancement (Week 10-12)

- [ ] Download OpenSLR SLR66 (Telugu)
- [ ] MFA alignment for prosody
- [ ] Fine-tune for Tanglish code-switching
- [ ] Test EN→Telugu translation with prosody

### Phase 6: Integration & Testing (Week 13-14)

- [ ] Full pipeline integration
- [ ] Benchmark vs CSM
- [ ] Optimize latency
- [ ] Deploy

---

## 5. Hardware Requirements

| Component | VRAM | Notes |
|-----------|------|-------|
| CSM-1B | ~3GB | Audio model |
| Llama-3.2-1B / Qwen | ~3GB | Reasoning LLM |
| Inference activations | ~2GB | Runtime |
| LoRA adapters | ~500MB | Trainable |
| **Total** | **~8-9GB** | ✅ Fits RTX 5080 16GB |

---

## 6. How We Beat Sesame CSM

| Aspect | CSM | Jasmine 2.0 | Advantage |
|--------|-----|-------------|------------|
| Latency | ~300ms | ~100ms | ✅ 3x faster |
| Emotion depth | Good | MELD+IEMOCAP trained | ✅ More expressive |
| Tool calling | ❌ | Native + cloud hybrid | ✅ Functional |
| Device control | ❌ | Local execution | ✅ Fully offline capable |
| Telugu | ❌ | Native + Tanglish | ✅ Bilingual |
| Customizability | Limited | Full LoRA control | ✅ Open source |
| Cost | API only | Free base + optional cloud | ✅ No lock-in |

---

## 7. Why MiniMax 2.5?

- **Strong reasoning**: Competitive with GPT-4
- **Multilingual**: English + Telugu support
- **Tool calling**: Native function calling
- **API access**: Simple integration
- **Fallback**: Only when local model is uncertain

---

## 9. Dataset Downloads

### Emotion Training
```bash
# MELD (Multimodal EmotionLines Dataset)
# Download: https://affectivetms.s3.us-east-1.amazonaws.com/meld/MELD.tar.gz
wget https://affectivetms.s3.us-east-1.amazonaws.com/meld/MELD.tar.gz
tar -xzf MELD.tar.gz

# IEMOCAP (Interactive Emotional Dyadic Motion Capture)
# Download: https://sail.usc.edu/iemocap/iemocap_release.tar.gz
# Note: Requires registration at https://speech.ee.ic.ac.uk/
```

### Filler Training
```bash
# PodcastFillers (145h of filler words)
# Download from: https://huggingface.co/datasets/mechanicalink/podcastfillers
# Or search HuggingFace for "podcast fillers"
pip install datasets
from datasets import load_dataset
ds = load_dataset("mechanicalink/podcastfillers")
```

### Telugu Training
```bash
# OpenSLR SLR66 (Telugu speech)
# Download: https://www.openslr.org/66/
wget https://www.openslr.org/resources/66/slr66_downloader.sh
bash slr66_downloader.sh

# HuggingFace alternative
pip install datasets
ds = load_dataset("mozilla-foundation/common_voice_17_0", "te")
```

### Models
```bash
# CSM 1B
huggingface-cli download sesame/csm-1b

# Llama 3.2 1B (requires approval)
huggingface-cli download meta-llama/Llama-3.2-1B

# Qwen2.5 1.5B with function calling
huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct
```

---

## 10. Success Metrics

- [ ] Latency < 100ms (speaker switch)
- [ ] Emotion accuracy > 80% (MELD test set)
- [ ] Filler latency < 20ms
- [ ] Tool call accuracy > 90%
- [ ] Telugu prosody naturalness > 4.0 MOS
- [ ] Beat CSM on Dialog Naturalness benchmark
