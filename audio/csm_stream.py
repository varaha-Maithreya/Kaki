"""
Frame-level streaming for CSM.

CSM emits one Mimi codec frame (32 codebook ids, 80 ms of audio) per backbone step and
hands each one to `generate(streamer=...)`. Instead of waiting for the whole sentence, we
decode groups of frames as they appear and forward PCM immediately.

Mimi's decoder is causal (causal convs + causal transformer): output samples for frame i
never depend on frames after i. So decoding a window of [warm-up context + new frames] and
keeping only the samples belonging to the new frames gives the same audio as one full
decode, without any decoder state to carry between groups.
"""

import numpy as np
import torch
from transformers.generation.streamers import BaseStreamer


class StreamCancelled(Exception):
    """Raised inside generate() to abort synthesis (barge-in / disconnect)."""


class CodecStreamer(BaseStreamer):
    def __init__(
        self,
        codec_model,
        on_audio,
        eos_token_id: int,
        num_codebooks: int = 32,
        first_group_frames: int = 2,
        group_frames: int = 4,
        context_frames: int = 64,
        conv_context_frames: int = 8,
        cancel=None,
    ):
        self.codec = codec_model
        self.on_audio = on_audio
        self.eos = eos_token_id
        self.num_codebooks = num_codebooks
        self.first_group = first_group_frames
        self.group = group_frames
        self.context = context_frames            # transformer context (long-range, exact at ~48)
        self.conv_context = conv_context_frames   # conv decoder warm-up (short receptive field)
        self.cancel = cancel

        cfg = codec_model.config
        self.samples_per_frame = int(round(cfg.sampling_rate / cfg.frame_rate))
        self.device = next(codec_model.parameters()).device

        self.frames = []       # list of [num_codebooks] LongTensors
        self.decoded = 0       # frames already turned into audio
        self.finished = False
        self.total_frames = 0
        self._last_cb0 = None
        self._repeat = 0

    # --- BaseStreamer API ---
    def put(self, value):
        if self.cancel is not None and self.cancel.is_set():
            raise StreamCancelled()
        if self.finished:
            return
        # generate() first pushes the prompt ([B, L, ...]); real frames are exactly [1, num_codebooks].
        if value.ndim != 2 or value.shape[0] != 1 or value.shape[1] != self.num_codebooks:
            return
        frame = value[0]
        if int(frame[0]) == self.eos:
            # The backbone emitted end-of-audio: flush what we have and stop generating.
            self._decode_pending()
            self.finished = True
            raise StreamCancelled()
        # Degenerate loop guard: the same first-codebook id for ~0.8 s is a stuck model, not speech.
        cb0 = int(frame[0])
        self._repeat = self._repeat + 1 if cb0 == self._last_cb0 else 0
        self._last_cb0 = cb0
        if self._repeat >= 10:
            self._decode_pending()
            self.finished = True
            raise StreamCancelled()
        self.frames.append(frame)
        self.total_frames += 1
        target = self.first_group if self.decoded == 0 else self.group
        if len(self.frames) - self.decoded >= target:
            self._decode_pending()

    def end(self):
        if not self.finished:
            self._decode_pending()
            self.finished = True

    # --- internals ---
    def _decode_window(self, codes, start):
        """
        Returns (audio, first_frame). The codec's transformer needs long context but its
        convolutional decoder (the expensive part: it runs at the output sample rate) only
        needs a few frames of warm-up, so run the convs on just the tail of the window.
        """
        c = self.codec
        try:
            emb = c.upsample(c.quantizer.decode(codes))                       # [1, D, T*k]
            hid = c.decoder_transformer(emb.transpose(1, 2), return_dict=True)[0].transpose(1, 2)
            T = codes.shape[-1]
            k = hid.shape[-1] // T                                            # upsample factor per frame
            keep = min(T, self.conv_context + (len(self.frames) - self.decoded))
            audio = c.decoder(hid[..., (T - keep) * k:])
            first = start + (T - keep)
            return audio, first
        except (AttributeError, TypeError):
            out = c.decode(codes)
            audio = getattr(out, "audio_values", None)
            return (out[0] if audio is None else audio), start

    def _decode_pending(self):
        n = len(self.frames)
        if n == self.decoded:
            return
        start = max(0, self.decoded - self.context)
        codes = torch.stack(self.frames[start:n]).to(self.device)        # [T, C]
        codes = codes.transpose(0, 1).unsqueeze(0)                        # [1, C, T]
        with torch.inference_mode():
            audio, first_frame = self._decode_window(codes, start)
        audio = audio.reshape(-1).float()
        lo = (self.decoded - first_frame) * self.samples_per_frame
        hi = (n - first_frame) * self.samples_per_frame
        chunk = audio[lo:hi].clamp(-1.0, 1.0).cpu().numpy()
        self.decoded = n
        if chunk.size:
            self.on_audio((chunk * 32767.0).astype("<i2").tobytes())
