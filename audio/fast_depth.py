"""
CUDA-graphed CSM depth decoder.

Per audio frame CSM's depth decoder predicts codebooks 1..31 from the backbone's last hidden
state and codebook 0. Stock `generate()` does this with 31 tiny sequential steps, each paying
Python + kernel-launch overhead: ~170 ms/frame on a GTX 1080 against an 80 ms realtime budget,
even though the math is only ~100M parameters.

The computation is completely static (fixed 32 positions, fixed shapes, greedy argmax), so the
whole 31-step loop is captured once as a single CUDA graph and replayed per frame. Uses the
model's own weights, so output is the same as the reference decoder (checked in tests/).
"""

import torch
import torch.nn.functional as F


def _rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


class FastDepthDecoder:
    def __init__(self, depth_lm, backbone_hidden_size: int, use_graph: bool = True,
                 temperature: float = 0.9, top_k: int = 50):
        m = depth_lm.model
        cfg = depth_lm.config
        self.m = m
        self.head_w = depth_lm.codebooks_head.weight          # [31, hidden, vocab]
        self.vocab = cfg.vocab_size
        self.n_cb = cfg.num_codebooks                          # 32
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
        self.n_layers = cfg.num_hidden_layers
        self.scale = self.head_dim ** -0.5
        self.temperature = temperature      # None / 0 => greedy
        self.top_k = top_k

        p = next(m.parameters())
        self.device, self.dtype = p.device, p.dtype

        with torch.no_grad():
            pos = torch.arange(self.n_cb + 1, device=self.device)[None]
            dummy = torch.zeros(1, self.n_cb + 1, cfg.hidden_size, device=self.device, dtype=self.dtype)
            cos, sin = m.rotary_emb(dummy, pos)                # [1, T, hd]
        self.cos, self.sin = cos[0].to(self.dtype), sin[0].to(self.dtype)

        T = self.n_cb + 1
        # kv_cache[layer, 0=k / 1=v, batch=1, kv_head, position, head_dim]
        self.kv_cache = torch.zeros(self.n_layers, 2, 1, self.n_kv, T, self.head_dim, device=self.device, dtype=self.dtype)
        self._fuse_weights()

        # Static I/O buffers for graph replay
        self.in_h = torch.zeros(1, backbone_hidden_size, device=self.device, dtype=self.dtype)
        self.in_cb0 = torch.zeros(1, device=self.device, dtype=torch.long)
        self.out = torch.zeros(1, self.n_cb - 1, device=self.device, dtype=torch.long)

        self.graph = None
        self._warm_and_capture(use_graph)

    # ---- fused weights: fewer, bigger kernels (launch overhead dominates this tiny model) ----
    def _fuse_weights(self):
        self.fused = []
        for layer in self.m.layers:
            a, mlp = layer.self_attn, layer.mlp
            wq = a.q_proj.weight.detach() * self.scale   # fold 1/sqrt(d) into q (RoPE is linear)
            qkv = torch.cat([wq, a.k_proj.weight.detach(), a.v_proj.weight.detach()], dim=0).contiguous()
            gate_up = torch.cat([mlp.gate_proj.weight.detach(), mlp.up_proj.weight.detach()], dim=0).contiguous()
            self.fused.append((
                layer.input_layernorm.weight.detach(), layer.input_layernorm.variance_epsilon, qkv,
                a.o_proj.weight.detach(),
                layer.post_attention_layernorm.weight.detach(), layer.post_attention_layernorm.variance_epsilon,
                gate_up, mlp.down_proj.weight.detach(),
            ))

    @staticmethod
    def _rms(x, w, eps):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * w

    # ---- transformer pieces (operate on the static caches) ----
    def _layers(self, x, start):
        """Run all layers on x [1, n, hidden] occupying positions [start, start+n)."""
        n = x.shape[1]
        end = start + n
        H, KV, D = self.n_heads, self.n_kv, self.head_dim
        cos = self.cos[start:end][None, None]                  # [1,1,n,hd]
        sin = self.sin[start:end][None, None]
        for li, (ln1, e1, qkv_w, o_w, ln2, e2, gu_w, down_w) in enumerate(self.fused):
            r = x
            h = self._rms(x, ln1, e1)
            qkv = F.linear(h, qkv_w)                            # [1, n, (H+2KV)*D]
            qk = qkv[..., : (H + KV) * D].reshape(1, n, H + KV, D).transpose(1, 2)   # q heads then k heads
            v = qkv[..., (H + KV) * D:].reshape(1, n, KV, D).transpose(1, 2)
            qk = qk * cos + _rotate_half(qk) * sin              # RoPE for q and k in one shot
            q, k = qk[:, :H], qk[:, H:]
            self.kv_cache[li, :, :, :, start:end] = torch.stack((k, v))
            keys = self.kv_cache[li, 0, :, :, :end]             # [1, KV, end, D]
            vals = self.kv_cache[li, 1, :, :, :end]
            if n == 1:      # grouped-query attention without materializing repeated K/V
                qg = q.reshape(1, KV, H // KV, D)
                w = torch.softmax((qg @ keys.transpose(-1, -2)).float(), dim=-1).to(x.dtype)
                o = (w @ vals).reshape(1, 1, H * D)
            else:           # 2-token prefill: causal inside the block
                mask = torch.ones(n, end, device=x.device, dtype=torch.bool).tril(diagonal=end - n)
                o = F.scaled_dot_product_attention(
                    q, keys, vals, attn_mask=mask, scale=1.0, enable_gqa=True   # scale already in q
                ).transpose(1, 2).reshape(1, n, H * D)
            x = r + F.linear(o, o_w)
            r = x
            gu = F.linear(self._rms(x, ln2, e2), gu_w)
            inter = gu.shape[-1] // 2
            x = r + F.linear(F.silu(gu[..., :inter]) * gu[..., inter:], down_w)
        return self.m.norm(x)

    def _pick(self, hidden_last, k):
        """Next token for codebook k+1. Sampling uses the exponential-race trick, which (unlike
        torch.multinomial's host-side paths) is safe to capture in a CUDA graph."""
        logits = hidden_last @ self.head_w[k]                  # [1, vocab]
        if not self.temperature:
            return logits.argmax(-1)
        logits = logits.float() / self.temperature
        if self.top_k:
            kth = logits.topk(self.top_k, dim=-1).values[..., -1:]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        probs = logits.softmax(-1)
        return (probs / torch.empty_like(probs).exponential_(1)).argmax(-1)

    def _run(self):
        m = self.m
        # Prefill positions 0 (backbone hidden) and 1 (codebook 0)
        emb0 = m.embed_tokens(self.in_cb0)[:, None, :]         # offset 0
        x = torch.cat([self.in_h[:, None, :], emb0], dim=1)
        x = m.inputs_embeds_projector(x)
        hid = self._layers(x, 0)
        tok = self._pick(hid[:, -1], 0)                        # codebook 1
        self.out[:, 0] = tok
        for k in range(1, self.n_cb - 1):                      # codebooks 2..31
            e = m.embed_tokens(tok + k * self.vocab)[:, None, :]
            hid = self._layers(m.inputs_embeds_projector(e), k + 1)
            tok = self._pick(hid[:, -1], k)
            self.out[:, k] = tok

    def _warm_and_capture(self, use_graph):
        with torch.inference_mode():
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    self._run()
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            if use_graph:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    self._run()
                self.graph = g

    @torch.inference_mode()
    def __call__(self, backbone_h, cb0):
        """backbone_h: [1, backbone_hidden]; cb0: [1] -> codebooks 1..31 as [1, 31]."""
        self.in_h.copy_(backbone_h.to(self.dtype))
        self.in_cb0.copy_(cb0.reshape(-1))
        if self.graph is not None:
            self.graph.replay()
        else:
            self._run()
        return self.out.clone()
