"""GPU check: FastDepthDecoder must match the stock depth decoder token-for-token, and be faster.

Run: python tests/test_fast_depth.py
"""
import sys, os, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import torch
from audio.model import CSMAudioGenerator
from audio.fast_depth import FastDepthDecoder


def main():
    g = CSMAudioGenerator("sesame/csm-1b", device="cuda")
    dd = g.model.depth_decoder
    stock = dd.generate

    # Record real (backbone hidden, codebook0, reference tokens) triples from a real generation.
    rec = []
    def spy(*a, **k):
        out = stock(*a, **k)
        rec.append((k["backbone_last_hidden_state"].clone(), k["input_ids"].clone(), out.clone()))
        return out
    dd.generate = spy
    inputs = g._build_inputs("I honestly can't believe you did that, but I guess that's why I like you.")
    with torch.inference_mode():
        g.model.generate(**inputs, output_audio=False, do_sample=False, max_new_tokens=24)
    dd.generate = stock
    dd.generation_config.do_sample = False   # stock is sampling by default; compare greedy vs greedy
    ref_greedy = [stock(input_ids=i, backbone_last_hidden_state=h) for h, i, _ in rec]
    rec = [(h, i, r) for (h, i, _), r in zip(rec, ref_greedy)]
    print(f"captured {len(rec)} frames")

    for use_graph in (False, True):
        fast = FastDepthDecoder(dd, g.model.config.hidden_size, use_graph=use_graph, temperature=None)
        exact = tok_match = total = 0
        for h, ids, ref in rec:
            got = fast(h, ids[:, 1])
            want = ref[:, 2:]
            exact += int(torch.equal(got.cpu(), want.cpu()))
            tok_match += int((got.cpu() == want.cpu()).sum()); total += want.numel()
        torch.cuda.synchronize(); t = time.time()
        for h, ids, _ in rec * 3:
            fast(h, ids[:, 1])
        torch.cuda.synchronize(); ms = (time.time() - t) / (len(rec) * 3) * 1000
        print(f"graph={use_graph}: frames identical {exact}/{len(rec)}, tokens identical {tok_match}/{total}, {ms:.1f} ms/frame")

    torch.cuda.synchronize(); t = time.time()
    for h, ids, _ in rec:
        stock(input_ids=ids, backbone_last_hidden_state=h)
    torch.cuda.synchronize(); print(f"stock: {(time.time()-t)/len(rec)*1000:.1f} ms/frame")


if __name__ == "__main__":
    main()
