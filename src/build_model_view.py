"""Build the picture data behind dashboard/model.html (the 3D model viewer) from one trained student.

    .venv/bin/python src/build_model_view.py --ckpt PATH/wset_student.pt --id roberta-v1 \
        --name "RoBERTa student" --tokenizer PATH/roberta-base

Every matrix is shrunk to at most 64 x 64 cells, each cell being the AVERAGE of a patch of numbers,
then rounded to one byte. These pictures cannot be turned back into the model. Static files only.
Works for BERT / RoBERTa style bodies (roberta-base, MiniLM).
"""
import argparse, base64, json
from pathlib import Path

import numpy as np
import torch

from build_distill_page import EXAMPLES, Student, bpe_steps, has_math

OUT = Path(__file__).resolve().parents[1] / "dashboard" / "data" / "model"
CELLS = 64


def shrink(m, rows=CELLS, cols=CELLS):
    """Average patches of a 2D array down to at most rows x cols, scale to -127..127, base64."""
    m = np.asarray(m, dtype=np.float64)
    r, c = min(rows, m.shape[0]), min(cols, m.shape[1])
    re = np.linspace(0, m.shape[0], r + 1).astype(int)
    ce = np.linspace(0, m.shape[1], c + 1).astype(int)
    s = np.add.reduceat(np.add.reduceat(m, re[:-1], 0), ce[:-1], 1) / np.outer(np.diff(re), np.diff(ce))
    top = float(np.percentile(np.abs(s), 99)) or 1.0        # a few outliers should not wash out the rest
    q = np.clip(np.round(s / top * 127), -127, 127).astype(np.int8)
    return dict(r=r, c=c, top=float(f"{top:.3g}"), d=base64.b64encode(q.tobytes()).decode())


def weights(model):
    e = model.encoder
    t = lambda w: w.detach().numpy()
    layers = []
    for layer in e.encoder.layer:
        a = layer.attention
        layers.append(dict(wq=shrink(t(a.self.query.weight.T)), wk=shrink(t(a.self.key.weight.T)),
                           wv=shrink(t(a.self.value.weight.T)), wo=shrink(t(a.output.dense.weight.T)),
                           w1=shrink(t(layer.intermediate.dense.weight.T)), w2=shrink(t(layer.output.dense.weight.T))))
    return dict(word=shrink(t(e.embeddings.word_embeddings.weight)), pos=shrink(t(e.embeddings.position_embeddings.weight)),
                layers=layers, ha=shrink(t(model.binary_head.weight.T)), hb=shrink(t(model.group_head.weight.T)))


SHOWN = 8       # numbers of each vector written out in the "follow a word" view


def follow(model, enc, caught, pooled, pb):
    """The real arithmetic for the "words -> numbers -> words" view, checked against the model's own results."""
    emb, ids = model.encoder.embeddings, enc["input_ids"][0]
    cut = lambda v: [round(float(x), 3) for x in v[:SHOWN]]
    start = emb.word_embeddings.padding_idx + 1 if model.encoder.config.model_type == "roberta" else 0
    with torch.no_grad():
        word = emb.word_embeddings(ids)
        pos = emb.position_embeddings(torch.arange(len(ids)) + start)
        x = emb.LayerNorm(word + pos + emb.token_type_embeddings(torch.zeros_like(ids)))
    assert np.allclose(x.numpy(), caught["x"], atol=1e-4), "embedding by hand differs from the model"

    dense = model.encoder.encoder.layer[0].intermediate.dense
    W, b = dense.weight.detach().numpy(), dense.bias.detach().numpy()
    before = caught[("a", 0)]                                  # layer 1, after attention
    sums = before @ W.T + b
    after = torch.nn.functional.gelu(torch.from_numpy(sums)).numpy()
    assert np.allclose(after, caught[("h", 0)], atol=1e-3), "feed-forward by hand differs from the model"

    n = len(model.encoder.encoder.layer)
    last = caught[("o", n - 1)]
    tokens = []
    for t in range(len(ids)):
        j = int(after[t].argmax())                             # the number that reacted most for this token
        products = before[t] * W[j]
        tokens.append(dict(word=cut(word[t].numpy()), pos=cut(pos[t].numpy()), x=cut(x[t].numpy()), position=start + t,
                           ffn=dict(neuron=j, a=cut(before[t]), w=cut(W[j]), rest=float(products[SHOWN:].sum()),
                                    bias=float(b[j]), sum=float(sums[t, j]), out=float(after[t, j])),
                           last=cut(last[t])))
    hw, hb = model.binary_head.weight.detach().numpy(), model.binary_head.bias.detach().numpy()
    top = []
    for j in np.argsort(-pb)[:6]:
        products = pooled * hw[j]
        logit = float(products.sum() + hb[j])
        assert abs(1 / (1 + np.exp(-logit)) - pb[j]) < 1e-3, "head by hand differs from the model"
        top.append(dict(j=int(j), w=cut(hw[j]), rest=float(products[SHOWN:].sum()), bias=float(hb[j]), logit=logit))
    return dict(tokens=tokens, pooled=cut(pooled), top=top)


def activations(model, tok, text, max_len, slices, merger):
    enc = tok([text], truncation=True, max_length=max_len, return_tensors="pt")
    caught, hooks = {}, []

    def catch(key):
        def hook(_module, _inp, out):
            caught[key] = (out[0] if isinstance(out, tuple) else out)[0].detach().numpy()
        return hook

    for i, layer in enumerate(model.encoder.encoder.layer):
        hooks += [layer.attention.self.register_forward_hook(catch(("z", i))),
                  layer.attention.register_forward_hook(catch(("a", i))),
                  layer.intermediate.register_forward_hook(catch(("h", i))),
                  layer.register_forward_hook(catch(("o", i)))]
    hooks.append(model.encoder.embeddings.register_forward_hook(catch("x")))
    with torch.no_grad():
        full = model.encoder(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], output_attentions=True)
        lb, lg, tokens = model(enc["input_ids"], enc["attention_mask"])
    for h in hooks:
        h.remove()
    n = len(model.encoder.encoder.layer)
    assert np.allclose(caught[("o", n - 1)], tokens[0].numpy(), atol=1e-4), "captured numbers differ from the model's output"
    T = enc["input_ids"].shape[1]
    act = lambda m: shrink(m, rows=T)                        # one row per token, columns averaged
    layers = []
    for i in range(n):
        probs = full.attentions[i][0].numpy()                # heads x T x T
        grid = np.concatenate([probs.mean(0)[None], probs])  # entry 0 is the average over heads
        layers.append(dict(z=act(caught[("z", i)]), a=act(caught[("a", i)]), h=act(caught[("h", i)]), o=act(caught[("o", i)]),
                           att=base64.b64encode(np.round(grid * 255).astype(np.uint8).tobytes()).decode()))
    ids = enc["input_ids"][0].tolist()
    pooled = tokens[0].numpy().mean(0)
    pb = torch.sigmoid(lb)[0].numpy()
    pg = np.concatenate([torch.softmax(lg[0, s:e], -1).numpy() for s, e in slices.values()])
    return dict(tokens=[tok.convert_tokens_to_string([t]).strip() or t for t in tok.convert_ids_to_tokens(ids)],
                ids=ids, x=act(caught["x"]), layers=layers, pooled=shrink(pooled[None], rows=1),
                pa=[round(float(v), 3) for v in pb], pb=[round(float(v), 3) for v in pg],
                bpe=bpe_steps(merger, text) if merger else None, follow=follow(model, enc, caught, pooled, pb))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--id", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--tokenizer")
    a = ap.parse_args()
    if not a.id.replace("-", "").replace("_", "").isalnum() or a.id == "models":
        ap.error("--id: letters, digits, - and _ only (not 'models')")

    from transformers import AutoTokenizer
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    schema = ck["schema"]
    ends = np.cumsum([len(v) for v in schema["groups"].values()]).tolist()
    slices = {q: (s, e) for q, s, e in zip(schema["groups"], [0] + ends[:-1], ends)}
    source = a.tokenizer or ck["model_name"]
    model = Student(source, len(schema["binary"]), ends[-1])
    model.load_state_dict(ck["model"])
    model.eval()
    if not has_math(model):
        raise SystemExit("this body is not BERT / RoBERTa style; the viewer cannot draw it")
    model.encoder.set_attn_implementation("eager")          # so attention maps are returned
    tok = AutoTokenizer.from_pretrained(source)

    merger = None
    if model.encoder.config.model_type == "roberta":
        from transformers import RobertaTokenizer
        merger = RobertaTokenizer.from_pretrained(source)       # this one exposes its merge list
    folder = OUT / a.id
    folder.mkdir(parents=True, exist_ok=True)
    dump = lambda path, obj: path.write_text(json.dumps(obj, separators=(",", ":")))
    for i, (title, text) in enumerate(EXAMPLES):
        dump(folder / f"note{i}.json", activations(model, tok, text, ck["max_len"], slices, merger))
    cfg = model.encoder.config
    dump(folder / "model.json", dict(
        layers=cfg.num_hidden_layers, width=cfg.hidden_size, heads=cfg.num_attention_heads, ffn=cfg.intermediate_size,
        vocab=cfg.vocab_size, positions=cfg.max_position_embeddings, nbin=len(schema["binary"]), nlevel=ends[-1],
        params=int(sum(v.numel() for v in ck["model"].values())), binary=schema["binary"],
        levelq={q: v for q, v in schema["groups"].items()},
        notes=[dict(title=t, text=x) for t, x in EXAMPLES], weights=weights(model)))

    index = OUT / "models.json"
    reg = json.loads(index.read_text()) if index.exists() else {"models": []}
    reg["models"] = [m for m in reg["models"] if m["id"] != a.id] + [dict(id=a.id, name=a.name)]
    index.write_text(json.dumps(reg, indent=1))
    size = sum(f.stat().st_size for f in folder.iterdir())
    print("wrote", folder, f"{size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
