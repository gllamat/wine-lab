"""Build the data behind dashboard/distill.html from one trained student checkpoint.

Run it once per model; each run adds (or replaces) that model in dashboard/data/distill/models.json,
so a smaller or better student can be added later without touching the page.

    .venv/bin/python src/build_distill_page.py --ckpt PATH/wset_student.pt --id roberta-v1 \
        --name "RoBERTa student" --pack PATH/wset_distill_pack.parquet --tokenizer PATH/roberta-base

Only numbers and our own example notes are written: no review text, no weights.
Without --pack the model is added without scores. Add --default to show this model first.
"""
import argparse, json, os
from pathlib import Path

import numpy as np
import pandas as pd
import torch, torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

OUT = Path(__file__).resolve().parents[1] / "dashboard" / "data" / "distill"
SEED, VAL_FRAC, TEST_FRAC, MIN_POS = 42, 0.10, 0.10, 5      # same split as the training notebook

# Written for this page. None of them is a critic's review.
EXAMPLES = [
    ("A firm red", "Ripe black cherry, vanilla and cedar. Full-bodied with firm tannins and a long finish."),
    ("A lean white", "Crisp and lean, with lemon zest, green apple and a flinty edge. Light-bodied, bracing acidity, short finish."),
    ("A sweet wine", "Luscious and honeyed, offering dried apricot, marmalade and ginger. Very sweet but balanced."),
    ("A 'no oak' trap", "No oak here: just fresh peach and white flowers, with no vanilla or toast at all."),
    ("Very little to go on", "A pleasant wine. Easy to drink with friends."),
    ("An old red", "Fading plum and dried fig, with leather, tobacco and forest floor. Soft, resolved tannins."),
]


class Student(nn.Module):                                   # same layout as the notebook
    def __init__(self, source, n_binary, n_group):
        super().__init__()
        self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(source))
        h = self.encoder.config.hidden_size
        self.binary_head = nn.Linear(h, n_binary)
        self.group_head = nn.Linear(h, n_group)

    def forward(self, ids, mask):
        tokens = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1).to(tokens.dtype)
        note = (tokens * m).sum(1) / m.sum(1).clamp(min=1)
        return self.binary_head(note), self.group_head(note), tokens


def r(x, n=4):
    return [round(float(v), n) for v in x]


def score(pb, pg, tb, tg, slices, kinds):
    from sklearn.metrics import roc_auc_score
    y = tb >= 0.5
    aucs = [roc_auc_score(y[:, j], pb[:, j]) for j in range(y.shape[1])
            if y[:, j].sum() >= MIN_POS and (~y[:, j]).sum() >= MIN_POS]
    exact, within = [], []
    for (q, (s, e)) in slices.items():
        t, p = tg[:, s:e].argmax(1), pg[:, s:e].argmax(1)
        exact.append((t == p).mean())
        if kinds[q] == "score":
            within.append((np.abs(t - p) <= 1).mean())
    return dict(auc=round(float(np.mean(aucs)), 4), questions=len(aucs), notes=int(len(tb)),
                exact=round(float(np.mean(exact)), 4), within_one=round(float(np.mean(within)), 4))


def evaluate(model, tok, max_len, pack, schema, slices):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge
    df = pd.read_parquet(pack)
    rng = np.random.RandomState(SEED)
    key = df.winery.fillna(df.id)
    wineries = key.unique()
    rng.shuffle(wineries)
    nv, nt = int(VAL_FRAC * len(wineries)), int(TEST_FRAC * len(wineries))
    val, test = set(wineries[:nv]), set(wineries[nv:nv + nt])
    part = {"val": df[key.isin(val)], "test": df[key.isin(test)], "train": df[~key.isin(val | test)]}
    truth = lambda d: (d[["b::" + q for q in schema["binary"]]].to_numpy(float),
                       np.hstack([np.vstack(d["g::" + q]) for q in schema["groups"]]))
    # word-counting baseline, as in the notebook
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)
    xtr = tfidf.fit_transform(part["train"].description)
    tb, tg = truth(part["train"])
    ridge = Ridge(alpha=1.0).fit(xtr, np.hstack([tb, tg]))
    student, baseline = {}, {}
    for name in ("val", "test"):
        d = part[name]
        tb, tg = truth(d)
        pred = ridge.predict(tfidf.transform(d.description))
        baseline[name] = score(pred[:, :tb.shape[1]], pred[:, tb.shape[1]:], tb, tg, slices, schema["kind"])
        pb, pg = [], []
        for i in range(0, len(d), 32):
            e = tok(list(d.description.iloc[i:i + 32]), padding="max_length", truncation=True, max_length=max_len, return_tensors="pt")
            with torch.no_grad():
                lb, lg, _ = model(e["input_ids"], e["attention_mask"])
            pb.append(torch.sigmoid(lb).numpy())
            pg.append(lg.numpy())
        student[name] = score(np.vstack(pb), np.vstack(pg), tb, tg, slices, schema["kind"])
        print(name, "student", student[name], "\n", name, "baseline", baseline[name], flush=True)
    return student, baseline


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--id", required=True, help="short file-safe name, e.g. minilm-v1")
    ap.add_argument("--name", required=True)
    ap.add_argument("--tokenizer", help="folder (or HF name) with config and tokenizer; default: the name stored in the checkpoint")
    ap.add_argument("--pack", help="wset_distill_pack.parquet, to measure scores")
    ap.add_argument("--note", default="", help="one line shown under the model's name")
    ap.add_argument("--default", action="store_true")
    a = ap.parse_args()
    if not a.id.replace("-", "").replace("_", "").isalnum() or a.id == "models":
        ap.error("--id: letters, digits, - and _ only (not 'models')")

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    schema = ck["schema"]
    groups = schema["groups"]
    ends = np.cumsum([len(v) for v in groups.values()]).tolist()
    slices = {q: (s, e) for q, s, e in zip(groups, [0] + ends[:-1], ends)}
    source = a.tokenizer or ck["model_name"]
    model = Student(source, len(schema["binary"]), ends[-1])
    model.load_state_dict(ck["model"])
    model.eval()
    tok = AutoTokenizer.from_pretrained(source)

    thresholds = np.asarray(ck["thresholds"], float)
    weights, bias = model.binary_head.weight.detach(), model.binary_head.bias.detach()
    examples = []
    for title, text in EXAMPLES:
        e = tok([text], truncation=True, max_length=ck["max_len"], return_tensors="pt")
        with torch.no_grad():
            lb, lg, hidden = model(e["input_ids"], e["attention_mask"])
        pb = torch.sigmoid(lb)[0].numpy()
        ids = e["input_ids"][0].tolist()
        # pooling is a plain average and the head is linear, so each token's share of a logit is exact
        share = (hidden[0] @ weights.T) / len(ids)                              # tokens x questions
        assert torch.allclose(share.sum(0) + bias, lb[0], atol=1e-3)
        shown = [j for j in range(len(pb)) if pb[j] >= 0.10]
        examples.append(dict(
            title=title, text=text,
            tokens=[dict(id=i, s=tok.convert_tokens_to_string([t]) or t, special=i in tok.all_special_ids)
                    for i, t in zip(ids, tok.convert_ids_to_tokens(ids))],
            binary=r(pb),
            levels={q: r(torch.softmax(lg[0, s:e_], -1)) for q, (s, e_) in slices.items()},
            shares={str(j): r(share[:, j], 3) for j in shown},
        ))

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.id}.json").write_text(json.dumps(dict(
        binary=schema["binary"], thresholds=r(thresholds), groups=groups, examples=examples), separators=(",", ":")))

    index = OUT / "models.json"
    reg = json.loads(index.read_text()) if index.exists() else {"default": None, "models": []}
    params = sum(v.numel() for v in ck["model"].values())
    cfg = model.encoder.config
    entry = dict(id=a.id, name=a.name, note=a.note, base=ck["model_name"], params=int(params),
                 file_mb=round(os.path.getsize(a.ckpt) / 1e6), int8_mb_estimate=round(params / 1e6),
                 layers=cfg.num_hidden_layers, width=cfg.hidden_size, heads=cfg.num_attention_heads,
                 vocab=cfg.vocab_size, max_len=ck["max_len"], n_binary=len(schema["binary"]),
                 n_level_questions=len(groups), n_level_outputs=ends[-1], scores=None, baseline=None)
    if a.pack:
        entry["scores"], entry["baseline"] = evaluate(model, tok, ck["max_len"], a.pack, schema, slices)
    reg["models"] = [m for m in reg["models"] if m["id"] != a.id] + [entry]
    if a.default or not reg["default"]:
        reg["default"] = a.id
    index.write_text(json.dumps(reg, indent=1))
    print("wrote", index, "and", f"{a.id}.json")


if __name__ == "__main__":
    main()
