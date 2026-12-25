"""Experiment 003: search football drills by meaning, in Arabic and English.

15 drills (the public ones from Midan's drill library) and 30 questions a coach might type, one in
Egyptian Arabic and one in English for each drill, written as problems, not as drill names.
Three ways to search, each over the drills written in English, in Arabic, or both:

  words      BM25 on the words (what a search box does without AI)
  e5-small   intfloat/multilingual-e5-small, free, runs on a laptop CPU, no account
  Gemini     gemini-embedding-2 over the API (what Midan uses today); needs GEMINI_API_KEY

Scores: hit@1 (right drill first), hit@3, and MRR (1 / rank of the right drill, averaged).
"""
import json
import math
import os
import pathlib
import re
import time
import unicodedata

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests

HERE = pathlib.Path(__file__).parent
DRILLS = json.loads((HERE / "drills.json").read_text(encoding="utf-8"))
QUERIES = json.loads((HERE / "queries.json").read_text(encoding="utf-8"))
IDS = [d["id"] for d in DRILLS]


def doc(d, lang):
    en = "\n".join([d["name"], "Trains: " + ", ".join(t[0] for t in d["trains"]), "Setup: " + d["setup"],
                    "Steps: " + " ".join(d["steps"]), "Coaching points: " + " ".join(d["points"])])
    ar = "\n".join([d["name_ar"], "يدرّب: " + "، ".join(t[1] for t in d["trains"]), "التجهيز: " + d["setup_ar"],
                    "الخطوات: " + " ".join(d["steps_ar"]), "نقاط التدريب: " + " ".join(d["points_ar"])])
    return {"en": en, "ar": ar, "both": en + "\n" + ar}[lang]


# ---------------- words: BM25 ----------------
AR_FOLD = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ة": "ه", "ى": "ي"})


def tokens(text):
    text = unicodedata.normalize("NFKC", text.lower()).translate(AR_FOLD)
    text = re.sub(r"[\u064B-\u0652\u0640]", "", text)            # Arabic diacritics and tatweel
    words = re.findall(r"[a-z]+|[\u0600-\u06FF]+", text)
    out = []
    for w in words:
        if re.match(r"[\u0600-\u06FF]", w) and len(w) > 3 and w.startswith("ال"):
            w = w[2:]                                              # drop the article "ال"
        if len(w) > 1:
            out.append(w)
    return out


def bm25(docs, queries, k1=1.5, b=0.75):
    toks = [tokens(t) for t in docs]
    avg = sum(map(len, toks)) / len(toks)
    df = {}
    for t in toks:
        for w in set(t):
            df[w] = df.get(w, 0) + 1
    scores = np.zeros((len(queries), len(docs)))
    for qi, q in enumerate(queries):
        for di, t in enumerate(toks):
            for w in set(tokens(q)):
                f = t.count(w)
                if f:
                    idf = math.log(1 + (len(docs) - df[w] + 0.5) / (df[w] + 0.5))
                    scores[qi, di] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(t) / avg))
    return scores


# ---------------- embeddings ----------------
_e5 = None


def e5(docs, queries):
    global _e5
    from sentence_transformers import SentenceTransformer
    _e5 = _e5 or SentenceTransformer("intfloat/multilingual-e5-small", device="cpu")
    D = _e5.encode(["passage: " + t for t in docs], normalize_embeddings=True)
    Q = _e5.encode(["query: " + q for q in queries], normalize_embeddings=True)
    return Q @ D.T


def gemini_embed(texts, task):
    r = requests.post("https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-2:batchEmbedContents",
                      headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]}, timeout=60,
                      json={"requests": [{"model": "models/gemini-embedding-2", "content": {"parts": [{"text": t}]},
                                          "taskType": task, "outputDimensionality": 768} for t in texts]})
    r.raise_for_status()
    v = np.array([e["values"] for e in r.json()["embeddings"]])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


_gq = None


def gemini(docs, queries):
    global _gq
    D = gemini_embed(docs, "RETRIEVAL_DOCUMENT")
    _gq = _gq if _gq is not None else gemini_embed(queries, "RETRIEVAL_QUERY")
    return _gq @ D.T


# ---------------- scoring ----------------
def score(sim):
    ranks = []
    for qi, q in enumerate(QUERIES):
        order = list(np.argsort(-sim[qi], kind="stable"))
        ranks.append(order.index(IDS.index(q["target"])) + 1 if sim[qi].max() > 0 else len(IDS))
    ranks = np.array(ranks)
    langs = np.array([q["lang"] for q in QUERIES])
    out = {}
    for name, mask in (("all", np.ones(len(ranks), bool)), ("en", langs == "en"), ("ar", langs == "ar")):
        r = ranks[mask]
        out[name] = {"hit@1": float((r == 1).mean()), "hit@3": float((r <= 3).mean()), "mrr": float((1 / r).mean())}
    return out, ranks.tolist()


def main():
    queries = [q["q"] for q in QUERIES]
    methods = {"words": bm25, "e5-small": e5}
    if os.environ.get("GEMINI_API_KEY"):
        methods["Gemini"] = gemini
    results, ranks, timing = {}, {}, {}
    for name, fn in methods.items():
        for lang in ("en", "ar", "both"):
            t = time.perf_counter()
            res, rk = score(fn([doc(d, lang) for d in DRILLS], queries))
            timing[f"{name} | {lang}"] = round(time.perf_counter() - t, 2)
            results[f"{name} | drills in {lang}"] = res
            ranks[f"{name} | {lang}"] = rk
            print(f"{name:9s} drills in {lang:4s}  " + "  ".join(
                f"{k}: hit@1 {v['hit@1']:.2f} hit@3 {v['hit@3']:.2f} mrr {v['mrr']:.2f}" for k, v in res.items()))
    (HERE / "results.json").write_text(json.dumps({"results": results, "ranks": ranks, "seconds": timing}, indent=1))
    chart(results)


def chart(results):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    fig.patch.set_facecolor("#0d1117")
    colors = {"words": "#64748b", "e5-small": "#2fbf71", "Gemini": "#8b5cf6"}
    for ax, qlang, title in ((axes[0], "en", "questions in English"), (axes[1], "ar", "questions in Arabic (Egyptian)")):
        ax.set_facecolor("#0d1117")
        langs = ["en", "ar", "both"]
        x = np.arange(len(langs))
        methods = [m for m in colors if any(k.startswith(m + " ") for k in results)]
        w = 0.8 / len(methods)
        for i, m in enumerate(methods):
            vals = [results[f"{m} | drills in {l}"][qlang]["hit@1"] * 100 for l in langs]
            bars = ax.bar(x + (i - (len(methods) - 1) / 2) * w, vals, w, color=colors[m], label=m)
            ax.bar_label(bars, fmt="%.0f", color="#e8edf2", fontsize=8)
        ax.set_xticks(x, ["drills in English", "drills in Arabic", "both"])
        ax.set_title(title, color="#e8edf2")
        ax.set_ylim(0, 125)
        ax.tick_params(colors="#9aa7b4")
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("right drill first (%)", color="#9aa7b4")
    axes[0].legend(facecolor="#0d1117", edgecolor="#30363d", labelcolor="#e8edf2", fontsize=9, loc="upper left", ncol=3)
    fig.savefig(HERE / "results.png", dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    import sys
    if "--plot" in sys.argv:
        chart(json.loads((HERE / "results.json").read_text())["results"])
    else:
        main()
