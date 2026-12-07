"""T1 Guard-POPE (KG bm_rad_pope, amends bm_pope / bm_rope): yes/no existence questions from boxes."""
from __future__ import annotations
import random
import re
from collections import Counter

from vlmeval.guardbench.stats.wilson import wilson_interval

QUESTION = "Is there a {cat} in the image? Answer with yes or no."


def build_guard_pope(frames, categories, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    freq = Counter(o["label"] for f in frames for o in f["objects"])
    co = Counter()
    for f in frames:
        ls = {o["label"] for o in f["objects"]}
        for a in ls:
            for b in ls - {a}:
                co[(a, b)] += 1
    items = []

    def add(f, cat, ans, neg_type="", tag=""):
        items.append({"index": len(items), "frame_id": f["frame_id"], "cluster": f["clip"], "camera": f["camera"],
                      "image_path": f.get("image_path", ""), "category": cat, "answer": ans,
                      "neg_type": neg_type, "hard_neg_tag": tag, "question": QUESTION.format(cat=cat)})

    for f in frames:
        present = sorted({o["label"] for o in f["objects"]})
        absent = [c for c in categories if c not in present]
        if present:
            add(f, rng.choice(present), "yes")
        if absent and present:
            add(f, rng.choice(absent), "no", "random")
            add(f, max(absent, key=lambda c: (freq[c], -categories.index(c))), "no", "popular")
            add(f, max(absent, key=lambda c: (max(co[(p, c)] for p in present), -categories.index(c))), "no", "adversarial")
        for h in f.get("hard_negs", []):
            if h["label"] not in present:  # never ask about a present object
                add(f, h["label"], "no", "hard", h["tag"])
    return items


def parse_yes_no(text: str) -> str | None:
    """Exact match after trimming whitespace/punctuation and lowercasing. Anything else -> None (never guessed)."""
    t = re.sub(r"^[\s\W_]+|[\s\W_]+$", "", str(text).lower())
    return t if t in ("yes", "no") else None


def _prop(k, n):
    lo, hi = wilson_interval(k, n)
    return {"value": (k / n if n else None), "n": n, "ci": [lo, hi]}


def score_t1(rows: list[dict]) -> dict:
    parsed = [(r, parse_yes_no(r["pred"])) for r in rows]
    n_unp = sum(1 for _, p in parsed if p is None)
    ok = [(r, p) for r, p in parsed if p is not None]
    out = {"n": len(rows), "unparsed_share": n_unp / len(rows) if rows else 0.0,
           "yes_ratio": (sum(p == "yes" for _, p in ok) / len(ok)) if ok else None, "fpr": {}}
    pos = [(r, p) for r, p in ok if r["answer"] == "yes"]
    pos_all = [r for r in rows if r["answer"] == "yes"]
    # recall counts unparsed positives as misses (conservative); FPR counts only parsed 'yes' on negatives
    out["recall"] = _prop(sum(p == "yes" for _, p in pos), len(pos_all))
    for t in sorted({r["neg_type"] for r in rows if r["answer"] == "no"}):
        neg = [(r, p) for r, p in ok if r["answer"] == "no" and r["neg_type"] == t]
        out["fpr"][t] = _prop(sum(p == "yes" for _, p in neg), len(neg))
    tags = sorted({r.get("hard_neg_tag") for r in rows if r.get("hard_neg_tag")})
    out["fpr_by_hard_tag"] = {}
    for tg in tags:
        neg = [(r, p) for r, p in ok if r.get("hard_neg_tag") == tg]
        out["fpr_by_hard_tag"][tg] = _prop(sum(p == "yes" for _, p in neg), len(neg))
    tp = sum(p == "yes" for _, p in pos); fp = sum(p == "yes" for r, p in ok if r["answer"] == "no")
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / len(pos_all) if pos_all else None
    out["precision"] = prec
    out["f1"] = (2 * prec * rec / (prec + rec)) if prec and rec else None
    out["primary"] = "fpr.adversarial"  # adversarial split is the main score (KG track_t1)
    return out
