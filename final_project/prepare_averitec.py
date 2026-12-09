"""AVeriTeC dev set -> files for evaluate.py (URL-level gold).

  python prepare_averitec.py prepare DEV_JSON TOP_JSON OUT_DIR
  python prepare_averitec.py aggregate OUT_DIR SENTENCE_SCORES.jsonl URL_SCORES.jsonl

prepare writes OUT_DIR/sentence_candidates.jsonl (what a reranker scores),
OUT_DIR/url_candidates.jsonl (for evaluate.py), and bm25_sentence_scores.jsonl.
aggregate turns sentence scores into URL scores (max over a URL's sentences).
Gold = URLs of the annotated answers. Only Supported/Refuted claims count.
"""
import json, re, sys, os
from collections import Counter, defaultdict

def load(path):
    with open(path, encoding="utf-8") as f:
        try:
            return json.load(f)          # one JSON document
        except json.JSONDecodeError:
            f.seek(0)
            return [json.loads(l) for l in f if l.strip()]   # JSON Lines

def norm(url):
    if not url:
        return None
    url = re.sub(r"^https?://web\.archive\.org/web/\d+[a-z_]*/", "", url.strip())
    url = re.sub(r"^https?://", "", url).split("#")[0]
    url = re.sub(r"^www\.", "", url).rstrip("/")
    return url.lower() or None

def prepare(dev_path, top_path, out):
    dev, top = load(dev_path), load(top_path)
    os.makedirs(out, exist_ok=True)
    print("labels:", Counter(c["label"] for c in dev))
    n_gold = n_in_pool = 0
    with open(f"{out}/sentence_candidates.jsonl", "w", encoding="utf-8") as fs, \
         open(f"{out}/url_candidates.jsonl", "w", encoding="utf-8") as fu, \
         open(f"{out}/bm25_sentence_scores.jsonl", "w", encoding="utf-8") as fb:
        for t in top:
            cid = t["claim_id"]
            c = dev[cid]
            assert c["claim"] == t["claim"], f"claim {cid} does not match dev.json"
            label = {"supported": "SUPPORTS", "refuted": "REFUTES"}.get(c["label"].lower(), "NOT ENOUGH INFO")
            gold = sorted({u for q in c["questions"] for a in q["answers"]
                           for u in (norm(a.get("source_url")), norm(a.get("cached_source_url"))) if u})
            sents = [{"doc_id": f"{cid}::{i}", "title": "", "text": s["sentence"], "url": norm(s["url"])}
                     for i, s in enumerate(t["top_100"])]
            urls = list(dict.fromkeys(s["url"] for s in sents if s["url"]))
            fs.write(json.dumps({"claim_id": str(cid), "claim": c["claim"], "label": label,
                                 "orig_label": c["label"], "candidates": sents}) + "\n")
            fu.write(json.dumps({"claim_id": str(cid), "claim": c["claim"], "label": label,
                                 "gold_sets": [gold] if gold else [],
                                 "candidates": [{"doc_id": u} for u in urls]}) + "\n")
            for i, s in enumerate(sents):  # BM25 order -> descending scores
                fb.write(json.dumps({"claim_id": str(cid), "doc_id": s["doc_id"], "score": 100 - i}) + "\n")
            if label != "NOT ENOUGH INFO":
                n_gold += len(gold); n_in_pool += sum(g in set(urls) for g in gold)
    print(f"gold URLs of Supported/Refuted claims found in the BM25 top-100: {n_in_pool}/{n_gold}")

def aggregate(out, sent_scores, url_scores):
    url_of = {}
    with open(f"{out}/sentence_candidates.jsonl", encoding="utf-8") as f:
        for l in f:
            r = json.loads(l)
            for c in r["candidates"]:
                url_of[c["doc_id"]] = c["url"]
    best = defaultdict(lambda: float("-inf"))
    with open(sent_scores, encoding="utf-8") as f:
        for l in f:
            r = json.loads(l)
            u = url_of.get(r["doc_id"])
            if u:
                k = (r["claim_id"], u)
                best[k] = max(best[k], r["score"])
    with open(url_scores, "w", encoding="utf-8") as f:
        for (cid, u), s in best.items():
            f.write(json.dumps({"claim_id": cid, "doc_id": u, "score": s}) + "\n")

if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(*sys.argv[2:5])
    else:
        aggregate(*sys.argv[2:5])
