"""Build evaluation files. Usage: python prepare_subset.py DATA_DIR OUT_DIR [N_CLAIMS] (0 = all)"""
import json, os, random, sys, unicodedata

data, out = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
nfc = lambda s: unicodedata.normalize("NFC", s)

def read(name):
    with open(os.path.join(data, name), encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)

claims = list(read("claims.jsonl"))
if n:
    claims = random.Random(42).sample(claims, n)
keep = {str(c["id"]) for c in claims}
pool = {r["id"]: r["candidate_doc_ids"] for r in read("candidate_pool_natural.jsonl") if r["id"] in keep}
needed = {d for ids in pool.values() for d in ids}
# Strip the tab-separated hyperlink annotations after each sentence.
docs = {d["id"]: (d["title"], d["text"].split("\t")[0]) for d in read("candidate_docs.jsonl") if d["id"] in needed}

os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "candidates.jsonl"), "w", encoding="utf-8") as f:
    for c in claims:
        cid = str(c["id"])
        # Match gold IDs to candidate IDs despite Unicode form differences.
        same = {nfc(d): d for d in pool[cid]}
        gold = []
        for group in c["evidence"]:
            ids = [f"{e[2]}__SENT__{e[3]}" for e in group if e[2] is not None]
            if ids:
                gold.append([same.get(nfc(i), i) for i in ids])
        cands = [{"doc_id": d, "title": docs[d][0], "text": docs[d][1]} for d in pool[cid]]
        f.write(json.dumps({"claim_id": cid, "claim": c["claim"], "label": c["label"],
                            "gold_sets": gold, "candidates": cands}) + "\n")

with open(os.path.join(out, "bm25_scores.jsonl"), "w", encoding="utf-8") as f:
    for r in read("bm25_rankings.jsonl"):
        if r["id"] in keep:
            for d, s in zip(r["ranked_doc_ids"][:100], r["scores"][:100]):
                f.write(json.dumps({"claim_id": r["id"], "doc_id": d, "score": s}) + "\n")
print("claims written:", len(claims))
