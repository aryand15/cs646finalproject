"""Write dev_data/bm25_scores.jsonl exactly as final_project/prepare_subset.py does
(top 100 per claim, rows {claim_id, doc_id, score}), keeping only claim IDs in candidates.jsonl.
Usage: python build_dev_bm25.py CANDIDATES.jsonl BM25_RANKINGS.jsonl OUT.jsonl"""
import json, sys
cands, rankings, out = sys.argv[1:4]
keep = {json.loads(l)["claim_id"] for l in open(cands, encoding="utf-8")}
n = 0
with open(rankings, encoding="utf-8") as fin, open(out, "w", encoding="utf-8") as f:
    for line in fin:
        r = json.loads(line)
        if r["id"] in keep:
            n += 1
            for d, s in zip(r["ranked_doc_ids"][:100], r["scores"][:100]):
                f.write(json.dumps({"claim_id": r["id"], "doc_id": d, "score": s}) + "\n")
print("claims written:", n)
