"""Check full-dev candidates: every claim has exactly its BM25 top 100 (from bm25_rankings.jsonl) and no injected gold.
Usage: python check_full_dev.py FULL_DEV_DIR SEUNGMIN_DIR"""
import json, os, sys
from collections import Counter
fd, sm = sys.argv[1:3]
rd = lambda p: (json.loads(l) for l in open(p, encoding="utf-8") if l.strip())
bm = {r["id"]: r["ranked_doc_ids"][:100] for r in rd(os.path.join(sm, "bm25_rankings.jsonl"))}
inj = {r["id"]: r["candidate_doc_ids"] for r in rd(os.path.join(sm, "candidate_pool.jsonl"))}   # BM25 + gold (not used)
claims = list(rd(os.path.join(fd, "candidates.jsonl")))
ids = [c["claim_id"] for c in claims]
sizes = Counter(len(c["candidates"]) for c in claims)
same_as_bm25 = sum([d["doc_id"] for d in c["candidates"]] == bm[c["claim_id"]] for c in claims)
gold_outside_bm25 = gold_injected = 0
for c in claims:
    cand = {d["doc_id"] for d in c["candidates"]}
    extra = set(inj[c["claim_id"]]) - set(bm[c["claim_id"]])        # gold the injected pool would add
    gold_outside_bm25 += len(extra)
    gold_injected += len(extra & cand)
print("claims:", len(claims), "unique:", len(set(ids)), "== all dev claims:", set(ids) == set(bm),
      "labels:", dict(Counter(c["label"] for c in claims)))
print("candidates per claim:", dict(sizes))
print("claims whose candidates == BM25 top-100 (same order):", same_as_bm25)
print("gold sentences outside BM25 top 100 that the injected pool adds:", gold_outside_bm25,
      "| of those present in full-dev candidates:", gold_injected)
s = {}
for r in rd(os.path.join(fd, "bm25_scores.jsonl")):
    s.setdefault(r["claim_id"], []).append(r["doc_id"])
print("bm25_scores: claims", len(s), "rows", sum(map(len, s.values())),
      "match candidates:", all(s.get(c["claim_id"], []) == [d["doc_id"] for d in c["candidates"]] for c in claims))
