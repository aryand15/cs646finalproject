"""Checks on the shared dev subset. Usage: python check_dev_subset.py DEV_DATA XCHECK_DIR SPLITS_DIR TRAIN_JSONL"""
import json, os, sys, hashlib
from collections import Counter, defaultdict
dev, xdir, splits, train_path = sys.argv[1:5]
rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
norm = lambda t: " ".join(t.lower().split())

C = rd(os.path.join(dev, "candidates.jsonl"))
ids = [c["claim_id"] for c in C]
print("1. claims:", len(C), "unique ids:", len(set(ids)), "labels:", dict(Counter(c["label"] for c in C)))
cand = {c["claim_id"]: {d["doc_id"] for d in c["candidates"]} for c in C}
print("   candidates per claim: min", min(map(len, cand.values())), "max", max(map(len, cand.values())))

for name in ("reasonir_scores.jsonl", "bm25_scores.jsonl"):
    S = rd(os.path.join(dev, name))
    per = defaultdict(set); dup = 0; outside = 0
    for r in S:
        cid = str(r["claim_id"])
        dup += r["doc_id"] in per[cid]
        per[cid].add(r["doc_id"])
        outside += r["doc_id"] not in cand.get(cid, set())
    missing = sum(len(cand[c] - per.get(c, set())) for c in cand)
    print(f"2. {name}: rows {len(S)}, claim ids == subset: {set(per) == set(cand)}, "
          f"scored docs outside candidates: {outside}, candidates without a score: {missing}, duplicate rows: {dup}")

X = rd(os.path.join(xdir, "candidates.jsonl"))
same_order = [x["claim_id"] for x in X] == ids
xs = {x["claim_id"]: x for x in X}
same_ids = set(xs) == set(ids)
same_cands = sum([d["doc_id"] for d in xs[c["claim_id"]]["candidates"]] == [d["doc_id"] for d in c["candidates"]] for c in C if c["claim_id"] in xs)
same_rows = sum(xs.get(c["claim_id"]) == c for c in C)
h = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
print(f"3. prepare_subset on Seungmin's files: same claim ids {same_ids}, same order {same_order}, "
      f"claims with identical candidate lists {same_cands}/{len(C)}, identical full rows {same_rows}/{len(C)}, "
      f"file md5 equal {h(os.path.join(xdir, 'candidates.jsonl')) == h(os.path.join(dev, 'candidates.jsonl'))}")
xb, db = rd(os.path.join(xdir, "bm25_scores.jsonl")), rd(os.path.join(dev, "bm25_scores.jsonl"))
print(f"   bm25_scores.jsonl identical to prepare_subset output: {xb == db}")

train = {str(c["id"]): c["claim"] for c in rd(train_path)}
sub_ids, sub_texts = set(ids), {norm(c["claim"]) for c in C}
for f in ("reranker_train_ids.txt", "reranker_val_ids.txt", "head_pool_ids.txt"):
    s = [l.strip() for l in open(os.path.join(splits, f)) if l.strip()]
    print(f"4. {f}: {len(s)} ids, id overlap {len(sub_ids & set(s))}, "
          f"claim-text overlap {len(sub_texts & {norm(train[i]) for i in s})}")
