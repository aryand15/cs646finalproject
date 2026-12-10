"""Convert Seungmin's DPR rankings.jsonl (id, ranked_doc_ids, scores) to claim_id/doc_id/score rows over the
full-dev candidates, check coverage, and compare with our run_dpr.py scores on the 1k subset.
Usage: python convert_seungmin_dpr.py RANKINGS FULL_DEV_CANDIDATES OUT_SCORES DEV1K_CANDIDATES OUR_DEV1K_DPR OUT_DEV1K_SUBSET"""
import json, sys
import numpy as np
from scipy.stats import spearmanr, kendalltau
rankings, fd_cands, out, k_cands, ours_path, out1k = sys.argv[1:7]
rd = lambda p: (json.loads(l) for l in open(p, encoding="utf-8"))
cand = {c["claim_id"]: [d["doc_id"] for d in c["candidates"]] for c in rd(fd_cands)}
rows = outside = dup = 0
covered = set(); per = {}
with open(out, "w", encoding="utf-8") as f:
    for r in rd(rankings):
        cid, allowed, seen = r["id"], set(cand[r["id"]]), set()
        for d, s in zip(r["ranked_doc_ids"], r["scores"]):
            if d not in allowed:
                outside += 1; continue
            dup += d in seen; seen.add(d)
            f.write(json.dumps({"claim_id": cid, "doc_id": d, "score": s}) + "\n"); rows += 1
        per[cid] = dict(zip(r["ranked_doc_ids"], r["scores"]))
        covered.add(cid) if seen == allowed else None
print(f"converted rows {rows}; claims fully covered {len(covered)}/{len(cand)}; non-candidate docs dropped {outside}; duplicates {dup}")

k1 = [c["claim_id"] for c in rd(k_cands)]
ours = {}
for r in rd(ours_path):
    ours.setdefault(r["claim_id"], {})[r["doc_id"]] = r["score"]
with open(out1k, "w", encoding="utf-8") as f:
    for cid in k1:
        for d, s in per[cid].items():
            f.write(json.dumps({"claim_id": cid, "doc_id": d, "score": s}) + "\n")
rho, tau, top1, top10, absdiff = [], [], 0, [], []
for cid in k1:
    docs = sorted(ours[cid])
    a = np.array([ours[cid][d] for d in docs]); b = np.array([per[cid][d] for d in docs])
    rho.append(spearmanr(a, b).statistic); tau.append(kendalltau(a, b).statistic)
    ra = [docs[i] for i in np.argsort(-a, kind="stable")]; rb = [docs[i] for i in np.argsort(-b, kind="stable")]
    top1 += ra[0] == rb[0]; top10.append(len(set(ra[:10]) & set(rb[:10])) / 10)
    absdiff.append(np.abs(a - b).mean())
q = lambda x: f"mean {np.mean(x):.3f}, median {np.median(x):.3f}, min {np.min(x):.3f}"
print(f"1k subset, ours vs Seungmin per-claim: Spearman {q(rho)}; Kendall tau {q(tau)}")
print(f"  same top-1 doc: {top1}/{len(k1)}; top-10 overlap {np.mean(top10):.3f}; mean |score diff| {np.mean(absdiff):.3f}")
worst = sorted(zip(rho, k1))[:3]
print("  lowest-agreement claims (Spearman, claim_id):", [(round(r, 3), c) for r, c in worst])
