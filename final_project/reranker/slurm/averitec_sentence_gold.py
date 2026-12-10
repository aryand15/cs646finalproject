"""Derive sentence-level gold for AVeriTeC (the release has none) and report URL-level coverage.
A sentence counts as gold if its URL is one of the claim's gold URLs (url_candidates.jsonl gold_sets,
from prepare_averitec.py: source/cached URLs of all annotated answers). Each such sentence is its own
single-sentence gold set (claims with gold URLs but no gold-URL sentence get a
placeholder gold ID outside the candidates, so they stay in the denominator and score 0), so Hit@k = R@k = "a sentence from a gold source is in the top k".
Usage: python averitec_sentence_gold.py AVERITEC_DIR OUT_SENTENCE_CANDIDATES"""
import json, sys
from collections import Counter
d, out = sys.argv[1:3]
rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
U = {c["claim_id"]: c for c in rd(f"{d}/url_candidates.jsonl")}
S = rd(f"{d}/sentence_candidates.jsonl")
ver = [c for c in U.values() if c["label"] != "NOT ENOUGH INFO" and any(c["gold_sets"])]
print("claims:", len(U), "labels:", dict(Counter(c["label"] for c in U.values())),
      "orig labels:", dict(Counter(c["orig_label"] for c in S)))
print("Supported/Refuted claims with gold URLs:", len(ver),
      "| Supported/Refuted without any gold URL:", sum(c["label"] != "NOT ENOUGH INFO" and not any(c["gold_sets"]) for c in U.values()))
g = [len(c["gold_sets"][0]) for c in ver]
cand_urls = [len(c["candidates"]) for c in ver]
found = [len(set(c["gold_sets"][0]) & {x["doc_id"] for x in c["candidates"]}) for c in ver]
print(f"gold URLs per claim: mean {sum(g)/len(g):.2f}, median {sorted(g)[len(g)//2]}; candidate URLs per claim: mean {sum(cand_urls)/len(cand_urls):.1f}")
print(f"gold URLs present among candidate URLs: {sum(found)}/{sum(g)} ({sum(found)/sum(g):.3f})")
print(f"claims with >=1 gold URL among candidates: {sum(f > 0 for f in found)}/{len(ver)}; with all gold URLs: {sum(f == n for f, n in zip(found, g))}/{len(ver)}")
n_gold_sents = 0
with open(out, "w", encoding="utf-8") as f:
    for c in S:
        gold_urls = set(U[c["claim_id"]]["gold_sets"][0]) if U[c["claim_id"]]["gold_sets"] else set()
        gs = [[x["doc_id"]] for x in c["candidates"] if x.get("url") in gold_urls]
        if gold_urls and not gs:
            # Gold exists but no gold-URL sentence was retrieved: a gold ID outside the candidates keeps the
            # claim in evaluate.py's denominator (it scores 0), like the URL level does.
            gs = [[f"{c['claim_id']}::gold_url_not_in_candidates"]]
        n_gold_sents += sum(not g[0].endswith('::gold_url_not_in_candidates') for g in gs) if c["label"] != "NOT ENOUGH INFO" else 0
        f.write(json.dumps({**c, "gold_sets": gs}) + "\n")
sv = [c for c in S if c["label"] != "NOT ENOUGH INFO" and U[c["claim_id"]]["gold_sets"]]
print(f"sentence level: {n_gold_sents} gold-URL sentences among {100*len(sv)} candidates of the {len(sv)} claims; "
      f"claims with >=1 gold-URL sentence: {sum(any(x.get('url') in set(U[c['claim_id']]['gold_sets'][0]) for x in c['candidates']) for c in sv)}")
