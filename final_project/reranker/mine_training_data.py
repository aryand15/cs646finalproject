"""Mine reranker training pairs, or build candidate files for other FEVER train claims.

Needs the shared sentence-level Lucene index (milestone/code/scripts/build_index.py) and Pyserini.

  python mine_training_data.py pairs      TRAIN_JSONL IDS INDEX_DIR OUT.jsonl [--threads 8]
  python mine_training_data.py candidates TRAIN_JSONL IDS INDEX_DIR OUT_DIR   [--threads 8]

pairs: one row per (claim, sentence) with an NLI label. Supported/Refuted claims give one
gold sentence (label entailment/contradiction) and seven "neutral" negatives: up to three
non-gold sentences from the gold Wikipedia pages (on topic by construction) and the rest
from the claim's BM25 top 100. NEI claims give eight neutral negatives from their BM25 top 100.
--neg-source bm25 (ablation) draws all seven negatives of a verifiable claim at random from its
BM25 top 100 (no same-page negatives); the default, mixed, is the setting described above.

candidates: writes candidates.jsonl and bm25_scores.jsonl in the same format as
final_project/prepare_subset.py (BM25 top-100 only, no gold added), so score_nli.py,
evaluate.py and the sufficiency labeler work on these claims unchanged.
"""
import argparse, json, os, random, unicodedata

K1, B, DEPTH = 0.9, 0.4, 100      # same BM25 settings as the dev candidate pool
N_NEG, N_SAME_PAGE = 7, 3
LABEL = {"SUPPORTS": "entailment", "REFUTES": "contradiction"}


def nfc(s):
    return unicodedata.normalize("NFC", s)


def read_claims(path, ids_path):
    want = {l.strip() for l in open(ids_path) if l.strip()}
    claims = [c for c in map(json.loads, open(path, encoding="utf-8")) if str(c["id"]) in want]
    missing = want - {str(c["id"]) for c in claims}
    if missing:
        raise ValueError(f"{len(missing)} IDs not found in {path}, e.g. {sorted(missing)[:5]}")
    return sorted(claims, key=lambda c: c["id"])


def gold_sets(claim):
    """Evidence sets as lists of index doc IDs (PAGE__SENT__N)."""
    sets = []
    for group in claim.get("evidence") or []:
        ids = [f"{str(e[2]).strip().replace(' ', '_')}__SENT__{int(e[3])}" for e in group
               if e[2] is not None and e[3] is not None]
        if ids:
            sets.append(list(dict.fromkeys(ids)))
    return sets


class Corpus:
    """Thin wrapper over the Lucene index: BM25 search and doc lookup by ID."""

    def __init__(self, index_dir, threads):
        from pyserini.search.lucene import LuceneSearcher
        self.s = LuceneSearcher(index_dir)
        self.s.set_bm25(K1, B)
        self.threads = threads
        self.cache = {}

    def search(self, claims):
        out = {}
        for i in range(0, len(claims), 2000):
            chunk = claims[i:i + 2000]
            hits = self.s.batch_search([c["claim"] for c in chunk], [str(c["id"]) for c in chunk],
                                       k=DEPTH, threads=self.threads)
            out.update({q: [(h.docid, float(h.score)) for h in hs] for q, hs in hits.items()})
            print(f"BM25: {min(i + 2000, len(claims))}/{len(claims)} claims", flush=True)
        return out

    def doc(self, doc_id):
        """(doc_id as stored, title, text) or None. Tries the ID as given, then NFC/NFD."""
        if doc_id in self.cache:
            return self.cache[doc_id]
        found = None
        for cand in dict.fromkeys([doc_id, nfc(doc_id), unicodedata.normalize("NFD", doc_id)]):
            d = self.s.doc(cand)
            if d is not None and d.raw():
                raw = json.loads(d.raw())
                found = (cand, raw.get("title", ""), raw.get("text", "").split("\t")[0])
                break
        self.cache[doc_id] = found
        return found

    def page(self, page_id, max_sent=300, max_gap=5):
        """All sentences of a Wikipedia page, found by walking sentence IDs (lines can be empty)."""
        sents, gap = [], 0
        for i in range(max_sent):
            d = self.doc(f"{page_id}__SENT__{i}")
            if d is None:
                gap += 1
                if gap > max_gap:
                    break
            else:
                gap = 0
                sents.append(d)
        return sents


def mine_pairs(claims, corpus, rng, neg_source="mixed"):
    hits = corpus.search(claims)
    rows, stats = [], {"claims": 0, "skipped_no_gold_in_index": 0, "same_page_negs": 0, "bm25_negs": 0}
    for c in claims:
        cid = str(c["id"])
        bm25 = [d for d, _ in hits.get(cid, [])]
        row = lambda doc, label, source: {"claim_id": cid, "claim": c["claim"], "doc_id": doc[0],
                                          "title": doc[1], "text": doc[2], "label": label, "source": source}
        if c["label"] == "NOT ENOUGH INFO":
            for d in rng.sample(bm25, min(N_NEG + 1, len(bm25))):
                doc = corpus.doc(d)
                if doc:
                    rows.append(row(doc, "neutral", "bm25_nei"))
                    stats["bm25_negs"] += 1
            stats["claims"] += 1
            continue

        sets = gold_sets(c)
        gold = {nfc(d) for s in sets for d in s}
        # Prefer a sentence that is a complete evidence set on its own, so its verdict label is right.
        singles = [s[0] for s in sets if len(s) == 1]
        pos_doc = None
        for d in rng.sample(singles, len(singles)) + rng.sample(sorted(gold), len(gold)):
            pos_doc = corpus.doc(d)
            if pos_doc:
                break
        if pos_doc is None:
            stats["skipped_no_gold_in_index"] += 1
            continue
        rows.append(row(pos_doc, LABEL[c["label"]], "gold"))

        pages = sorted({d.split("__SENT__")[0] for d in gold})
        # Ablation (neg_source="bm25"): no same-page negatives, so all seven come from the BM25 top 100.
        same = [] if neg_source == "bm25" else \
            [doc for p in pages for doc in corpus.page(p) if nfc(doc[0]) not in gold]
        negs = [(doc, "same_page") for doc in rng.sample(same, min(N_SAME_PAGE, len(same)))]
        stats["same_page_negs"] += len(negs)
        taken = {nfc(doc[0]) for doc, _ in negs}
        pool = [d for d in bm25 if nfc(d) not in gold and nfc(d) not in taken]
        for d in rng.sample(pool, len(pool)):
            if len(negs) == N_NEG:
                break
            doc = corpus.doc(d)
            if doc:
                negs.append((doc, "bm25"))
                stats["bm25_negs"] += 1
        # Claims with very many gold sentences can have a BM25 top 100 that is almost all gold.
        taken = {nfc(doc[0]) for doc, _ in negs}
        for doc in rng.sample(same, len(same)):
            if len(negs) == N_NEG:
                break
            if nfc(doc[0]) not in taken:
                negs.append((doc, "same_page"))
                stats["same_page_negs"] += 1
        rows += [row(doc, "neutral", source) for doc, source in negs]
        stats["verifiable_short_of_negs"] = stats.get("verifiable_short_of_negs", 0) + (len(negs) < N_NEG)
        stats["claims"] += 1
    return rows, stats


def build_candidates(claims, corpus, out):
    hits = corpus.search(claims)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "candidates.jsonl"), "w", encoding="utf-8") as fc, \
         open(os.path.join(out, "bm25_scores.jsonl"), "w", encoding="utf-8") as fb:
        for c in claims:
            cid = str(c["id"])
            cands = []
            for d, score in hits.get(cid, []):
                doc = corpus.doc(d)
                if doc:
                    cands.append({"doc_id": doc[0], "title": doc[1], "text": doc[2]})
                    fb.write(json.dumps({"claim_id": cid, "doc_id": doc[0], "score": score}) + "\n")
            # Same gold format as prepare_subset.py: match gold IDs to candidate IDs up to Unicode form.
            same = {nfc(x["doc_id"]): x["doc_id"] for x in cands}
            gold = [[same.get(nfc(d), d) for d in s] for s in gold_sets(c)] if c["label"] != "NOT ENOUGH INFO" else []
            fc.write(json.dumps({"claim_id": cid, "claim": c["claim"], "label": c["label"],
                                 "gold_sets": gold, "candidates": cands}) + "\n")
    print("claims written:", len(claims))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["pairs", "candidates"])
    p.add_argument("train_jsonl")
    p.add_argument("ids")
    p.add_argument("index_dir")
    p.add_argument("out")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--neg-source", choices=["mixed", "bm25"], default="mixed",
                   help="pairs mode: mixed = same-page + BM25 negatives (default); bm25 = BM25 top 100 only (ablation)")
    a = p.parse_args()
    claims = read_claims(a.train_jsonl, a.ids)
    corpus = Corpus(a.index_dir, a.threads)
    if a.mode == "candidates":
        build_candidates(claims, corpus, a.out)
        return
    rows, stats = mine_pairs(claims, corpus, random.Random(a.seed), a.neg_source)
    stats["neg_source"] = a.neg_source
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    from collections import Counter
    stats["labels"] = dict(Counter(r["label"] for r in rows))
    stats["sources"] = dict(Counter(r["source"] for r in rows))
    print(json.dumps(stats, indent=2))
    with open(a.out + ".stats.json", "w") as f:
        json.dump(stats, f, indent=2)


if __name__ == "__main__":
    main()
