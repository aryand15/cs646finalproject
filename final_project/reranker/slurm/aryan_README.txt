Retrieval scores for the sufficiency head (CS 646, evidential reranker branch)

Every *_scores.jsonl file has one JSON row per (claim, candidate sentence):
  {"claim_id": ..., "doc_id": ..., "score": ...}   higher score = ranked higher
All scores in a folder are over the SAME candidates: each claim's BM25 top-100 sentences
(k1 = 0.9, b = 0.4), with no gold evidence added. Every candidate of every claim has a score.

dev_1k/  (the shared 1,000-claim FEVER dev subset that ReasonIR was run on; seed 42)
  candidates.jsonl          claims: claim_id, claim, label, gold_sets, candidates (doc_id, title, text)
  bm25_scores.jsonl         BM25 scores
  dev_dpr_scores.jsonl      pretrained DPR (facebook single-nq-base, title [SEP] sentence, dot product)
  dev_nli_base_scores.jsonl NLI checkpoint without fine-tuning, score = 1 - P(neutral)
  dev_reranker_scores.jsonl fine-tuned evidential reranker, score = 1 - P(neutral)
  reasonir_scores.jsonl     ReasonIR-8B (Roland's run)

head_pool/  (the 6,000 FEVER train claims in final_project/reranker/splits/head_pool_ids.txt,
             never seen by the reranker; use these to train the head)
  dpr_scores.jsonl          pretrained DPR, same settings as dev
  nli_base_scores.jsonl     NLI checkpoint without fine-tuning
  (candidates.jsonl, bm25_scores.jsonl and reranker_scores.jsonl for these claims are in head_pool.zip)

Evaluate any score file with: python final_project/evaluate.py CANDIDATES.jsonl SCORES.jsonl
