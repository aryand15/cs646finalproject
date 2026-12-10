"""Score candidates with pretrained DPR, using the same settings as milestone/code/scripts/run_dense.py.
Usage: python run_dpr.py candidates.jsonl dpr_scores.jsonl

Same as the milestone: sentence-transformers facebook DPR single-nq-base question/ctx encoders,
passage "title [SEP] sentence", max sequence length 256, batch 16, no normalization, document
embeddings stored as float16 and cast to float32 for the dot product. The only difference is the
input: the candidates.jsonl of prepare_subset.py, whose sentence text has the tab-separated
hyperlink labels already stripped. Output rows contain claim_id, doc_id and score (higher is better),
so evaluate.py works unchanged.
"""
import json, sys
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

QUERY_MODEL = "sentence-transformers/facebook-dpr-question_encoder-single-nq-base"
DOC_MODEL = "sentence-transformers/facebook-dpr-ctx_encoder-single-nq-base"
BATCH, MAX_LEN = 16, 256

claims = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
device = "cuda" if torch.cuda.is_available() else "cpu"
q_model = SentenceTransformer(QUERY_MODEL, device=device)
d_model = SentenceTransformer(DOC_MODEL, device=device)
q_model.max_seq_length = d_model.max_seq_length = MAX_LEN
print("device:", device, "claims:", len(claims), flush=True)

# Encode each unique candidate once (a sentence can be a candidate for several claims).
docs = {}
for c in claims:
    for d in c["candidates"]:
        docs.setdefault(d["doc_id"], f"{d.get('title', '')} [SEP] {d['text']}".strip())
doc_ids = list(docs)
index = {d: i for i, d in enumerate(doc_ids)}
print("unique candidate sentences:", len(doc_ids), flush=True)
emb = d_model.encode([docs[d] for d in doc_ids], batch_size=BATCH, convert_to_numpy=True,
                     normalize_embeddings=False, show_progress_bar=False).astype(np.float16)
q = q_model.encode([c["claim"] for c in claims], batch_size=BATCH, convert_to_numpy=True,
                   normalize_embeddings=False, show_progress_bar=False).astype(np.float32)

with open(sys.argv[2], "w", encoding="utf-8") as f:
    for c, qv in zip(claims, q):
        ids = [d["doc_id"] for d in c["candidates"]]
        scores = emb[[index[d] for d in ids]].astype(np.float32) @ qv
        f.write("".join(json.dumps({"claim_id": c["claim_id"], "doc_id": d, "score": float(s)}) + "\n"
                        for d, s in zip(ids, scores)))
print("wrote", sys.argv[2])
