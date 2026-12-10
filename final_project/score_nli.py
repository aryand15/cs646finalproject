"""Score sentence candidates with an NLI model: score = 1 - P(neutral).
Usage: python score_nli.py sentence_candidates.jsonl out_scores.jsonl [MODEL]
Default model is the pretrained (not fine-tuned) checkpoint; pass a local path for a fine-tuned one.
The premise is "Title: sentence" when a title exists (FEVER) and just the sentence otherwise
(AVeriTeC), via fever_text.premise, the same format the reranker is trained on.
"""
import json, sys, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from fever_text import premise

name = sys.argv[3] if len(sys.argv) > 3 else "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForSequenceClassification.from_pretrained(name).to(dev).eval()
neutral = [i for i, l in model.config.id2label.items() if l.lower() == "neutral"][0]
print("device:", dev, "neutral index:", neutral, model.config.id2label)

with open(sys.argv[1], encoding="utf-8") as fin, open(sys.argv[2], "w", encoding="utf-8") as fout, torch.no_grad():
    for n, line in enumerate(fin, 1):
        c = json.loads(line)
        cands = c["candidates"]
        for i in range(0, len(cands), 32):
            b = cands[i:i + 32]
            enc = tok([premise(x.get("title", ""), x["text"]) for x in b], [c["claim"]] * len(b), truncation=True,
                      max_length=256, padding=True, return_tensors="pt").to(dev)
            p = model(**enc).logits.softmax(-1)[:, neutral].cpu().tolist()
            for x, pn in zip(b, p):
                fout.write(json.dumps({"claim_id": c["claim_id"], "doc_id": x["doc_id"], "score": 1 - pn}) + "\n")
        if n % 50 == 0:
            print(n, "claims", flush=True)
