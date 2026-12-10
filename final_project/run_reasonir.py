"""Score candidates with 4-bit ReasonIR-8B. Re-running resumes where it stopped.
Usage: python run_reasonir.py candidates.jsonl reasonir_scores.jsonl [LIMIT]
"""
import json, os, sys, time
import torch
from transformers import AutoModel, BitsAndBytesConfig

INSTRUCTION = "Given a claim, retrieve evidence that supports or refutes it: "
BATCH = 16

claims = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
if len(sys.argv) > 3:
    claims = claims[:int(sys.argv[3])]
out = sys.argv[2]
done = set()
if os.path.exists(out):
    done = {json.loads(l)["claim_id"] for l in open(out, encoding="utf-8")}

quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
model = AutoModel.from_pretrained("reasonir/ReasonIR-8B", trust_remote_code=True,
                                  torch_dtype=torch.float16, quantization_config=quant,
                                  device_map="auto").eval()

def embed(texts, instruction):
    parts = [model.encode(texts[i:i + BATCH], instruction=instruction)
             for i in range(0, len(texts), BATCH)]
    return torch.cat([torch.as_tensor(p).float().cpu() for p in parts])

start, count = time.time(), 0
with open(out, "a", encoding="utf-8") as f, torch.no_grad():
    for c in claims:
        if c["claim_id"] in done:
            continue
        docs = [f'{d["title"]}. {d["text"]}' if d["title"] else d["text"] for d in c["candidates"]]
        if docs:
            scores = (embed(docs, "") @ embed([c["claim"]], INSTRUCTION)[0]).tolist()
            f.write("".join(json.dumps({"claim_id": c["claim_id"], "doc_id": d["doc_id"], "score": s}) + "\n"
                            for d, s in zip(c["candidates"], scores)))
            f.flush()
        count += 1
        if count % 10 == 0 or count <= 3:
            print(f"{count} claims, {(time.time() - start) / count:.1f} s per claim", flush=True)
