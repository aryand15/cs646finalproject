"""Split FEVER train into disjoint claim sets for the reranker and the sufficiency head.

Usage: python select_train_claims.py path/to/train.jsonl path/to/shared_task_dev.jsonl OUT_DIR

Writes one claim ID per line:
  reranker_train_ids.txt  20,000 claims used to fine-tune the evidential reranker
  reranker_val_ids.txt     1,500 claims used only to sanity-check the reranker during training
  head_pool_ids.txt        6,000 claims reserved for the sufficiency head (never seen by the reranker)
and split_manifest.json with the label counts.

Each set is label-balanced (equal Supported, Refuted, NEI), like the FEVER dev set.
A claim text is used at most once across all sets, and train claims whose text also
appears in the dev set are dropped, so no claim text leaks between sets or into dev.
"""
import json, random, sys
from collections import Counter

SEED = 646
SIZES = {"reranker_train": 20000, "reranker_val": 1500, "head_pool": 6000}
LABELS = ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def norm(text):
    return " ".join(text.lower().split())


def main(train_path, dev_path, out):
    import os
    train, dev = read(train_path), read(dev_path)
    dev_texts = {norm(c["claim"]) for c in dev}
    rng = random.Random(SEED)
    by_label = {l: [c for c in train if c["label"] == l and norm(c["claim"]) not in dev_texts] for l in LABELS}
    for group in by_label.values():
        group.sort(key=lambda c: c["id"])  # fixed order before shuffling, so the split is reproducible
        rng.shuffle(group)

    used_texts, cursor, splits = set(), {l: 0 for l in LABELS}, {}
    for name, size in SIZES.items():
        per_label = {l: size // 3 + (i < size % 3) for i, l in enumerate(LABELS)}
        chosen = []
        for label, need in per_label.items():
            group = by_label[label]
            while need:
                c = group[cursor[label]]
                cursor[label] += 1
                if norm(c["claim"]) in used_texts:
                    continue
                used_texts.add(norm(c["claim"]))
                chosen.append(c)
                need -= 1
        splits[name] = chosen

    os.makedirs(out, exist_ok=True)
    manifest = {"seed": SEED, "source": "FEVER train.jsonl", "dropped_dev_text_overlap": sum(
        norm(c["claim"]) in dev_texts for c in train)}
    for name, chosen in splits.items():
        with open(os.path.join(out, f"{name}_ids.txt"), "w") as f:
            f.write("".join(f"{c['id']}\n" for c in sorted(chosen, key=lambda c: c["id"])))
        manifest[name] = {"claims": len(chosen), "labels": dict(Counter(c["label"] for c in chosen))}
    ids = [{c["id"] for c in s} for s in splits.values()]
    assert all(not (a & b) for i, a in enumerate(ids) for b in ids[i + 1:]), "splits overlap"
    with open(os.path.join(out, "split_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:4])
