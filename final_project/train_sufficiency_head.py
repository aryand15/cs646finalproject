"""Train or evaluate a claim-level logistic regression on FEVER retrieval scores."""
import argparse
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from label_sufficiency import is_sufficient, write_jsonl


HEAD_IDS = Path(__file__).parent / "reranker/splits/head_pool_ids.txt"
FEATURES = ("max", "first_minus_second", "sum", "count_gt_0.5", "softmax_entropy_nats")
VERIFIABLE = {"SUPPORTS", "REFUTES"}


def json_rows(path):
    with path.open(encoding="utf-8") as source:
        for line_no, line in enumerate(source, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_no}: invalid JSON") from exc


def score_features(scores):
    """Scores must be in descending order. Shift by the maximum for stable softmax."""
    s = np.asarray(scores, dtype=np.float64)
    weights = np.exp(s - s[0])
    p = weights[weights > 0] / weights.sum()
    return [s[0], s[0] - s[1], s.sum(), np.count_nonzero(s > 0.5), -(p @ np.log(p))]


@dataclass
class Example:
    claim_id: str
    verdict: str
    top_ids: list
    features: list
    target: int


def build_examples(candidates, scores, k):
    if not 2 <= k <= 100:
        raise ValueError("k must be between 2 and 100 for the score-gap feature")
    by_claim = defaultdict(dict)
    for row in json_rows(scores):
        cid, doc = str(row["claim_id"]), row["doc_id"]
        score = float(row["score"])
        if doc in by_claim[cid] or not math.isfinite(score):
            raise ValueError(f"{scores}: duplicate or nonfinite score for {cid}, {doc}")
        by_claim[cid][doc] = score

    examples = []
    seen = set()
    for claim in json_rows(candidates):
        cid = str(claim["claim_id"])
        if cid in seen:
            raise ValueError(f"{candidates}: duplicate claim {cid}")
        seen.add(cid)
        docs = [d["doc_id"] for d in claim["candidates"]]
        values = by_claim.pop(cid, {})
        if len(docs) != 100 or len(set(docs)) != 100 or values.keys() != set(docs):
            raise ValueError(f"Expected 100 distinct, fully scored candidates for claim {cid}")
        verdict = claim["label"]
        if verdict not in VERIFIABLE and verdict != "NOT ENOUGH INFO":
            raise ValueError(f"Unexpected FEVER label {verdict!r} for {cid}")
        top = sorted(docs, key=lambda doc: (-values[doc], doc))[:k]
        features = score_features([values[doc] for doc in top])
        target = int(is_sufficient(top, claim["gold_sets"], k))
        examples.append(Example(cid, verdict, top, features, target))
    if by_claim:
        raise ValueError(f"{scores}: scores for {len(by_claim)} claims absent from candidates")
    if not examples:
        raise ValueError(f"{candidates}: no claims")
    return examples


def label_counts(y):
    positives = int(np.sum(y))
    return {"claims": len(y), "sufficient": positives, "insufficient": len(y) - positives}


def train(args):
    rows = build_examples(args.candidates, args.scores, args.k)
    ids = {r.claim_id for r in rows}
    if ids != set(HEAD_IDS.read_text().split()):
        raise ValueError("Training claims must match head_pool_ids.txt exactly")
    X = [r.features for r in rows]
    y = [r.target for r in rows]
    pipeline = make_pipeline(StandardScaler(), LogisticRegression(C=1, solver="lbfgs", max_iter=1000))
    pipeline.fit(X, y)
    counts = {"all": label_counts(y),
              "verifiable": label_counts([r.target for r in rows if r.verdict in VERIFIABLE])}
    artifact = dict(pipeline=pipeline, method=args.method, k=args.k, features=FEATURES,
                    threshold=0.5, training_ids=sorted(ids), training_counts=counts,
                    sklearn_version=sklearn.__version__)
    args.model.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.model.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        joblib.dump(artifact, tmp_path)
        restored = joblib.load(tmp_path)
        np.testing.assert_array_equal(restored["pipeline"].predict_proba(X), pipeline.predict_proba(X))
        tmp_path.replace(args.model)
    finally:
        tmp_path.unlink(missing_ok=True)
    print(f"{args.method} saved to {args.model}\n{json.dumps(counts, indent=2)}")


def metrics(y, predicted):
    per_class = f1_score(y, predicted, labels=[0, 1], average=None, zero_division=0)
    return dict(**label_counts(y), macro_f1=float(per_class.mean()),
                f1_insufficient=float(per_class[0]), f1_sufficient=float(per_class[1]))


def evaluate(args):
    artifact = joblib.load(args.model)
    if artifact["features"] != FEATURES:
        raise ValueError("Saved model and evaluator have different score features")
    rows = build_examples(args.candidates, args.scores, artifact["k"])
    if set(artifact["training_ids"]).intersection(r.claim_id for r in rows):
        raise ValueError("Evaluation claims overlap model training claims")
    prob = artifact["pipeline"].predict_proba([r.features for r in rows])[:, 1]
    predicted = (prob > artifact["threshold"]).astype(int)
    y = np.array([r.target for r in rows])
    verifiable = np.array([r.verdict in VERIFIABLE for r in rows])
    if not verifiable.any():
        raise ValueError("Evaluation contains no verifiable FEVER claims")
    summary = dict(method=artifact["method"], k=artifact["k"], threshold=artifact["threshold"],
                   all=metrics(y, predicted), verifiable=metrics(y[verifiable], predicted[verifiable]))
    predictions = [
        dict(claim_id=r.claim_id, fever_label=r.verdict, ranked_doc_ids=r.top_ids,
             sufficiency_label=r.target, probability_sufficient=float(p), predicted_label=int(label))
        for r, p, label in zip(rows, prob, predicted)
    ]
    write_jsonl(args.output_dir / "predictions.jsonl", predictions)
    report = json.dumps(summary, indent=2)
    (args.output_dir / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train", help="Fit a head using the fixed 6k training pool")
    test = commands.add_parser("evaluate", help="Generate held-out predictions and binary F1 metrics")
    for sub in (fit, test):
        sub.add_argument("--candidates", type=Path, required=True)
        sub.add_argument("--scores", type=Path, required=True)
        sub.add_argument("--model", type=Path, required=True)
    fit.add_argument("--method", required=True, choices=("bm25", "reranker", "dpr", "nli_base"))
    fit.add_argument("--k", type=int, required=True)
    test.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        (train if args.command == "train" else evaluate)(args)
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
