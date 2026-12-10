"""Shared input format for NLI scoring and reranker training.

The NLI premise is "Title: sentence" when a title exists (FEVER), otherwise the sentence
exactly as given (AVeriTeC has empty titles, so its inputs are unchanged). For FEVER,
Penn Treebank bracket tokens such as -LRB- are turned back into brackets.
Training (reranker/) and scoring (score_nli.py) both call premise(), so the fine-tuned
model sees the same input format at test time that it was trained on.
"""
import re

PTB = {"-LRB-": "(", "-RRB-": ")", "-LSB-": "[", "-RSB-": "]",
       "-LCB-": "{", "-RCB-": "}", "-COLON-": ":"}
_PTB_RE = re.compile("|".join(map(re.escape, PTB)))


def clean(s):
    s = _PTB_RE.sub(lambda m: PTB[m.group()], s)
    s = re.sub(r"([(\[{])\s+", r"\1", s)
    return re.sub(r"\s+([)\]}])", r"\1", s).strip()


def premise(title, text):
    if not title:
        return text  # AVeriTeC: input left exactly as before
    return f"{clean(title.replace('_', ' '))}: {clean(text)}"
