"""Field-only SummEval builder. Reads a paired SummEval release and writes
summeval_fields.jsonl carrying ONLY: uid, article_id, system_id, the expert
consistency scores, the crowd (turker) consistency scores, and a canonical
prompt hash (phash). It carries NO article or summary text.

The paired source used here is the Hugging Face dataset
KnutJaegersberg/summeval_pairs at commit
bdd83ca3b139f959e3ca12987fb2b111bfa21abd, whose source articles are
CNN/DailyMail. The phash is computed with the exact PROMPT and the
article[:4000] truncation used by the experiments, so the offline runs reach
the judge cache by phash without the source text. PROMPT and prompt_hash are
imported from the sibling modules so the hash matches what the experiments
compute; run with the fgppi directory on PYTHONPATH.

Usage: python3 summeval_build.py <input.jsonl> <output.jsonl>
"""
import json
import sys

from exp9_summeval import PROMPT
from judge_cache import prompt_hash


def build(inp):
    items = []
    with open(inp) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if not r.get("expert_annotations") or not r.get("turker_annotations"):
                continue
            prompt = PROMPT.format(article=r["text"][:4000], summary=r["decoded"])
            items.append({
                "uid": f'{r["id"]}::{r["model_id"]}',
                "article_id": r["id"],
                "system_id": r["model_id"],
                "expert": [a["consistency"] for a in r["expert_annotations"]],
                "turker": [a["consistency"] for a in r["turker_annotations"]],
                "phash": prompt_hash(prompt),
            })
    items.sort(key=lambda x: x["uid"])
    return items


if __name__ == "__main__":
    rows = build(sys.argv[1])
    with open(sys.argv[2], "w") as out:
        for it in rows:
            out.write(json.dumps(it) + "\n")
