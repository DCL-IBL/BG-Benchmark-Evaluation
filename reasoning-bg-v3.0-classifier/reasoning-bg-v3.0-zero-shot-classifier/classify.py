"""Classify Reasoning-BG questions by the cognitive operation needed to reach the correct answer.

One question per prompt (text, question, four options, correct answer), greedy decoding,
the model's chat template with thinking off, 8-bit LLM.int8 by default.
Model loading, the chat template and output cleaning are the same as in run_reasoning_bg.py.

The labels are written to labels.tsv one question at a time; a stopped run continues
where it stopped when started again with the same --output.
"""
import argparse
import csv
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from run_reasoning_bg import (PRECISION, cached_commit, clean_output, encode, fingerprint,
                              load_model, load_tokenizer, stop_token_ids, versions)



PROMPT = """You will classify a multiple-choice reading-comprehension question by the cognitive operation needed to get from the TEXT to the CORRECT ANSWER. The text and question are in Bulgarian.

Categories:
PARAPHRASE – The correct answer restates information from the text in different words and sentence structure, without changing its meaning.
GENERALISATION – The correct answer combines information, often from different parts of the text, and replaces specific concepts with a broader term that covers them.
INFERENCE – The correct answer is a statement that is not given in the text but necessarily follows from what the text says.
CAUSAL – The correct answer supplies the missing link that explains how one fact stated in the text leads to another.
CALCULATION – The correct answer is obtained through one or more arithmetic operations on figures given in the text.
OTHER – None of the categories above fits.

Rules:
- Compare the CORRECT ANSWER with the TEXT. Ignore the wrong options except to understand the question.
- Do not judge whether the answer is right; it is correct.
- Give one category, or two if the question clearly requires two operations. Put the main one first.
- If you choose OTHER, write OTHER followed by a colon and a short title for a new category (two to four words, no definition), e.g. OTHER: Sequence of events.
- Reply with UP TO TWO category names only, separated by a comma, in capital letters, and nothing else.

TEXT:
{text}

QUESTION:
{question}

OPTIONS:
A) {A}
B) {B}
C) {C}
D) {D}

CORRECT ANSWER: {correct}) {correct_option}

CATEGORY:"""

FIELDS = ["file", "question_no", "id", "version", "in_run_2812", "correct", "label1", "label2",
          "other_title", "valid", "prompt_tokens", "answer", "raw_output"]


def load_items(data_dir):
    meta = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    items, files = [], []
    for entry in meta:
        t_path = data_dir / "texts" / entry["filenameText"]
        q_path = data_dir / "questions" / entry["filenameQuestions"]
        files += [t_path, q_path]
        text = t_path.read_text(encoding="utf-8").strip()
        with open(q_path, encoding="utf-8", newline="") as f:
            for i, row in enumerate(csv.DictReader(f, delimiter="\t"), 1):
                if row["correct"] not in ("A", "B", "C", "D") or not all(row[k] for k in ("question", "A", "B", "C", "D")):
                    sys.exit(f"{q_path.name}, question {i}: empty field or invalid key")
                items.append({"file": entry["filenameText"], "question_no": i, "text": text, **row})
    return meta, items, files


def build_prompt(item):
    return PROMPT.format(text=item["text"], question=item["question"], A=item["A"], B=item["B"],
                         C=item["C"], D=item["D"], correct=item["correct"],
                         correct_option=item[item["correct"]])


LABEL_RE = re.compile(r"[\s*]*(PARAPHRASE|GENERALI[SZ]ATION|INFERENCE|CAUSAL|CALCULATION|OTHER)"
                      r"(?:\s*:\s*([^,\n]*?))?[\s*]*(?:,|\n|$)", re.IGNORECASE)


def parse_labels(answer):
    """Up to two categories, separated by a comma; OTHER carries a title after a colon.
    Returns label1, label2, OTHER title, valid (1 if the whole reply follows the format)."""
    s = answer.strip().rstrip(".").strip()
    pos, labels, title = 0, [], ""
    while pos < len(s):
        m = LABEL_RE.match(s, pos)
        if not m or m.end() == pos:
            break
        name = m.group(1).upper().replace("GENERALIZATION", "GENERALISATION")
        labels.append(name)
        if name == "OTHER":
            title = (m.group(2) or "").strip().rstrip(".")
        pos = m.end()
    valid = (pos >= len(s) and 1 <= len(labels) <= 2 and len(set(labels)) == len(labels)
             and ("OTHER" not in labels or bool(title)))
    if not labels:
        labels = [s[:40]]
    labels = (labels + ["", ""])[:2]
    return labels[0], labels[1], title, int(valid)


def main():
    p = argparse.ArgumentParser(description="Classify Reasoning-BG questions with a chat model.")
    p.add_argument("--model", default="google/gemma-4-31B-it")
    p.add_argument("--revision", default=None)
    p.add_argument("--data", default="data/reasoning-bg-latest-158texts")
    p.add_argument("--output", default="results")
    p.add_argument("--precision", default="8bit", choices=list(PRECISION))
    p.add_argument("--max-new-tokens", type=int, default=40)
    p.add_argument("--limit", type=int, default=None, help="classify only the first N questions (trial)")
    p.add_argument("--dry-run", action="store_true", help="check the data and save a prompt, without the model")
    args = p.parse_args()

    data_dir = Path(args.data)
    meta, items, files = load_items(data_dir)
    if args.limit:
        items = items[:args.limit]
    fp = fingerprint(data_dir, files)
    print(f"Data: {len(meta)} texts, {len(items)} questions | fingerprint {fp[:12]}", flush=True)

    out_dir = Path(args.output) / args.model.replace("/", "__") / f"{args.precision}__classify__{len(meta)}texts"
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer, chat_template = load_tokenizer(args.model, args.revision)
    first = encode(tokenizer, chat_template, build_prompt(items[0]))
    (out_dir / "prompt_example.txt").write_text(tokenizer.decode(first["input_ids"][0], skip_special_tokens=False),
                                                encoding="utf-8")
    longest = max(len(tokenizer(build_prompt(it))["input_ids"]) for it in items[:: max(1, len(items) // 200)])
    print(f"Prompt tokens (sample): up to about {longest}", flush=True)
    if args.dry_run:
        print("Dry run: prompt saved to", out_dir / "prompt_example.txt")
        return

    import torch
    model = load_model(args.model, args.precision, args.revision)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    stop_ids = stop_token_ids(model, tokenizer)

    labels_path = out_dir / "labels.tsv"
    done = set()
    if labels_path.exists():
        with open(labels_path, encoding="utf-8", newline="") as f:
            done = {(r["file"], int(r["question_no"])) for r in csv.DictReader(f, delimiter="\t")}
        print(f"Continuing: {len(done)} questions already classified", flush=True)
    new_file = not labels_path.exists()
    fh = open(labels_path, "a", encoding="utf-8", newline="")
    writer = csv.DictWriter(fh, fieldnames=FIELDS, delimiter="\t")
    if new_file:
        writer.writeheader()

    start = time.time()
    for k, item in enumerate(items, 1):
        if (item["file"], item["question_no"]) in done:
            continue
        inputs = encode(tokenizer, chat_template, build_prompt(item)).to(model.device)
        n_in = inputs["input_ids"].shape[-1]
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, temperature=None,
                                 top_p=None, top_k=None, pad_token_id=pad_id, eos_token_id=stop_ids)
        raw = tokenizer.decode(out[0][n_in:], skip_special_tokens=False)
        answer = clean_output(raw)
        l1, l2, title, valid = parse_labels(answer)
        writer.writerow({"file": item["file"], "question_no": item["question_no"], "id": item.get("id", ""),
                         "version": item.get("version", ""), "in_run_2812": item.get("in_run_2812", ""),
                         "correct": item["correct"], "label1": l1, "label2": l2, "other_title": title,
                         "valid": valid, "prompt_tokens": n_in, "answer": answer.replace("\n", "\\n"),
                         "raw_output": raw.replace("\n", "\\n")})
        fh.flush()
        print(f"[classify {k}/{len(items)}] {item['file']} q{item['question_no']}: {answer.replace(chr(10), ' ')}"
              + ("" if valid else "   (INVALID)"), flush=True)
        del inputs, out
    fh.close()

    with open(labels_path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    count = Counter(r["label1"] for r in rows)
    summary = {
        "model": args.model, "commit": cached_commit(args.model, args.revision),
        "data": {"folder": str(data_dir.resolve()), "texts": len(meta), "questions": len(items), "sha256": fp},
        "settings": {"precision": PRECISION[args.precision], "decoding": "greedy", "chat_template": True,
                     "thinking": False, "max_new_tokens": args.max_new_tokens, "prompt": PROMPT},
        "versions": versions(),
        "results": {"classified": len(rows), "valid": sum(int(r["valid"]) for r in rows),
                    "first_label": dict(count.most_common()),
                    "two_labels": sum(1 for r in rows if r["label2"]),
                    "other_titles": dict(Counter(r["other_title"] for r in rows if r["other_title"]).most_common())},
        "generation_time_s_this_session": round(time.time() - start, 1),
        "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== {args.model} | classify ===\nQuestions: {len(rows)}, valid replies: {summary['results']['valid']}")
    print("First label:", dict(count.most_common()))
    print("Saved to", out_dir, flush=True)


if __name__ == "__main__":
    main()
