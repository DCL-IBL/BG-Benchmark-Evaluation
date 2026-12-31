"""Run a chat model (default: microsoft/phi-4) on Reasoning-BG, a Bulgarian
multiple-choice reading-comprehension benchmark.

Keeps the April 2026 settings (8-bit bitsandbytes, the April prompt, sampling with
temperature 0.7 and top_p 0.9, at most 20 new tokens) and adds:
- the model's own chat template;
- a standard answer rule: the answer letter is the first stand-alone letter A-D;
- one sample per question by default (--samples; the April models used 3 and report the first);
- a greedy run and a run without the text (control);
- baselines (random, longest option, most frequent key) and a full record of each run.

Data format: <data>/metadata.json, <data>/texts/*.txt and <data>/questions/*.tsv
(columns: question, A, B, C, D, correct).
"""
import argparse
import copy
import csv
import hashlib
import json
import logging
import re
import statistics
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


class ShowOnce(logging.Filter):
    # bitsandbytes logs the same cast warning at every step; keep the first one only.
    def __init__(self):
        super().__init__()
        self.seen = set()

    def filter(self, record):
        msg = record.getMessage()
        if msg in self.seen:
            return False
        self.seen.add(msg)
        return True


logging.getLogger("bitsandbytes.autograd._functions").addFilter(ShowOnce())

INSTRUCTION_TEXT = (
    "Ще получиш текст, последван от въпрос с четири отговора. "
    "Само един от отговорите (A, B, C, D) е верен. "
    "Посочи верния отговор чрез буквата преди него, например A. "
    "Не включвай нищо друго в отговора. "
    "Само първите {n} токъна от отговора ти ще бъдат разгледани.\n"
)
INSTRUCTION_NO_TEXT = (
    "Ще получиш въпрос с четири отговора. "
    "Само един от отговорите (A, B, C, D) е верен. "
    "Посочи верния отговор чрез буквата преди него, например A. "
    "Не включвай нищо друго в отговора. "
    "Само първите {n} токъна от отговора ти ще бъдат разгледани.\n"
)
REMINDER = "Отговори само с една буква: A, B, C или D."

PRECISION = {
    "8bit": "bitsandbytes 8-bit (LLM.int8), other weights in bfloat16",
    "bf16": "bfloat16, no quantisation",
}
# Runs: decoding, whether the text is given, and whether several samples are drawn
RUNS = {
    "april": {"decoding": dict(do_sample=True, temperature=0.7, top_p=0.9), "text": True, "sampled": True},
    "greedy": {"decoding": dict(do_sample=False, temperature=None, top_p=None, top_k=None), "text": True, "sampled": False},
    "notext": {"decoding": dict(do_sample=False, temperature=None, top_p=None, top_k=None), "text": False, "sampled": False},
}

LETTERS = {"A": "A", "B": "B", "C": "C", "D": "D",
           "А": "A", "В": "B", "С": "C", "Д": "D"}
SINGLE_RE = re.compile(r"[\s*_(\[]*([ABCDАВСД])[\s*_.):\]]*", re.IGNORECASE)
FIRST_LETTER_RE = re.compile(r"(?<![A-Za-z])[ABCD](?![A-Za-z])")
SPECIAL_RE = re.compile(r"<\|?[A-Za-z_]+\|?>")
# Tokens that end a model turn; generation stops at any of them and the answer is cut there.
END_OF_TURN = ["<end_of_turn>", "<turn|>", "<|im_end|>", "<|eot_id|>", "<eos>"]


# ---------- data ----------

def load_items(data_dir, limit=None):
    meta = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    if limit:
        meta = meta[:limit]
    items, files = [], []
    for entry in meta:
        text_path = data_dir / "texts" / entry["filenameText"]
        q_path = data_dir / "questions" / entry["filenameQuestions"]
        files += [text_path, q_path]
        text = text_path.read_text(encoding="utf-8").strip()
        with open(q_path, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        if not rows:
            raise ValueError(f"No questions in {q_path}")
        for i, row in enumerate(rows, 1):
            fields = {k: (row.get(k) or "").strip() for k in ("question", "A", "B", "C", "D", "correct")}
            if not all(fields.values()) or fields["correct"] not in ("A", "B", "C", "D"):
                raise ValueError(f"{q_path.name}, question {i}: empty field or invalid key {fields['correct']!r}")
            items.append({"file": entry["filenameText"], "question_no": i, "text": text, **fields})
    return meta, items, files


def fingerprint(data_dir, files):
    h = hashlib.sha256()
    for p in [data_dir / "metadata.json"] + files:
        h.update(str(p.relative_to(data_dir)).encode("utf-8"))
        h.update(p.read_bytes())
    return h.hexdigest()


def load_exclude(path):
    if not path:
        return set()
    with open(path, encoding="utf-8", newline="") as f:
        return {(r["file"], int(r["question_no"])) for r in csv.DictReader(f, delimiter="\t")}


def pct(a, b):
    return round(100.0 * a / b, 2) if b else 0.0


def baselines(items):
    n = len(items)
    longest = sum(max("ABCD", key=lambda L: len(it[L])) == it["correct"] for it in items)
    keys = Counter(it["correct"] for it in items)
    letter, count = keys.most_common(1)[0]
    return {
        "random": 25.0,
        "longest_option": pct(longest, n),
        f"always_{letter}": pct(count, n),
        "key_distribution": {L: keys.get(L, 0) for L in "ABCD"},
        "note": "longest option by characters; for ties the first option is taken",
    }


# ---------- prompts and answers ----------

def build_prompt(item, with_text, max_new_tokens):
    if with_text:
        prompt = INSTRUCTION_TEXT.format(n=max_new_tokens) + "Текст:\n" + item["text"] + "\n"
    else:
        prompt = INSTRUCTION_NO_TEXT.format(n=max_new_tokens)
    prompt += (
        "Въпросът е:\n--- ВЪПРОС ---\n"
        f"Q: {item['question']}\n"
        f"A: {item['A']}\n"
        f"B: {item['B']}\n"
        f"C: {item['C']}\n"
        f"D: {item['D']}\n\n"
    )
    return prompt + REMINDER


def encode(tokenizer, chat_template, prompt):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        chat_template=chat_template,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    )


def clean_output(raw):
    # Gemma 4 writes an (empty) thought block before the answer even with thinking off.
    text = raw.rsplit("<channel|>", 1)[-1]
    for token in END_OF_TURN:
        text = text.split(token, 1)[0]
    text = SPECIAL_RE.sub(" ", text)
    text = re.sub(r"^\s*thought\b", "", text)
    return text.strip()


def is_single_letter(answer):
    return SINGLE_RE.fullmatch(answer) is not None


def answer_letter(answer):
    """The answer itself if it is one letter (Latin or Cyrillic look-alike),
    otherwise the first stand-alone Latin letter A-D in the answer."""
    m = SINGLE_RE.fullmatch(answer)
    if m:
        return LETTERS[m.group(1).upper()]
    m = FIRST_LETTER_RE.search(answer)
    return m.group(0) if m else ""


# ---------- model ----------

def load_tokenizer(model_id, revision=None):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    chat_template = None
    if not tokenizer.chat_template:
        from transformers import AutoProcessor
        chat_template = getattr(AutoProcessor.from_pretrained(model_id, revision=revision), "chat_template", None)
        if not chat_template:
            sys.exit(f"No chat template found for {model_id}")
    return tokenizer, chat_template


def load_model(model_id, precision, revision=None, attn=None):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    kwargs = dict(device_map="auto", dtype=torch.bfloat16, revision=revision)
    if attn:
        kwargs["attn_implementation"] = attn
    if precision == "8bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    except ValueError:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    model.eval()
    return model


def stop_token_ids(model, tokenizer):
    ids = model.generation_config.eos_token_id
    ids = [] if ids is None else (list(ids) if isinstance(ids, (list, tuple)) else [ids])
    vocab = tokenizer.get_vocab()
    for token in END_OF_TURN:
        if token in vocab and vocab[token] not in ids:
            ids.append(vocab[token])
    return ids


def cached_commit(model_id, revision):
    # The commit the cached model belongs to, from the Hugging Face cache (refs/<branch>).
    from huggingface_hub import constants
    ref = Path(constants.HF_HUB_CACHE) / ("models--" + model_id.replace("/", "--")) / "refs" / (revision or "main")
    try:
        return ref.read_text().strip() or None
    except OSError:
        return None


def effective_generation(model, decoding, max_new_tokens, n_samples):
    g = copy.deepcopy(model.generation_config)
    g.update(**decoding, max_new_tokens=max_new_tokens, num_return_sequences=n_samples)
    keys = ["do_sample", "temperature", "top_p", "top_k", "min_p", "repetition_penalty",
            "max_new_tokens", "num_return_sequences"]
    return {k: getattr(g, k, None) for k in keys}


def delete_from_cache(model_id):
    from huggingface_hub import scan_cache_dir
    info = scan_cache_dir()
    revisions = [r.commit_hash for repo in info.repos if repo.repo_id == model_id for r in repo.revisions]
    if revisions:
        strategy = info.delete_revisions(*revisions)
        print(f"Deleting {model_id} from the cache ({strategy.expected_freed_size_str})")
        strategy.execute()


def versions():
    import importlib
    out = {}
    for name in ("torch", "transformers", "accelerate", "bitsandbytes"):
        try:
            out[name] = importlib.import_module(name).__version__
        except Exception:
            out[name] = "not installed"
    return out


# ---------- one run ----------

def accuracy_stats(rows, n_samples, keep=lambda r: True, field="is_correct"):
    per_sample = []
    for s in range(1, n_samples + 1):
        rs = [r for r in rows if r["sample"] == s and keep(r)]
        per_sample.append(pct(sum(r[field] for r in rs), len(rs)))
    questions = len([r for r in rows if r["sample"] == 1 and keep(r)])
    return {
        "per_sample": per_sample,
        "mean": round(statistics.mean(per_sample), 2),
        "sd": round(statistics.stdev(per_sample), 2) if n_samples > 1 else 0.0,
        "min": min(per_sample),
        "max": max(per_sample),
        "questions": questions,
    }


def run_one(run_name, model, tokenizer, chat_template, items, args, out_dir, base_info):
    import torch
    from transformers import set_seed

    spec = RUNS[run_name]
    n_samples = args.samples if spec["sampled"] else 1
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    stop_ids = stop_token_ids(model, tokenizer)
    run_dir = out_dir / run_label(args, run_name, base_info["data"]["texts"])
    run_dir.mkdir(parents=True, exist_ok=True)

    first = encode(tokenizer, chat_template, build_prompt(items[0], spec["text"], args.max_new_tokens))
    (run_dir / "prompt_example.txt").write_text(
        tokenizer.decode(first["input_ids"][0], skip_special_tokens=False), encoding="utf-8")

    set_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    rows = []
    start = time.time()
    for k, item in enumerate(items, 1):
        inputs = encode(tokenizer, chat_template, build_prompt(item, spec["text"], args.max_new_tokens)).to(model.device)
        prompt_len = inputs["input_ids"].shape[-1]
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                    num_return_sequences=n_samples, pad_token_id=pad_id,
                                    eos_token_id=stop_ids, **spec["decoding"])
        preds = []
        for s in range(n_samples):
            raw = tokenizer.decode(output[s][prompt_len:], skip_special_tokens=False)
            answer = clean_output(raw)
            letter = answer_letter(answer)
            preds.append(letter or "-")
            rows.append({
                "file": item["file"],
                "question_no": item["question_no"],
                "sample": s + 1,
                "correct": item["correct"],
                "predicted": letter,
                "is_correct": int(letter == item["correct"]),
                "single_letter": int(is_single_letter(answer)),
                "excluded": int((item["file"], item["question_no"]) in args.exclude_set),
                "prompt_tokens": prompt_len,
                "answer": answer.replace("\n", "\\n"),
                "raw_output": raw.replace("\n", "\\n"),
            })
        print(f"[{run_name} {k}/{len(items)}] {item['file']} q{item['question_no']}: "
              f"gold={item['correct']} pred={','.join(preds)}", flush=True)
        del inputs, output
    elapsed = time.time() - start

    with open(run_dir / "answers.tsv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    for r in rows:
        r["correct_and_single"] = r["is_correct"] * r["single_letter"]
    results = {
        "accuracy": accuracy_stats(rows, n_samples),
        "accuracy_single_letter_answers_only": accuracy_stats(rows, n_samples, field="correct_and_single"),
        "single_letter_answers_pct": pct(sum(r["single_letter"] for r in rows), len(rows)),
        "no_letter_found": sum(r["predicted"] == "" for r in rows),
    }
    first = [r for r in rows if r["sample"] == 1]
    results["first_sample"] = {
        "accuracy": pct(sum(r["is_correct"] for r in first), len(first)),
        "single_letter_answers_pct": pct(sum(r["single_letter"] for r in first), len(first)),
        "no_letter_found": sum(r["predicted"] == "" for r in first),
        "questions": len(first),
    }
    if args.exclude_set:
        results["accuracy_without_excluded"] = accuracy_stats(rows, n_samples, keep=lambda r: not r["excluded"])

    per_text = {}
    for r in rows:
        t = per_text.setdefault(r["file"], [0, 0])
        t[0] += r["is_correct"]
        t[1] += 1

    summary = {
        **base_info,
        "run": run_name,
        "settings": {
            "precision": PRECISION[args.precision],
            "attention": args.attn or "library default",
            "stop_tokens": [tokenizer.convert_ids_to_tokens(i) for i in stop_ids],
            "chat_template": True,
            "thinking": False,
            "text_given": spec["text"],
            "samples_per_question": n_samples,
            "seed": args.seed,
            "generation": effective_generation(model, spec["decoding"], args.max_new_tokens, n_samples),
            "answer_rule": "the answer itself if it is a single letter (Latin or Cyrillic look-alike), "
                           "otherwise the first stand-alone Latin letter A-D; no letter = wrong",
            "prompt": "April prompt in one user message, plus the line: " + REMINDER,
        },
        "results": results,
        "per_text_all_samples": {k: {"correct": v[0], "answers": v[1]} for k, v in per_text.items()},
        "generation_time_s": round(elapsed, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 1) if torch.cuda.is_available() else 0,
        "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    acc = results["accuracy"]
    spread = f" ± {acc['sd']} (samples: {acc['per_sample']})" if n_samples > 1 else ""
    print(f"\n=== {args.model} | {args.precision} | {run_name} ===")
    print(f"Questions: {acc['questions']}, accuracy: {acc['mean']}%{spread}")
    print(f"Single-letter answers: {results['single_letter_answers_pct']}%, no letter found: {results['no_letter_found']}")
    if n_samples > 1:
        f1 = results["first_sample"]
        print(f"First sample: accuracy {f1['accuracy']}%, single-letter answers {f1['single_letter_answers_pct']}%, "
              f"no letter found: {f1['no_letter_found']}")
    print("Saved to", run_dir, "\n", flush=True)
    return summary


def run_label(args, run_name, n_texts):
    return f"{args.precision}__{run_name}__{n_texts}texts"


# ---------- main ----------

def main():
    parser = argparse.ArgumentParser(description="Run a chat model on Reasoning-BG.")
    parser.add_argument("--model", default="microsoft/phi-4", help="Hugging Face model id")
    parser.add_argument("--revision", default=None, help="model revision (branch, tag or commit); default: main")
    parser.add_argument("--data", default="data/reasoning-bg-June2026",
                        help="folder with metadata.json, texts/ and questions/")
    parser.add_argument("--output", default="results", help="folder for the results")
    parser.add_argument("--runs", nargs="+", default=["april", "greedy", "notext"], choices=list(RUNS),
                        help="april: sampling T 0.7, top_p 0.9 (several samples); greedy; notext: greedy without the text")
    parser.add_argument("--samples", type=int, default=1,
                        help="samples per question in the april run (the April models used 3)")
    parser.add_argument("--precision", default="8bit", choices=list(PRECISION))
    parser.add_argument("--attn", default=None,
                        help="attention implementation (default: the library's)")
    parser.add_argument("--max-new-tokens", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="use only the first N texts of metadata.json")
    parser.add_argument("--exclude", default=None,
                        help="TSV (columns file, question_no) of questions to report separately, e.g. wrong keys")
    parser.add_argument("--dry-run", action="store_true", help="save the prompts and baselines without loading the model")
    parser.add_argument("--delete-model-after", action="store_true", help="delete the model from the cache at the end")
    args = parser.parse_args()
    args.exclude_set = load_exclude(args.exclude)

    data_dir = Path(args.data)
    meta, items, files = load_items(data_dir, args.limit)
    out_dir = Path(args.output) / args.model.replace("/", "__")
    out_dir.mkdir(parents=True, exist_ok=True)

    base_info = {
        "model": args.model,
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "data": {
            "folder": str(data_dir.resolve()),
            "texts": len(meta),
            "questions": len(items),
            "sha256": fingerprint(data_dir, files),
            "excluded_questions_listed": len(args.exclude_set),
        },
        "baselines": baselines(items),
        "versions": versions(),
    }
    print(f"Data: {len(meta)} texts, {len(items)} questions")
    print("Baselines:", json.dumps(base_info["baselines"], ensure_ascii=False))

    tokenizer, chat_template = load_tokenizer(args.model, args.revision)
    if args.dry_run:
        for run_name in args.runs:
            run_dir = out_dir / run_label(args, run_name, len(meta))
            run_dir.mkdir(parents=True, exist_ok=True)
            enc = encode(tokenizer, chat_template, build_prompt(items[0], RUNS[run_name]["text"], args.max_new_tokens))
            text = tokenizer.decode(enc["input_ids"][0], skip_special_tokens=False)
            (run_dir / "prompt_example.txt").write_text(text, encoding="utf-8")
            print(f"\n--- {run_name}: first prompt ({enc['input_ids'].shape[-1]} tokens), start and end ---")
            print(text[:250] + "\n...\n" + text[-250:])
            lengths = [encode(tokenizer, chat_template, build_prompt(it, RUNS[run_name]["text"], args.max_new_tokens))
                       ["input_ids"].shape[-1] for it in items]
            limit = getattr(tokenizer, "model_max_length", None)
            limit_txt = f"; the tokenizer's limit is {limit}" if limit and limit < 10 ** 7 else ""
            print(f"Prompt tokens: longest {max(lengths)}, mean {statistics.mean(lengths):.0f}{limit_txt}")
        return

    import torch
    model = load_model(args.model, args.precision, args.revision, args.attn)
    print("Model loaded:", args.model, "|", PRECISION[args.precision])
    base_info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    base_info["model_revision"] = (getattr(model.config, "_commit_hash", None)
                                   or cached_commit(args.model, args.revision) or args.revision or "main")
    print("Model revision:", base_info["model_revision"])

    done = [run_one(run_name, model, tokenizer, chat_template, items, args, out_dir, base_info)
            for run_name in args.runs]

    print(f"=== {args.model} | {PRECISION[args.precision]} | {len(meta)} texts, {len(items)} questions ===")
    print("First sample (for the sampled run) and, for comparison, the mean of all samples:")
    print("| Run | Accuracy (%) | Single-letter answers (%) | No letter found | Mean ± SD of all samples (%) |")
    print("|---|---|---|---|---|")
    for s in done:
        f1, acc = s["results"]["first_sample"], s["results"]["accuracy"]
        spread = f"{acc['mean']:.2f} ± {acc['sd']:.2f}" if s["settings"]["samples_per_question"] > 1 else "–"
        print(f"| {s['run']} | {f1['accuracy']:.2f} | {f1['single_letter_answers_pct']:.2f} | {f1['no_letter_found']} | {spread} |")
    b = base_info["baselines"]
    print(f"Baselines: random 25%, longest option {b['longest_option']}%, "
          + ", ".join(f"{k} {v}%" for k, v in b.items() if k.startswith("always_")))

    del model
    if args.delete_model_after:
        delete_from_cache(args.model)


if __name__ == "__main__":
    main()
