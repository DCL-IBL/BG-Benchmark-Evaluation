"""Run a reasoning model on Reasoning-BG with its thinking (reasoning) step switched on, using vLLM.

The data, the prompt and the answer rule are those of run_reasoning_bg.py (imported from it), so the
results compare directly with the runs without thinking. What differs:
- the model thinks before it answers (enable_thinking=True; gpt-oss: reasoning effort medium);
- decoding uses the model's own recommended settings (temperature, top_p, top_k from its
  generation_config.json; a fixed table only where that file gives none), with a fixed seed;
- at most --max-tokens new tokens per question (thinking + answer); if the model has not finished
  thinking by then, the question counts as wrong and is marked "cut off";
- the answer is the text after the end of the thinking step; the thinking itself is kept in
  thinking.jsonl.gz.
Results are written in chunks, so a stopped run continues where it stopped.

    python run_thinking.py --model Qwen/Qwen3.8-27B --runs text notext --data data/reasoning-bg-v3.0
"""
import argparse
import gzip
import hashlib
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import run_reasoning_bg as r

r.END_OF_TURN.extend(["<\uff5cend\u2581of\u2581sentence\uff5c>", "</s>", "<|return|>", "<|end|>"])

RUNS = {"text": True, "notext": False}

# Used only where the model's generation_config.json gives no temperature.
FALLBACK_SAMPLING = {
    "deepseek-ai/": dict(temperature=0.6, top_p=0.95),
    "Qwen/": dict(temperature=0.6, top_p=0.95, top_k=20),
    "INSAIT-Institute/BgGPT-4": dict(temperature=0.6, top_p=0.95, top_k=20),
    "openai/gpt-oss": dict(temperature=1.0, top_p=1.0),
    "google/gemma-4": dict(temperature=1.0, top_p=0.95, top_k=64),
}


# ---------- thinking and answer ----------

END_OF_THINKING = [
    "<|channel|>final<|message|>",   # gpt-oss
    "</think>",                      # DeepSeek-R1-Distill, Qwen3 type (Qwen3.8, BgGPT-4-Q3.8)
    "<channel|>",                    # Gemma 4 (end of the thought channel)
]


def split_output(raw, finish_reason):
    """(thinking, answer text, state); state is 'complete', 'cut off' or 'no thinking'."""
    for marker in END_OF_THINKING:
        if marker in raw:
            thinking, answer = raw.rsplit(marker, 1)
            return thinking, answer, "complete"
    if finish_reason == "length":
        return raw, "", "cut off"
    return "", raw, "no thinking"


def render(tokenizer, chat_template, model_id, prompt):
    kwargs = {"enable_thinking": True}
    if "gpt-oss" in model_id:
        kwargs = {"reasoning_effort": "medium"}
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], chat_template=chat_template,
        add_generation_prompt=True, tokenize=False, **kwargs)


SAMPLING_KEYS = ("temperature", "top_p", "top_k", "min_p", "repetition_penalty",
                 "presence_penalty", "frequency_penalty")


def sampling_settings(llm, model_id):
    gen_cfg = llm.model_config.get_diff_sampling_param()
    found = {k: gen_cfg[k] for k in SAMPLING_KEYS if k in gen_cfg}
    if "temperature" in found:
        return found, "the model's generation_config.json"
    for prefix, values in FALLBACK_SAMPLING.items():
        if model_id.startswith(prefix):
            return {**found, **values}, \
                "fixed table in run_thinking.py (the model's generation_config.json gives no temperature)"
    sys.exit(f"No recommended sampling settings found for {model_id}")


# ---------- one run ----------

def run_one(run_name, llm, tokenizer, chat_template, items, args, out_dir, base_info, sampling):
    from vllm import SamplingParams

    with_text = RUNS[run_name]
    run_dir = out_dir / f"vllm-{args.dtype}__think-{run_name}__{base_info['data']['texts']}texts"
    run_dir.mkdir(parents=True, exist_ok=True)
    prompts = [render(tokenizer, chat_template, args.model, r.build_prompt(it, with_text, r_max_answer(args)))
               for it in items]
    (run_dir / "prompt_example.txt").write_text(prompts[0], encoding="utf-8")

    params = SamplingParams(n=1, max_tokens=args.max_tokens, seed=args.seed,
                            skip_special_tokens=False, **sampling)
    part_file = run_dir / "partial.jsonl"
    done = {}
    if part_file.exists():
        for line in part_file.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            done[(d["file"], d["question_no"])] = d
        print(f"[{run_name}] continuing: {len(done)} of {len(items)} questions already done", flush=True)

    todo = [i for i, it in enumerate(items) if (it["file"], it["question_no"]) not in done]
    start = time.time()
    with open(part_file, "a", encoding="utf-8") as pf:
        for c in range(0, len(todo), args.chunk):
            idx = todo[c:c + args.chunk]
            outs = llm.generate([prompts[i] for i in idx], params, use_tqdm=False)
            for i, out in zip(idx, outs):
                it = items[i]
                o = out.outputs[0]
                thinking, answer_text, state = split_output(o.text, o.finish_reason)
                answer = r.clean_output(answer_text) if state != "cut off" else ""
                letter = r.answer_letter(answer)
                row = {
                    "file": it["file"], "question_no": it["question_no"], "sample": 1,
                    "correct": it["correct"], "predicted": letter,
                    "is_correct": int(letter == it["correct"]),
                    "single_letter": int(r.is_single_letter(answer)),
                    "thinking": state, "finish_reason": o.finish_reason,
                    "output_tokens": len(o.token_ids), "prompt_tokens": len(out.prompt_token_ids),
                    "answer": answer.replace("\n", "\\n"),
                    "thinking_text": thinking, "raw_end": o.text[-300:],
                }
                done[(it["file"], it["question_no"])] = row
                pf.write(json.dumps(row, ensure_ascii=False) + "\n")
            pf.flush()
            n = len(items) - len(todo) + c + len(idx)
            rows = list(done.values())
            acc = r.pct(sum(x["is_correct"] for x in rows), len(rows))
            cut = sum(x["thinking"] == "cut off" for x in rows)
            mean_tok = statistics.mean(x["output_tokens"] for x in rows)
            mins = (time.time() - start) / 60
            print(f"[{run_name} {n}/{len(items)}] accuracy so far {acc}% | cut off {cut} | "
                  f"mean tokens {mean_tok:.0f} | {mins:.1f} min", flush=True)
    elapsed = time.time() - start

    rows = [done[(it["file"], it["question_no"])] for it in items]
    if args.limit:
        for x in rows[:2]:
            print(f"\n--- example: {x['file']} q{x['question_no']} | {x['thinking']} | gold {x['correct']} "
                  f"pred {x['predicted']} | {x['output_tokens']} tokens ---")
            print("thinking starts:", repr(x["thinking_text"][:300]))
            print("output ends:   ", repr(x["raw_end"]), flush=True)
    cols = ["file", "question_no", "sample", "correct", "predicted", "is_correct", "single_letter",
            "thinking", "finish_reason", "output_tokens", "prompt_tokens", "answer"]
    with open(run_dir / "answers.tsv", "w", encoding="utf-8", newline="") as f:
        f.write("\t".join(cols) + "\n")
        for x in rows:
            f.write("\t".join(str(x[k]).replace("\t", " ") for k in cols) + "\n")
    with gzip.open(run_dir / "thinking.jsonl.gz", "wt", encoding="utf-8") as f:
        for x in rows:
            f.write(json.dumps({k: x[k] for k in ("file", "question_no", "thinking", "thinking_text", "raw_end")},
                               ensure_ascii=False) + "\n")

    n = len(rows)
    tokens = [x["output_tokens"] for x in rows]
    results = {
        "first_sample": {
            "accuracy": r.pct(sum(x["is_correct"] for x in rows), n),
            "single_letter_answers_pct": r.pct(sum(x["single_letter"] for x in rows), n),
            "no_letter_found": sum(x["predicted"] == "" for x in rows),
            "questions": n,
        },
        "thinking": {
            "complete": sum(x["thinking"] == "complete" for x in rows),
            "cut_off": sum(x["thinking"] == "cut off" for x in rows),
            "no_thinking": sum(x["thinking"] == "no thinking" for x in rows),
            "accuracy_complete_only": r.pct(sum(x["is_correct"] for x in rows if x["thinking"] == "complete"),
                                            sum(x["thinking"] == "complete" for x in rows)),
        },
        "output_tokens": {"mean": round(statistics.mean(tokens), 1), "median": statistics.median(tokens),
                          "max": max(tokens), "total": sum(tokens)},
    }
    per_text = {}
    for x in rows:
        t = per_text.setdefault(x["file"], [0, 0])
        t[0] += x["is_correct"]
        t[1] += 1
    summary = {
        **base_info,
        "run": "think-" + run_name,
        "settings": {
            "engine": "vLLM",
            "precision": args.dtype + (f", quantisation {args.quantization}" if args.quantization else ""),
            "model_implementation": args.model_impl,
            "chat_template": True,
            "thinking": True,
            "thinking_switch": "reasoning_effort=medium" if "gpt-oss" in args.model else "enable_thinking=True",
            "text_given": with_text,
            "samples_per_question": 1,
            "seed": args.seed,
            "sampling": sampling,
            "sampling_source": base_info["sampling_source"],
            "max_new_tokens": args.max_tokens,
            "answer_rule": "the text after the end of the thinking step; the answer itself if it is a single "
                           "letter (Latin or Cyrillic look-alike), otherwise the first stand-alone Latin letter "
                           "A-D; no letter or thinking cut off = wrong",
            "prompt": "the same prompt as in the runs without thinking (run_reasoning_bg.py)",
        },
        "results": results,
        "per_text_all_samples": {k: {"correct": v[0], "answers": v[1]} for k, v in per_text.items()},
        "generation_time_s": round(elapsed, 1),
        "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    part_file.unlink()
    f1, th = results["first_sample"], results["thinking"]
    print(f"\n=== {args.model} | thinking | {run_name} ===")
    print(f"Questions: {n}, accuracy: {f1['accuracy']}%, single-letter answers {f1['single_letter_answers_pct']}%, "
          f"no letter: {f1['no_letter_found']}")
    print(f"Thinking complete: {th['complete']}, cut off: {th['cut_off']}, no thinking: {th['no_thinking']}; "
          f"output tokens mean {results['output_tokens']['mean']}, max {results['output_tokens']['max']}")
    print("Saved to", run_dir, "\n", flush=True)
    return summary


def r_max_answer(args):
    # The prompt says that only the first N tokens of the answer are read; kept as in the runs without thinking.
    return 20


# ---------- main ----------

def main():
    p = argparse.ArgumentParser(description="Run a reasoning model on Reasoning-BG with thinking (vLLM).")
    p.add_argument("--model", required=True)
    p.add_argument("--revision", default=None)
    p.add_argument("--data", default="data/reasoning-bg-v3.0")
    p.add_argument("--output", default="results-thinking")
    p.add_argument("--runs", nargs="+", default=["text", "notext"], choices=list(RUNS))
    p.add_argument("--max-tokens", type=int, default=8192, help="new tokens per question, thinking + answer")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--quantization", default=None, help="e.g. fp8 if the model does not fit in bfloat16")
    p.add_argument("--model-impl", default="auto", help="auto, vllm or transformers (if vLLM lacks the architecture)")
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--gpu-memory", type=float, default=0.92)
    p.add_argument("--chunk", type=int, default=600, help="questions sent to vLLM at a time (saved after each)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=None, help="only the first N texts (trial)")
    args = p.parse_args()

    data_dir = Path(args.data)
    meta, items, files = r.load_items(data_dir, args.limit)
    # Texts in order, so that questions on the same text share the cached prompt start.
    out_dir = Path(args.output) / args.model.replace("/", "__")
    out_dir.mkdir(parents=True, exist_ok=True)

    import vllm
    from vllm import LLM
    tokenizer, chat_template = r.load_tokenizer(args.model, args.revision)
    llm = LLM(model=args.model, revision=args.revision, dtype=args.dtype, quantization=args.quantization,
              max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_memory, seed=args.seed,
              enable_prefix_caching=True, generation_config="auto", model_impl=args.model_impl)
    sampling, source = sampling_settings(llm, args.model)
    print("Sampling:", sampling, "| from", source, flush=True)

    import torch
    import transformers
    base_info = {
        "model": args.model,
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "shared_script_sha256": hashlib.sha256(Path(r.__file__).read_bytes()).hexdigest(),
        "data": {"folder": str(data_dir.resolve()), "texts": len(meta), "questions": len(items),
                 "sha256": r.fingerprint(data_dir, files)},
        "baselines": r.baselines(items),
        "versions": {"vllm": vllm.__version__, "torch": torch.__version__, "transformers": transformers.__version__},
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "model_revision": r.cached_commit(args.model, args.revision) or args.revision or "main",
        "sampling_source": source,
    }
    print(f"Data: {len(meta)} texts, {len(items)} questions | model revision {base_info['model_revision']}", flush=True)
    for run_name in args.runs:
        run_one(run_name, llm, tokenizer, chat_template, items, args, out_dir, base_info, sampling)


if __name__ == "__main__":
    main()
