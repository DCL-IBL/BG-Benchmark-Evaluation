"""LoRA (QLoRA) classifier of Reasoning-BG questions, Gemma-4-31B-IT.

Stages (each saved; a stopped run continues with the next unfinished stage):
1. train  - LoRA adapter on the 426 manually classified questions (train_labels.tsv), each
            given with the whole prompt in prompt.txt (definitions, decision order, examples),
            its full text, question, options and correct answer -> its category.
2. check  - 60 training questions are labelled again (shows that the scheme was learned).
3. label  - every question of the data set, one question per prompt, greedy decoding,
            with exactly the same prompt as in training.

Order (first that applies): NEGATION > CALCULATION > CAUSAL > SEQUENCE > GENERALISATION
> INFERENCE > PARAPHRASE; PARAPHRASE can be a second label after CAUSAL, SEQUENCE or
GENERALISATION. A wording rule sets NEGATION for questions worded "which is NOT ..." and
SEQUENCE for questions about order, when the model gave a later category.
"""
import argparse
import csv
import json
import math
import random
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from run_reasoning_bg import (END_OF_TURN, cached_commit, clean_output, encode, fingerprint,
                              load_tokenizer, stop_token_ids, versions)

PRIORITY = ["NEGATION", "CALCULATION", "CAUSAL", "SEQUENCE", "GENERALISATION", "INFERENCE", "PARAPHRASE"]
SECOND_OK = {"CAUSAL", "SEQUENCE", "GENERALISATION"}  # may take PARAPHRASE as a second label
NAMES = {"NEGATION": "NEGATIVE IDENTIFICATION", "SEQUENCE": "SEQUENCE OF EVENTS"}

PROMPT = (Path(__file__).parent / "prompt.txt").read_text(encoding="utf-8")

NEG_RE = re.compile(
    r"^(?:\d+\.\s*)?(?:с |за |в |от )?(?:кое|кой|коя|кои|какво|какъв|каква|какви)\b(?:\s+от\s[^?,]*?)?[^?,]*?(?<!да )"
    r"\b(?:не|НЕ)\s+(?:е|са|се|СЕ|може|могат|би|бил|била|били|било|следва|отговаря|съответства|подкрепя|споменава|"
    r"посочва|изтъква|принадлежи|прави|участва|изпълнява|характеризира|описва|присъства|включва)", re.IGNORECASE)
SEQ_RE = re.compile(r"последователност|в какъв ред|по какъв ред|хронологичн\w*\s+ред|за хронологията", re.IGNORECASE)
LABEL_RE = re.compile(r"\b(" + "|".join(PRIORITY + ["GENERALIZATION", "NEGATIVE", "SEQUENCE"]) + r")\b", re.IGNORECASE)


def wording_rule(question):
    q = question.strip()
    if NEG_RE.search(q):
        return "NEGATION"
    if SEQ_RE.search(q):
        return "SEQUENCE"
    return ""


def stronger(a, b):
    cands = [x for x in (a, b) if x in PRIORITY]
    return min(cands, key=PRIORITY.index) if cands else ""


def parse_labels(answer):
    fix = {"GENERALIZATION": "GENERALISATION", "NEGATIVE": "NEGATION"}
    names = []
    for m in LABEL_RE.finditer(answer.upper()):
        n = fix.get(m.group(1).upper(), m.group(1).upper())
        if n not in names:
            names.append(n)
    return (names + ["", ""])[:2]


def parse_label(answer):
    return parse_labels(answer)[0]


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
                items.append({"file": entry["filenameText"][:-4], "question_no": i, "text": text, **row})
    return meta, items, files


def build_prompt(item, max_text_chars=None):
    text = item["text"] if not max_text_chars else item["text"][:max_text_chars] + " …"
    out = PROMPT
    for k, v in (("{question}", item["question"]), ("{A}", item["A"]), ("{B}", item["B"]), ("{C}", item["C"]),
                 ("{D}", item["D"]), ("{correct_option}", item[item["correct"]]), ("{correct}", item["correct"]),
                 ("{text}", text)):
        out = out.replace(k, v)
    return out


def final_labels(lab, lab2, rule):
    """Labels after the wording rule: NEGATION/SEQUENCE win over later categories; PARAPHRASE
    is kept as a second label only after CAUSAL, SEQUENCE or GENERALISATION."""
    first = stronger(lab, rule) or lab
    second = lab2 if (lab2 == "PARAPHRASE" and first in SECOND_OK) else ""
    if not second and lab == "PARAPHRASE" and first in SECOND_OK and first != lab:
        second = "PARAPHRASE"
    return first, second


def end_of_turn(tokenizer, chat_template):
    """The string the chat template puts after an assistant message."""
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": "x"}, {"role": "assistant", "content": "ZZZQ"}],
        chat_template=chat_template, tokenize=False, enable_thinking=False)
    after = rendered.split("ZZZQ", 1)[-1]
    found = [(after.find(t), t) for t in END_OF_TURN if t in after]
    return min(found)[1] if found else (tokenizer.eos_token or "")


def load_base(model_id, revision=None):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                           bnb_4bit_compute_dtype=torch.bfloat16)
    kwargs = dict(device_map="auto", dtype=torch.bfloat16, revision=revision, quantization_config=q)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    except ValueError:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    return model


def train(args, items, tokenizer, chat_template, out_dir):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    by_key = {(it["file"], it["question_no"]): it for it in items}
    with open(args.train_labels, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    # target: the label, plus ", NEGATION" for questions that are also negative identification
    labelled = [(by_key[(r["file"], int(r["question_no"]))], r["label"], r.get("label2", "")) for r in rows]
    counts = Counter()
    for _, lab, lab2 in labelled:
        counts[lab] += 1
        if lab2:
            counts[lab2] += 1
    print("Training questions:", len(labelled), dict(counts), flush=True)

    # small targets (a category, or a pair such as "GENERALISATION, PARAPHRASE") are repeated
    targets = Counter(lab + (", " + lab2 if lab2 else "") for _, lab, lab2 in labelled)
    examples = []
    for it, lab, lab2 in labelled:
        tgt = lab + (", " + lab2 if lab2 else "")
        copies = min(4, max(1, math.ceil(args.min_per_class / min(targets[tgt], counts[lab]))))
        examples += [(it, tgt)] * copies
    print("Training examples after repeating small categories:", len(examples),
          dict(Counter(lab for _, lab in examples)), flush=True)

    eot = end_of_turn(tokenizer, chat_template)
    print("End-of-turn string:", repr(eot), flush=True)

    def tensors(it, lab):
        p = encode(tokenizer, chat_template, build_prompt(it))["input_ids"][0].tolist()
        t = tokenizer(lab + eot, add_special_tokens=False)["input_ids"]
        cut = len(it["text"])
        while len(p) + len(t) > args.max_len and cut > 500:
            cut = int(cut * 0.85)
            p = encode(tokenizer, chat_template, build_prompt(it, cut))["input_ids"][0].tolist()
        ids = torch.tensor([p + t])
        labels = torch.tensor([[-100] * len(p) + t])
        return ids, labels

    model = load_base(args.model, args.revision)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                            gradient_checkpointing_kwargs={"use_reentrant": False})
    target = r"^(?!.*(?:vision|audio|multi_modal|embed_vision|embed_audio)).*\.(?:q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
    cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05, target_modules=target,
                     bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps_total = math.ceil(len(examples) * args.epochs / args.grad_accum)
    warmup = max(1, int(0.05 * steps_total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else max(0.0, (steps_total - s) / max(1, steps_total - warmup)))

    rng = random.Random(args.seed)
    model.train()
    step, start, run_loss, n = 0, time.time(), 0.0, 0
    for epoch in range(1, args.epochs + 1):
        order = examples[:]
        rng.shuffle(order)
        for k, (it, lab) in enumerate(order, 1):
            ids, labels = tensors(it, lab)
            ids, labels = ids.to(model.device), labels.to(model.device)
            loss = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels).loss / args.grad_accum
            loss.backward()
            run_loss += loss.item() * args.grad_accum
            n += 1
            if k % args.grad_accum == 0 or k == len(order):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 5 == 0 or step == steps_total:
                    el = time.time() - start
                    print(f"[train epoch {epoch}/{args.epochs} step {step}/{steps_total}] loss {run_loss / n:.4f} | "
                          f"{el / 60:.1f} min, about {el / step * (steps_total - step) / 60:.0f} min left", flush=True)
                    run_loss, n = 0.0, 0
    adapter = out_dir / "adapter"
    model.save_pretrained(adapter)
    (out_dir / "training.json").write_text(json.dumps({
        "questions": len(labelled), "per_category": dict(counts), "examples": len(examples),
        "epochs": args.epochs, "grad_accum": args.grad_accum, "lr": args.lr, "lora_r": args.lora_r,
        "min_per_class": args.min_per_class, "max_len": args.max_len, "steps": steps_total,
        "minutes": round((time.time() - start) / 60, 1), "base_model": args.model,
        "base_commit": cached_commit(args.model, args.revision), "quantisation": "4-bit nf4 (QLoRA), bfloat16 compute",
    }, indent=2), encoding="utf-8")
    print("Adapter saved to", adapter, flush=True)
    return model


def for_generation(model):
    model.eval()
    try:
        model.gradient_checkpointing_disable()
    except Exception:
        pass


def label_all(args, model, tokenizer, chat_template, items, out_dir, train_keys):
    import torch
    for_generation(model)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    stop_ids = stop_token_ids(model, tokenizer)
    path = out_dir / "labels.tsv"
    fields = ["file", "question_no", "id", "version", "model_label", "model_label2", "wording_rule", "final_label",
              "final_label2", "manual_training_label", "answer", "raw_output"]
    done = set()
    if path.exists():
        with open(path, encoding="utf-8", newline="") as f:
            done = {(r["file"], int(r["question_no"])) for r in csv.DictReader(f, delimiter="\t")}
        print(f"Continuing labelling: {len(done)} done", flush=True)
    fh = open(path, "a", encoding="utf-8", newline="")
    w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t")
    if not done:
        w.writeheader()
    for k, it in enumerate(items, 1):
        key = (it["file"], it["question_no"])
        if key in done:
            continue
        inputs = encode(tokenizer, chat_template, build_prompt(it)).to(model.device)
        n_in = inputs["input_ids"].shape[-1]
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=16, do_sample=False, temperature=None, top_p=None,
                                 top_k=None, pad_token_id=pad_id, eos_token_id=stop_ids, use_cache=True)
        raw = tokenizer.decode(out[0][n_in:], skip_special_tokens=False)
        answer = clean_output(raw)
        lab, lab2 = parse_labels(answer)
        rule = wording_rule(it["question"])
        final, final2 = final_labels(lab, lab2, rule)
        w.writerow({"file": it["file"], "question_no": it["question_no"], "id": it.get("id", ""),
                    "version": it.get("version", ""), "model_label": lab, "model_label2": lab2, "wording_rule": rule,
                    "final_label": final, "final_label2": final2,
                    "manual_training_label": train_keys.get(key, ""), "answer": answer.replace("\n", "\\n"),
                    "raw_output": raw.replace("\n", "\\n")})
        fh.flush()
        print(f"[label {k}/{len(items)}] {it['file']} q{it['question_no']}: {answer.strip()[:40]}"
              + (f" -> {final}" if final != lab else "") + ("" if lab else "   (NO LABEL)"), flush=True)
        del inputs, out
    fh.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="google/gemma-4-31B-it")
    p.add_argument("--revision", default=None)
    p.add_argument("--data", default="data/reasoning-bg-latest-232texts")
    p.add_argument("--train-labels", default="train_labels.tsv")
    p.add_argument("--output", default="results")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--min-per-class", type=int, default=30)
    p.add_argument("--max-len", type=int, default=10240)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--check", type=int, default=60, help="training questions labelled again after training")
    p.add_argument("--dry-run", action="store_true", help="check data, labels and prompt lengths without the model")
    p.add_argument("--train-only", action="store_true", help="train the adapter and run the check; do not label")
    p.add_argument("--label-only", action="store_true", help="label with an existing adapter; never train")
    p.add_argument("--adapter", default=None, help="adapter folder (default: the one in --output)")
    args = p.parse_args()

    data_dir = Path(args.data)
    meta, items, files = load_items(data_dir)
    fp = fingerprint(data_dir, files)
    print(f"Data: {len(meta)} texts, {len(items)} questions | fingerprint {fp[:12]}", flush=True)
    with open(args.train_labels, encoding="utf-8", newline="") as f:
        train_keys = {(r["file"], int(r["question_no"])): r["label"] + (", " + r["label2"] if r.get("label2") else "")
                      for r in csv.DictReader(f, delimiter="\t")}
    print(f"Training labels: {len(train_keys)} {dict(Counter(train_keys.values()))}", flush=True)
    missing = [k for k in train_keys if k not in {(it['file'], it['question_no']) for it in items}]
    if missing:
        sys.exit(f"Training labels for questions not in the data: {missing[:5]}")

    out_dir = Path(args.output) / args.model.replace("/", "__") / "qlora__negfirst"
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer, chat_template = load_tokenizer(args.model, args.revision)
    lens = [len(encode(tokenizer, chat_template, build_prompt(it))["input_ids"][0]) for it in items]
    print(f"Prompt tokens: longest {max(lens)}, mean {sum(lens) // len(lens)} | end-of-turn "
          f"{end_of_turn(tokenizer, chat_template)!r}", flush=True)
    (out_dir / "prompt_example.txt").write_text(
        tokenizer.decode(encode(tokenizer, chat_template, build_prompt(items[0]))["input_ids"][0]), encoding="utf-8")
    if args.dry_run:
        return

    start = time.time()
    adapter = Path(args.adapter) if args.adapter else out_dir / "adapter"
    if (adapter / "adapter_config.json").exists():
        from peft import PeftModel
        used = (adapter / "prompt_used_in_training.txt")
        if used.exists() and used.read_text(encoding="utf-8") != PROMPT:
            sys.exit("prompt.txt differs from the prompt the adapter was trained with: " + str(used))
        print("Adapter found, skipping training:", adapter, flush=True)
        model = PeftModel.from_pretrained(load_base(args.model, args.revision), adapter)
    elif args.label_only:
        sys.exit(f"No adapter in {adapter}: unpack gemma-4-adapter.tar.gz first")
    else:
        model = train(args, items, tokenizer, chat_template, out_dir)
        (adapter / "prompt_used_in_training.txt").write_text(PROMPT, encoding="utf-8")

    check_path = out_dir / "check.json"
    if not check_path.exists() and args.check and not args.label_only:
        import torch
        for_generation(model)
        keys = random.Random(args.seed).sample(sorted(train_keys), min(args.check, len(train_keys)))
        by_key = {(it["file"], it["question_no"]): it for it in items}
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        stop_ids = stop_token_ids(model, tokenizer)
        pairs = []
        for k in keys:
            inputs = encode(tokenizer, chat_template, build_prompt(by_key[k])).to(model.device)
            with torch.inference_mode():
                out = model.generate(**inputs, max_new_tokens=16, do_sample=False, temperature=None, top_p=None,
                                     top_k=None, pad_token_id=pad_id, eos_token_id=stop_ids, use_cache=True)
            got = parse_label(clean_output(tokenizer.decode(out[0][inputs["input_ids"].shape[-1]:])))
            pairs.append((train_keys[k].split(",")[0], got))
        same = sum(a == b for a, b in pairs)
        check = {"questions": len(pairs), "same_as_training_label": same,
                 "model_labels": dict(Counter(b for _, b in pairs)), "training_labels": dict(Counter(a for a, _ in pairs))}
        check_path.write_text(json.dumps(check, indent=2), encoding="utf-8")
        print(f"Check on {len(pairs)} training questions: {same} labelled as in training | model: "
              f"{check['model_labels']}", flush=True)

    if args.train_only:
        print("\n=== training done ===\nAdapter:", adapter, "\nTotal minutes:", round((time.time() - start) / 60, 1), flush=True)
        return

    label_all(args, model, tokenizer, chat_template, items, out_dir, train_keys)

    with open(out_dir / "labels.tsv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    summary = {"model": args.model, "data": {"texts": len(meta), "questions": len(items), "sha256": fp},
               "versions": versions(), "prompt": PROMPT, "priority": PRIORITY,
               "adapter": str(adapter),
               "final_labels": dict(Counter(r["final_label"] + (", " + r["final_label2"] if r["final_label2"] else "")
                                            for r in rows).most_common()),
               "model_labels": dict(Counter(r["model_label"] for r in rows).most_common()),
               "changed_by_wording_rule": sum(r["final_label"] != r["model_label"] for r in rows),
               "no_label": sum(not r["model_label"] for r in rows),
               "minutes_this_session": round((time.time() - start) / 60, 1),
               "finished": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== done ===\nFinal labels:", summary["final_labels"], "\nSaved to", out_dir, flush=True)


if __name__ == "__main__":
    main()
