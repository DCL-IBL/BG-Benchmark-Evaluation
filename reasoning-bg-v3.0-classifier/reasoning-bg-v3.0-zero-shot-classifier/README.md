# Reasoning-BG zero-shot question classifier

`classify.py` classifies the questions of the Reasoning-BG benchmark by the type of their correct answer with Gemma-4-31B-IT without training: 8-bit precision, the model's chat template with thinking off, greedy decoding, at most 40 new tokens, one question per prompt (the text, the question, the four options and the correct answer). It uses the prompt [P4](../../reasoning-bg-v3.0-evaluation/PROMPTS.md#p4-zero-shot-classification-of-the-questions) with five categories (paraphrase, generalisation, inference, cause and effect, calculation) and OTHER with a suggested title. It was used as a first step before the fine-tuned classifier; see the [main README](../README.md) for the types and the [fine-tuned classifier](../reasoning-bg-v3.0-fine-tuned-classifier/).

| File | Content |
|---|---|
| `classify.py` | zero-shot classifier |
| `run_reasoning_bg.py` | data loading, chat template and output cleaning (identical to the copy in the main folder) |
| `requirements.txt` | Python packages |

## Running

One NVIDIA GPU with 80 GB of memory and Python 3.12. Gemma-4-31B-IT is a gated model: accept its licence on Hugging Face and log in with a token (`hf auth login`).

```bash
python3.12 -m venv ~/rbg-env && source ~/rbg-env/bin/activate && pip install -r requirements.txt
git clone https://github.com/DCL-IBL/Reasoning-BG-Dataset.git && mkdir -p data && cp -r Reasoning-BG-Dataset/reasoning-bg-v3.0 data/
```

Then:

```bash
python classify.py --data data/reasoning-bg-v3.0 --output results-zero-shot
```

Options: `--model` (default `google/gemma-4-31B-it`), `--revision <commit>`, `--precision` (default `8bit`), `--limit N` (only the first N questions), `--dry-run` (check the data and save a prompt without loading the model). A stopped run continues where it stopped when started again with the same `--output`.

The output folder contains `labels.tsv` (one row per question with the model's label), `summary.json` (settings, library versions, model revision, the data and its SHA-256, label counts) and `prompt_example.txt`.
