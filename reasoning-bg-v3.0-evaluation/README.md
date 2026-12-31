# Reasoning-BG evaluation

Scripts for evaluating language models on the Reasoning-BG benchmark, as in Koeva et al. (2026), [The Case for Reasoning-BG Reopened](http://dcl.bas.bg/wp-content/uploads/2026/12/Arxiv_REASONING_BG_Dec_2026.pdf). The dataset is in https://github.com/DCL-IBL/Reasoning-BG-Dataset; the exact prompts are in [`PROMPTS.md`](PROMPTS.md).

| File | Used for |
|---|---|
| `run_reasoning_bg.py` | main script: models without thinking (Experiment 1, conditions 1.4–1.6; Experiment 2) |
| `run_nothink.py` | Experiment 2 for DeepSeek-R1-Distill-Qwen-14B and gpt-oss-20b (the thinking step is closed before the answer) |
| `run_variant.py` | Experiment 1, conditions 1.1–1.3 (original prompt; with or without the chat template) |
| `run_thinking.py` | models with thinking (vLLM) |
| `requirements.txt` | environment for the runs without thinking |
| `requirements-vllm.txt` | environment for the runs with thinking |

`run_nothink.py`, `run_variant.py` and `run_thinking.py` import the data loading, prompts and answer rule from `run_reasoning_bg.py`, so all four scripts must be in the same folder.

## Setup

One NVIDIA GPU with 80 GB of memory (we used an A100 80GB) and Python 3.12.

```bash
python3.12 -m venv ~/rbg-env && source ~/rbg-env/bin/activate && pip install -r requirements.txt
python3.12 -m venv ~/vllm-env && source ~/vllm-env/bin/activate && pip install -r requirements-vllm.txt
```

Gated models (Gemma, Llama, Mistral) require accepting their licence on Hugging Face and logging in with a token (`hf auth login`).

Download the dataset and put the version to evaluate in `data/`, e.g.:

```bash
git clone https://github.com/DCL-IBL/Reasoning-BG-Dataset.git && mkdir -p data && cp -r Reasoning-BG-Dataset/reasoning-bg-v3.0 data/
```

## Running

Experiment 2 (greedy decoding, at most 20 new tokens; with the text: `greedy`, without the text: `notext`):

```bash
python run_reasoning_bg.py --model google/gemma-3-27b-it --precision 8bit --runs greedy notext --data data/reasoning-bg-v3.0 --output results
python run_nothink.py --model deepseek-ai/DeepSeek-R1-Distill-Qwen-14B --precision 8bit --runs greedy notext --data data/reasoning-bg-v3.0 --output results-nothink
```

Experiment 1 (v1.0; sampling with temperature 0.7 and top-p 0.9 in conditions 1.1–1.4):

```bash
python run_variant.py --model google/gemma-4-31B-it --precision 8bit --runs april --samples 1 --data data/reasoning-bg-June2026 --output results-nochat-original   # 1.1
python run_variant.py --model google/gemma-4-31B-it --precision 8bit --runs april --samples 1 --data data/reasoning-bg-June2026 --output results-nochat-line       # 1.2
python run_variant.py --model google/gemma-4-31B-it --precision 8bit --runs april --samples 1 --data data/reasoning-bg-June2026 --output results-chat-original     # 1.3
python run_reasoning_bg.py --model google/gemma-4-31B-it --precision 8bit --runs april greedy notext --samples 3 --data data/reasoning-bg-June2026 --output results   # 1.4, 1.5, 1.6
```

Thinking (at most 8,192 new tokens for the thinking and the answer):

```bash
python run_thinking.py --model Qwen/Qwen3.8-27B --runs text notext --data data/reasoning-bg-v3.0 --output results-thinking
```

Options:

- `--precision 8bit` (bitsandbytes LLM.int8) for all models except gpt-oss-20b (`bf16`);
- `--revision <commit>` to use the exact weights of the paper (the commits are listed in `results/RUNS.tsv` of the dataset repository);
- `--quantization fp8` for Gemma-4-31B-IT in `run_thinking.py`;
- `--limit N` to run only the first N texts;
- `--dry-run` (`run_reasoning_bg.py`) to save the prompts without loading the model.

Seed 42 is used in all runs.

## Models

| Model | Script without thinking | Precision | Thinking runs |
|---|---|---|---|
| google/gemma-3-4b-it | `run_reasoning_bg.py` | 8bit | |
| google/gemma-3-12b-it | `run_reasoning_bg.py` | 8bit | |
| google/gemma-3-27b-it | `run_reasoning_bg.py` | 8bit | |
| google/gemma-4-31B-it | `run_reasoning_bg.py` | 8bit | `--quantization fp8` |
| INSAIT-Institute/BgGPT-Gemma-3-4B-IT | `run_reasoning_bg.py` | 8bit | |
| INSAIT-Institute/BgGPT-Gemma-2-9B-IT-v1.0 | `run_reasoning_bg.py` | 8bit | |
| INSAIT-Institute/BgGPT-Gemma-3-27B-IT | `run_reasoning_bg.py` | 8bit | |
| INSAIT-Institute/MamayLM-Gemma-3-12B-IT-v2.0 | `run_reasoning_bg.py` | 8bit | |
| INSAIT-Institute/BgGPT-4-Q3.8-27B | `run_reasoning_bg.py` | 8bit | yes |
| Qwen/Qwen2.5-14B-Instruct | `run_reasoning_bg.py` | 8bit | |
| Qwen/Qwen3.8-27B | `run_reasoning_bg.py` | 8bit | yes |
| deepseek-ai/DeepSeek-R1-Distill-Qwen-14B | `run_nothink.py` | 8bit | yes |
| openai/gpt-oss-20b | `run_nothink.py` | bf16 | yes (medium reasoning effort) |
| microsoft/phi-4 | `run_reasoning_bg.py` | 8bit | |
| utter-project/EuroLLM-22B-Instruct-2512 | `run_reasoning_bg.py` | 8bit | |
| mistralai/Mistral-7B-Instruct-v0.3 | `run_reasoning_bg.py` | 8bit | |
| meta-llama/Llama-3.1-8B-Instruct | `run_reasoning_bg.py` | 8bit | |

## Output

Each run writes, in `<output>/<model>/<precision>__<run>__<N>texts/`:

- `answers.tsv`: one row per question (and sample): the answer of the model, the extracted letter, the key and whether the answer is correct;
- `summary.json`: settings, library versions, model revision, SHA-256 of the script and the data, accuracy;
- `prompt_example.txt`: the exact input of the first question;
- `thinking.jsonl.gz` (thinking runs): the full thinking for every question.

**Scoring.** The answer letter is the answer itself if it is a single letter (a Latin letter or its Cyrillic look-alike, possibly with brackets, a full stop or bold marks), otherwise the first stand-alone Latin letter A–D in the answer; an answer without such a letter is wrong. With thinking, the letter is read from the part of the output after the end of the thinking.

## Citation

If you use the evaluation scripts or the benchmark, please cite Koeva et al. (2026):

```bibtex
@misc{koeva-etal-2026-reopened,
  title  = {The Case for Reasoning-BG Reopened},
  author = {Koeva, Svetla and Stoyanova, Ivelina and Leseva, Svetlozara and Stefanova, Valentina and Todorova, Maria},
  year   = {2026},
  url    = {http://dcl.bas.bg/wp-content/uploads/2026/12/Arxiv_REASONING_BG_Dec_2026.pdf}
}
```

and Todorova et al. (2026):

```bibtex
@inproceedings{todorova-etal-2026-reasoning,
  title     = {Reasoning-BG: A Hybrid Benchmark for Long-Text Understanding and Reasoning in Bulgarian},
  author    = {Todorova, Maria and Stefanova, Valentina and Dimitrova, Tsvetana and Moskova, Mihaela and Kukova, Hristina and Leseva, Svetlozara and Stoyanova, Ivelina and Georgiev, Dimitar and Koeva, Svetla},
  booktitle = {Proceedings of the Seventh International Conference on Computational Linguistics in Bulgaria (CLIB 2026)},
  pages     = {207--217},
  year      = {2026}
}
```

## Project

The scripts and the improvements of the Reasoning-BG dataset were developed within the project **Large Language Models for the European Union (LLMs4EU)**, no. 101198470, call DIGITAL-2024-AI-B-06-LANGUAGE, funded by the European Union (https://dcl.bas.bg/llms4eu/). The project aims to fine-tune large language models for use cases in science, public services, tourism, telecommunications and energy, to make them available in all EU languages, and to make generative AI inclusive and representative, including for under-resourced languages. To this end, it creates and acquires diverse datasets for broad language coverage and develops a framework for multi-model fine-tuning and evaluation.

The views and opinions expressed are those of the author(s) only and do not necessarily reflect those of the European Union or the European Commission. Neither the European Union nor the granting authority can be held responsible for them.
