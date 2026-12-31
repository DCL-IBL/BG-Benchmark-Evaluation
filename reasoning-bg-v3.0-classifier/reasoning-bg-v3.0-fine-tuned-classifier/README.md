# Reasoning-BG fine-tuned question classifier

The classifier used to assign the types of the correct answers of the Reasoning-BG questions: a LoRA adapter for `google/gemma-4-31B-it`, trained with QLoRA on 426 manually classified questions. See the [main README](../README.md) for the seven types and the [prompt P5](../../reasoning-bg-v3.0-evaluation/PROMPTS.md#p5-fine-tuning-and-labelling-with-the-question-classifier).

| File | Content |
|---|---|
| `finetune_classify.py` | training of the adapter and labelling |
| `prompt.txt` | the prompt P5, read by `finetune_classify.py` |
| `train_labels.tsv` | the 426 training examples |
| `run_reasoning_bg.py` | data loading, chat template and output cleaning used by the classifier |
| `requirements.txt` | Python packages |
| `gemma-4-negfirst-adapter.tar.gz` | the trained LoRA adapter |
| `gemma-4-negfirst-training.tar.gz` | the record of the training |
| `gemma-4-negfirst-labels.tar.gz` | the labels assigned by the classifier |

## Adapter

`gemma-4-negfirst-adapter.tar.gz` contains the LoRA adapter trained for `google/gemma-4-31B-it` on the 426 training examples (see Training and labelling). After unpacking, the adapter is in `gemma-4-negfirst-adapter/results/google__gemma-4-31B-it/qlora__negfirst/adapter/`: `adapter_config.json`, `adapter_model.safetensors` (the weights) and `prompt_used_in_training.txt` (the prompt the adapter was trained with; labelling stops if `prompt.txt` differs from it). The adapter is loaded with PEFT on top of the base model (see Running). It is subject to the licence of its base model (Apache 2.0).

`gemma-4-negfirst-training.tar.gz` contains the record of the training, and `gemma-4-negfirst-labels.tar.gz` the labels that the classifier assigned to the questions (see Output for the files).

## Training and labelling

**Training.** The adapter was trained with QLoRA on 426 training examples, i.e. manually classified questions from 51 texts: the base model in 4-bit NF4 precision with bfloat16 computation, LoRA rank 16 (alpha 32, dropout 0.05) on the attention and feed-forward projections, two passes over the data, learning rate 1e-4, gradient accumulation over 8 examples, seed 42. Categories with few examples were repeated up to at least 30 examples (at most four copies of a question). Each training example is the prompt in `prompt.txt` with the whole text, the question, the four options and the correct answer, followed by the type.

**Labelling.** Every question is classified with the same prompt, one question per prompt, with greedy decoding.

**Agreement.** On the 426 training examples, the classifier agrees with the manual labels in 73.0% of the cases (Cohen's κ = 0.62). Since these examples were used for training, this shows how well the classifier fits the manual labels and is not an estimate of its accuracy on new questions.

**Training examples.** `train_labels.tsv` has one row per training example: `file` (text), `question_no` (the number of the question in its question file), `label` and `label2` (the type and the second type used in training), `manual` (the manual label; OTHER with a title where the annotators used a more specific category, which was then mapped to one of the seven types), `wording_rule` (NEGATION or SEQUENCE where the wording rule applies) and `question` (the wording of the question).

## Setup

One NVIDIA GPU with 80 GB of memory (we used an A100 80GB) and Python 3.12. Gemma-4-31B-IT is a gated model: accept its licence on Hugging Face and log in with a token (`hf auth login`).

```bash
python3.12 -m venv ~/rbg-env && source ~/rbg-env/bin/activate && pip install -r requirements.txt
git clone https://github.com/DCL-IBL/Reasoning-BG-Dataset.git && mkdir -p data && cp -r Reasoning-BG-Dataset/reasoning-bg-v3.0 data/
```

## Running

Labelling with the adapter:

```bash
tar -xzf gemma-4-negfirst-adapter.tar.gz
python finetune_classify.py --label-only --adapter gemma-4-negfirst-adapter/results/google__gemma-4-31B-it/qlora__negfirst/adapter --data data/reasoning-bg-v3.0 --output results-finetuned
```

Training a new adapter on the 426 training examples (and checking it on 60 of them):

```bash
python finetune_classify.py --train-only --data <data folder> --output results-finetuned
```

Options: `--model` (default `google/gemma-4-31B-it`), `--revision <commit>`, `--dry-run` (check the data, the labels and the prompt lengths without loading the model). A stopped run continues with the next unfinished stage when started again with the same `--output`.

## Output

- `labels.tsv`: one row per question with the label of the model, the wording rule and the final label;
- `summary.json`: settings, library versions, model revision, the data and its SHA-256, label counts;
- `prompt_example.txt`: the exact input of one question;
- when training: `adapter/` (the trained adapter), `training.json` (training settings and loss), `check.json` (the check on 60 training examples) and `prompt_used_in_training.txt` (labelling stops if `prompt.txt` differs from it).

## Citation

If you use the classifier, please cite Koeva et al. (2026):

```bibtex
@misc{koeva-etal-2026-reopened,
  title  = {The Case for Reasoning-BG Reopened},
  author = {Koeva, Svetla and Stoyanova, Ivelina and Leseva, Svetlozara and Stefanova, Valentina and Todorova, Maria},
  year   = {2026},
  url    = {http://dcl.bas.bg/wp-content/uploads/2026/12/Arxiv_REASONING_BG_Dec_2026.pdf}
}
```

## Project

The scripts and the improvements of the Reasoning-BG dataset were developed within the project **Large Language Models for the European Union (LLMs4EU)**, no. 101198470, call DIGITAL-2024-AI-B-06-LANGUAGE, funded by the European Union (https://dcl.bas.bg/llms4eu/). The project aims to fine-tune large language models for use cases in science, public services, tourism, telecommunications and energy, to make them available in all EU languages, and to make generative AI inclusive and representative, including for under-resourced languages. To this end, it creates and acquires diverse datasets for broad language coverage and develops a framework for multi-model fine-tuning and evaluation.

The views and opinions expressed are those of the author(s) only and do not necessarily reflect those of the European Union or the European Commission. Neither the European Union nor the granting authority can be held responsible for them.
