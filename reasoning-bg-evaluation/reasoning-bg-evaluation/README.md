# Reasoning-BG Evaluation

## Objective of the IfGPT project

The project aims to develop a freely accessible infrastructure for the selection and pre-processing of large datasets for Bulgarian as well as tailored data for particular industries and fine-tuning suitable freely available large language models for specific purposes.

## Reasoning-BG Evaluation

The Reasoning-BG Evaluation contains scripts for evaluating LLMs on the Reasoning-BG benchmark, a Bulgarian multiple-choice benchmark for long-text reading comprehension. The scripts are based on the 8-bit evaluation scripts of [BG-Benchmark-Evaluation](https://github.com/DCL-IBL/BG-Benchmark-Evaluation). They process the communication with the LLMs and the extraction of the answer from the output.

- `evaluate_models.py` – downloads and runs the models, saves the responses and computes the results.
- `evaluation_csv_file.py` – reads the dataset files and extracts the answer letter from each response.

## Data format

The scripts use Reasoning-BG in the format with text and questions in one file: one UTF-8 `.txt` file per text, containing the text, the numbered questions with options `A)`–`D)`, and the answer key at the end of the file (`1. B)`, `2. C)`, …).

## How the answers are counted

Each question is given to the model together with the full text, with the instruction to answer with a single letter. Only the first 20 tokens of the response are generated.

The answer letter is extracted from the response: a letter at the start of the response, a letter after a word for "answer" (e.g. `Отговор: B`), or a stand-alone letter A–D. For Qwen models a stricter rule is used: only a letter at the start of the response or after a word for "answer" is accepted. A response is correct if the extracted letter is the correct one. The accuracy is the share of correct answers over all questions.

## Reasoning-BG Evaluation Instructions

Install on a GPU instance (e.g. Thundercompute) as follows:
- Obtain the Reasoning-BG dataset and place the `.txt` files in a folder `Reasoning-BG` in the current directory of the scripts.
- Install the requirements: `pip install -r requirements_no_versions.txt` (from BG-Benchmark-Evaluation).
- Log in to Hugging Face: `huggingface-cli login` (needed for gated models).
- Run the evaluation for one or more models (Hugging Face model IDs):
  `python evaluate_models.py google/gemma-3-27b-it`
- The responses and results are saved in `outputs/<model ID>/`: `_response.txt`, `_compared.txt` and `_percent.txt` per text. A table with the accuracy of each model is printed at the end.
- To recompute the results from saved responses without running the models:
  `python evaluate_models.py google/gemma-3-27b-it --results-only`

### Parameters

| Parameter | Default | Description |
|---|---|---|
| `MODEL_ID` | – | one or more Hugging Face model IDs |
| `--data` | `Reasoning-BG` | folder with the dataset `.txt` files |
| `--output` | `outputs` | folder for the responses and results |
| `--models-dir` | `models` | folder for the downloaded models |
| `--language` | `bg` | language of the instruction in the prompt (`bg` or `en`) |
| `--results-only` | – | only compute the results from the responses in `--output` |

The models are loaded in 8-bit and the answers are sampled (temperature 0.7), so a new run may give slightly different results.

__________________________________________

This work is part of the project **Infrastructure for Fine-tuning Pre-trained Large Language Models**, Grant Agreement No. ПВУ – 55 from 12.12.2024 /BG-RRP-2.017-0030-C01/.

https://ifgpt.dcl.bas.bg/en/
