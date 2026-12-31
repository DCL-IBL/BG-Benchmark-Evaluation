# Reasoning-BG question classifier

Scripts and a trained adapter for classifying the questions of the Reasoning-BG benchmark by the type of their correct answer: the cognitive operation needed to get from the text to the correct answer. The classifier is described in Koeva et al. (2026), [The Case for Reasoning-BG Reopened](http://dcl.bas.bg/wp-content/uploads/2026/12/Arxiv_REASONING_BG_Dec_2026.pdf). The dataset is in https://github.com/DCL-IBL/Reasoning-BG-Dataset.

## Contents

```
reasoning-bg-v3.0-classifier/
  README.md
  reasoning-bg-v3.0-fine-tuned-classifier/   fine-tuned classifier: scripts, training examples, adapter, training record and labels
  reasoning-bg-v3.0-zero-shot-classifier/    zero-shot classifier
```

Each folder has its own README with the files, setup and commands.

## Prompts

The prompts are given in [`PROMPTS.md`](../reasoning-bg-v3.0-evaluation/PROMPTS.md) in the evaluation folder: [P4](../reasoning-bg-v3.0-evaluation/PROMPTS.md#p4-zero-shot-classification-of-the-questions) for the zero-shot classifier and [P5](../reasoning-bg-v3.0-evaluation/PROMPTS.md#p5-fine-tuning-and-labelling-with-the-question-classifier) for the fine-tuned classifier.

## Types

Based on the cognitive operations required to get from the text to the correct answer, seven types of question–correct answer pairs are distinguished (Koeva et al., 2026):

- **Negation.** The question asks for the option that is not stated in the text, is not true according to it, or does not follow from it, e.g. *Which statement does not correspond to the information provided by the text?*
- **Calculation.** The answer requires one or more arithmetic operations, often on data found in different parts of the text. For instance, to determine how much uranium replaces 5 million kilograms of coal, one must first use the ratio between the two fuels and then take into account that the reactor uses only one per cent of the energy contained in the uranium.
- **Cause and effect** (causal). The answer reconstructs a missing step between two facts. For instance, the text states that the Angara River has been dammed and that the water level of Lake Baikal has risen, while the answer explains why: the dam holds back the water of the only river that flows out of the lake.
- **Sequence.** The answer arranges events, stages or steps in the correct chronological order, e.g. *What sequence in the use of tektites is indicated by the archaeological finds described in the text?*
- **Generalisation.** The answer synthesises information, often from different paragraphs, and replaces one or more specific concepts with a broader term. For instance, *the mammoth, the wild horse and the musk ox* become *animal species found on both continents*.
- **Logical inference** (inference). The answer follows from the text but is not explicitly stated in it. For example, if one type of thermonuclear reaction involves the fusion of deuterium nuclei and another the fusion of deuterium and tritium nuclei, it follows that neither reaction is possible without deuterium.
- **Paraphrase.** The answer preserves the meaning of the text but changes the vocabulary and sentence structure. For example, *synthetic-based foaming agent* becomes *an artificially created substance used to produce foam*.

Paraphrase can also be combined with cause and effect, sequence and generalisation, which is expected to make the question harder.

The classifier checks the types in the order above (negation, calculation, cause and effect, sequence, generalisation, inference, paraphrase) and assigns the first that applies; paraphrase can be added as a second type after cause and effect, sequence or generalisation. After classification, questions worded "which is NOT …" are set to negation, and questions about order to sequence, if the model gave a type that comes later in the order.

## Fine-tuned classifier

[`reasoning-bg-v3.0-fine-tuned-classifier/`](reasoning-bg-v3.0-fine-tuned-classifier/) contains the classifier used to assign the types: a LoRA adapter for Gemma-4-31B-IT trained with QLoRA on 426 manually classified questions (prompt P5), the scripts for training and labelling, the training examples, the trained adapter, the record of the training and the labels. On the 426 training examples, it agrees with the manual labels in 73.0% of the cases (Cohen's κ = 0.62); since these examples were used for training, this is not an estimate of its accuracy on new questions.

## Zero-shot classifier

[`reasoning-bg-v3.0-zero-shot-classifier/`](reasoning-bg-v3.0-zero-shot-classifier/) contains `classify.py`, which gives Gemma-4-31B-IT without training the prompt P4 with five categories (paraphrase, generalisation, inference, cause and effect, calculation) and OTHER with a suggested title. It was used as a first step before the fine-tuned classifier.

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
