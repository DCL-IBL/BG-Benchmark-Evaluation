# Prompts

This file gives the exact prompts used in the evaluation of the Reasoning-BG benchmark and in the classification of its questions, as described in the paper *The Case for Reasoning-BG Reopened*. The prompts are taken from the scripts that produced the results, and the evaluation prompts were checked against the prompts saved in the runs.

In all prompts, `{text}`, `{question}` and `{A}`–`{D}` stand for the text, the question and the four options; in the classification prompts, `{correct}` stands for the letter of the correct option and `{correct_option}` for its text. Line breaks are as shown in the code blocks. Because empty lines at the end of a block are easy to miss, each prompt is also given as an exact JSON string, in which `\n` is a line break.

## Contents

- [P1. Original prompt](#p1-original-prompt)
- [P2. Prompt with an added line on the answer](#p2-prompt-with-an-added-line-on-the-answer)
- [P3. Prompt without the text](#p3-prompt-without-the-text)
- [English translation of P1–P3](#english-translation-of-p1p3)
- [Chat templates](#chat-templates)
- [P4. Zero-shot classification of the questions](#p4-zero-shot-classification-of-the-questions)
- [P5. Fine-tuning and labelling with the question classifier](#p5-fine-tuning-and-labelling-with-the-question-classifier)

## Evaluation prompts

The evaluation prompts are in Bulgarian. Each question is sent to the model separately, together with the full text (except in P3). The answer is scored by the same rule in all conditions: an answer that consists of a single letter (Latin A–D, or a Cyrillic letter of the same shape) is taken as it is; otherwise the first stand-alone Latin letter A–D is taken; an answer without such a letter counts as wrong. At most 20 new tokens are generated.

### P1. Original prompt

The prompt of the original evaluation (Todorova et al., 2026). It ends with four line breaks: the one after option D and three empty lines.

Used in: the original evaluation and Experiment 1, condition 1.1 (as raw text, without a chat template); Experiment 1, condition 1.3 (in the chat template).

```text
Ще получиш текст, последван от въпрос с четири отговора. Само един от отговорите (A, B, C, D) е верен. Посочи верния отговор чрез буквата преди него, например A. Не включвай нищо друго в отговора. Само първите 20 токъна от отговора ти ще бъдат разгледани.
Текст:
{text}
Въпросът е:
--- ВЪПРОС ---
Q: {question}
A: {A}
B: {B}
C: {C}
D: {D}



```

<details><summary>Exact string (JSON)</summary>

```json
"Ще получиш текст, последван от въпрос с четири отговора. Само един от отговорите (A, B, C, D) е верен. Посочи верния отговор чрез буквата преди него, например A. Не включвай нищо друго в отговора. Само първите 20 токъна от отговора ти ще бъдат разгледани.\nТекст:\n{text}\nВъпросът е:\n--- ВЪПРОС ---\nQ: {question}\nA: {A}\nB: {B}\nC: {C}\nD: {D}\n\n\n\n"
```

</details>

### P2. Prompt with an added line on the answer

P1 in which the four final line breaks are replaced by an empty line and one added line that asks for a single letter.

Used in: Experiment 1, condition 1.2 (as raw text, without a chat template); Experiment 1, conditions 1.4 and 1.5, Experiment 2 (all models, with the text) and the runs with thinking (with the text), in the chat template. Experiment 3 analyses the answers of Experiment 2.

```text
Ще получиш текст, последван от въпрос с четири отговора. Само един от отговорите (A, B, C, D) е верен. Посочи верния отговор чрез буквата преди него, например A. Не включвай нищо друго в отговора. Само първите 20 токъна от отговора ти ще бъдат разгледани.
Текст:
{text}
Въпросът е:
--- ВЪПРОС ---
Q: {question}
A: {A}
B: {B}
C: {C}
D: {D}

Отговори само с една буква: A, B, C или D.
```

<details><summary>Exact string (JSON)</summary>

```json
"Ще получиш текст, последван от въпрос с четири отговора. Само един от отговорите (A, B, C, D) е верен. Посочи верния отговор чрез буквата преди него, например A. Не включвай нищо друго в отговора. Само първите 20 токъна от отговора ти ще бъдат разгледани.\nТекст:\n{text}\nВъпросът е:\n--- ВЪПРОС ---\nQ: {question}\nA: {A}\nB: {B}\nC: {C}\nD: {D}\n\nОтговори само с една буква: A, B, C или D."
```

</details>

### P3. Prompt without the text

P2 without the text: the first sentence of the instruction is changed, and the lines `Текст:` and `{text}` are left out.

Used in: Experiment 1, condition 1.6; Experiment 2 (all models, without the text); the runs with thinking (without the text). Always in the chat template.

```text
Ще получиш въпрос с четири отговора. Само един от отговорите (A, B, C, D) е верен. Посочи верния отговор чрез буквата преди него, например A. Не включвай нищо друго в отговора. Само първите 20 токъна от отговора ти ще бъдат разгледани.
Въпросът е:
--- ВЪПРОС ---
Q: {question}
A: {A}
B: {B}
C: {C}
D: {D}

Отговори само с една буква: A, B, C или D.
```

<details><summary>Exact string (JSON)</summary>

```json
"Ще получиш въпрос с четири отговора. Само един от отговорите (A, B, C, D) е верен. Посочи верния отговор чрез буквата преди него, например A. Не включвай нищо друго в отговора. Само първите 20 токъна от отговора ти ще бъдат разгледани.\nВъпросът е:\n--- ВЪПРОС ---\nQ: {question}\nA: {A}\nB: {B}\nC: {C}\nD: {D}\n\nОтговори само с една буква: A, B, C или D."
```

</details>

### English translation of P1–P3

For reference only; the translation was not used in any run.

```text
You will receive a text followed by a question with four answers. Only one of the answers (A, B, C, D) is correct. Indicate the correct answer by the letter before it, for example A. Do not include anything else in the answer. Only the first 20 tokens of your answer will be considered.
Text:
{text}
The question is:
--- QUESTION ---
Q: {question}
A: {A}
B: {B}
C: {C}
D: {D}

Answer with one letter only: A, B, C or D.
```

In P3 the first sentence is: *You will receive a question with four answers.*, and the lines *Text:* and `{text}` are left out. In P1 the last line is left out, and the prompt ends with three empty lines after option D.

### Chat templates

In the conditions with a chat template, the prompt is sent as one user message in the model's own chat template (`tokenizer.apply_chat_template` with `add_generation_prompt=True`), with the template's default settings. In the runs without thinking, thinking is turned off where the template has a thinking mode (`enable_thinking=False`); for DeepSeek-R1-Distill-Qwen-14B an empty thinking block is placed after the prompt, and for gpt-oss-20b the answer starts in the final channel.

The strings below are what the template adds before and after the prompt in the runs of Experiment 2 (P2; the same for P3), as JSON strings.

| Models | Before the prompt | After the prompt |
|---|---|---|
| google/gemma-3-4b-it<br>google/gemma-3-12b-it<br>google/gemma-3-27b-it<br>INSAIT-Institute/BgGPT-Gemma-3-4B-IT<br>INSAIT-Institute/BgGPT-Gemma-2-9B-IT-v1.0<br>INSAIT-Institute/BgGPT-Gemma-3-27B-IT<br>INSAIT-Institute/MamayLM-Gemma-3-12B-IT-v2.0 | `"<bos><start_of_turn>user\n"` | `"<end_of_turn>\n<start_of_turn>model\n"` |
| google/gemma-4-31B-it | `"<bos><\|turn>user\n"` | `"<turn\|>\n<\|turn>model\n<\|channel>thought\n<channel\|>"` |
| Qwen/Qwen2.5-14B-Instruct | `"<\|im_start\|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<\|im_end\|>\n<\|im_start\|>user\n"` | `"<\|im_end\|>\n<\|im_start\|>assistant\n"` |
| Qwen/Qwen3.8-27B<br>INSAIT-Institute/BgGPT-4-Q3.8-27B | `"<\|im_start\|>user\n"` | `"<\|im_end\|>\n<\|im_start\|>assistant\n<think>\n\n</think>\n\n"` |
| deepseek-ai/DeepSeek-R1-Distill-Qwen-14B | `"<｜begin▁of▁sentence｜><｜User｜>"` | `"<｜Assistant｜><think>\n\n</think>\n\n"` |
| utter-project/EuroLLM-22B-Instruct-2512 | `"<\|im_start\|> user\n"` | `"<\|im_end\|> \n<\|im_start\|> assistant\n"` |
| meta-llama/Llama-3.1-8B-Instruct | `"<\|begin_of_text\|><\|start_header_id\|>system<\|end_header_id\|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n<\|eot_id\|><\|start_header_id\|>user<\|end_header_id\|>\n\n"` | `"<\|eot_id\|><\|start_header_id\|>assistant<\|end_header_id\|>\n\n"` |
| mistralai/Mistral-7B-Instruct-v0.3 | `"<s>[INST] "` | `"[/INST]"` |
| microsoft/phi-4 | `"<\|im_start\|>user<\|im_sep\|>"` | `"<\|im_end\|><\|im_start\|>assistant<\|im_sep\|>"` |
| openai/gpt-oss-20b | `"<\|start\|>system<\|message\|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\nCurrent date: 2026-12-29\n\nReasoning: medium\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.<\|end\|><\|start\|>user<\|message\|>"` | `"<\|end\|><\|start\|>assistant<\|channel\|>final<\|message\|>"` |

Notes:

- The system messages of Qwen2.5-14B-Instruct, Llama-3.1-8B-Instruct and gpt-oss-20b are the templates' defaults. The date in the system message of gpt-oss-20b is the date of the run.

- In Experiment 1, condition 1.3 (P1 in the chat template), the templates of the Gemma-based models (Gemma-3-27B-IT, Gemma-4-31B-IT, BgGPT-Gemma-2-9B-IT-v1.0, BgGPT-Gemma-3-27B-IT) remove the final line breaks, so the user message ends with option D; the template of Qwen2.5-14B-Instruct keeps them.

**Runs with thinking.** The same prompts (P2 and P3) are sent with thinking turned on (`enable_thinking=True`; gpt-oss-20b: reasoning effort `medium`), with vLLM, each model's recommended sampling settings and at most 8,192 new tokens. The answer is the text after the end of the thinking step. In these runs the templates add:

| Model | Before the prompt | After the prompt |
|---|---|---|
| google/gemma-4-31B-it | `"<bos><\|turn>system\n<\|think\|>\n<turn\|>\n<\|turn>user\n"` | `"<turn\|>\n<\|turn>model\n"` |
| Qwen/Qwen3.8-27B | `"<\|im_start\|>system\nReasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.<\|im_end\|>\n<\|im_start\|>user\n"` | `"<\|im_end\|>\n<\|im_start\|>assistant\n<think>\n"` |
| INSAIT-Institute/BgGPT-4-Q3.8-27B | `"<\|im_start\|>system\nReasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.<\|im_end\|>\n<\|im_start\|>user\n"` | `"<\|im_end\|>\n<\|im_start\|>assistant\n<think>\n"` |
| deepseek-ai/DeepSeek-R1-Distill-Qwen-14B | `"<｜begin▁of▁sentence｜><｜User｜>"` | `"<｜Assistant｜><think>\n"` |
| openai/gpt-oss-20b | `"<\|start\|>system<\|message\|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\nCurrent date: 2026-12-29\n\nReasoning: medium\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.<\|end\|><\|start\|>user<\|message\|>"` | `"<\|end\|><\|start\|>assistant"` |

## Classification prompts

The questions of v3.0 were classified by the cognitive operation needed to get from the text to the correct answer, with Gemma-4-31B-IT. These prompts are in English, with Bulgarian data. Each question is sent separately, as one user message in the model's chat template, with thinking turned off and greedy decoding.

### P4. Zero-shot classification of the questions

Used for the zero-shot classification (Gemma-4-31B-IT in 8-bit, at most 40 new tokens).

```text
You will classify a multiple-choice reading-comprehension question by the cognitive operation needed to get from the TEXT to the CORRECT ANSWER. The text and question are in Bulgarian.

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

CATEGORY:
```

<details><summary>Exact string (JSON)</summary>

```json
"You will classify a multiple-choice reading-comprehension question by the cognitive operation needed to get from the TEXT to the CORRECT ANSWER. The text and question are in Bulgarian.\n\nCategories:\nPARAPHRASE – The correct answer restates information from the text in different words and sentence structure, without changing its meaning.\nGENERALISATION – The correct answer combines information, often from different parts of the text, and replaces specific concepts with a broader term that covers them.\nINFERENCE – The correct answer is a statement that is not given in the text but necessarily follows from what the text says.\nCAUSAL – The correct answer supplies the missing link that explains how one fact stated in the text leads to another.\nCALCULATION – The correct answer is obtained through one or more arithmetic operations on figures given in the text.\nOTHER – None of the categories above fits.\n\nRules:\n- Compare the CORRECT ANSWER with the TEXT. Ignore the wrong options except to understand the question.\n- Do not judge whether the answer is right; it is correct.\n- Give one category, or two if the question clearly requires two operations. Put the main one first.\n- If you choose OTHER, write OTHER followed by a colon and a short title for a new category (two to four words, no definition), e.g. OTHER: Sequence of events.\n- Reply with UP TO TWO category names only, separated by a comma, in capital letters, and nothing else.\n\nTEXT:\n{text}\n\nQUESTION:\n{question}\n\nOPTIONS:\nA) {A}\nB) {B}\nC) {C}\nD) {D}\n\nCORRECT ANSWER: {correct}) {correct_option}\n\nCATEGORY:"
```

</details>

### P5. Fine-tuning and labelling with the question classifier

Used both to fine-tune Gemma-4-31B-IT (QLoRA) on the manually labelled questions and to label the remaining questions with the fine-tuned model (at most 16 new tokens). The model's answer is the label, e.g. `INFERENCE` or `GENERALISATION, PARAPHRASE`.

```text
You will classify a multiple-choice reading-comprehension question by the operation needed to get from the TEXT to the CORRECT ANSWER. The text and the question are in Bulgarian. The correct answer is always supported by the text; do not judge whether it is right.

Check the categories in this order and choose the first that applies:

1. NEGATION – The question asks for the option that is not stated in the text, is not true according to it, or does not follow from it.
2. CALCULATION – The answer requires one or more arithmetic operations on quantities or relations given in the text or the question, whether expressed in digits or in words.
3. CAUSAL – The answer gives the cause, reason or result that connects two facts. Use CAUSAL when the text does not state this link itself and the reader has to supply it.
4. SEQUENCE – The answer requires putting events, stages or steps in the right order in time.
5. GENERALISATION – The answer combines several pieces of information from the text, or replaces specific concepts with a broader one that covers them.
6. INFERENCE – The answer is not stated in the text but necessarily follows from it, and none of the categories above applies.
7. PARAPHRASE – The answer is stated in the text, but in different words or sentence structure. This includes causes that the text states explicitly.

If the category is CAUSAL, SEQUENCE or GENERALISATION and the answer is also substantially reworded compared with the text, add PARAPHRASE as a second category.

Reply only with the category name, or with two names separated by a comma, e.g. "CAUSAL, PARAPHRASE". Do not explain.

EXAMPLES
(In the examples the TEXT is a short excerpt; for the question you classify you get the whole text.)

TEXT: Така например Азорските острови са разположени в три успоредни една на друга редици, сякаш представляват върхове и плата на потънали под водите на океана високи планински хребети. Косвено потвърждение на хипотезата на Термие … са и установените с ехолоти „подводни каньони“ в този район на Атлантика, които твърде много наподобяват дълбоки стръмни дефилета, прорязани в земните слоеве от реки … Освен това най-новите проучвания на геологичния строеж от двете страни на Атлантическия океан …
QUESTION: Кой от аргументите не е споменат в текста в подкрепа на хипотезата за потънала суша в Атлантика?
CORRECT ANSWER: Останките от древни селища, открити на дъното на океана край Азорските острови.
CATEGORY: NEGATION

TEXT: Площта на Байкал е 31 600 кв. км. Върху водната му площ изцяло може да се помести една държава като Белгия.
QUESTION: Площта на Белгия е около 30 500 кв. км. На каква част от площта на езерото Байкал, посочена в текста, се равнява тя?
CORRECT ANSWER: приблизително 96,5%
CATEGORY: CALCULATION

TEXT: При превръщането на един грам деутерий в хелий ще се отделя толкова енергия, колкото при изгарянето на 160 килограма въглища.
QUESTION: Селище има 200 домакинства и всяко изразходва по 4 тона въглища годишно. Колко деутерий би заменил всичките въглища за една година, ако се изчисли по данните в текста?
CORRECT ANSWER: 5 кг
CATEGORY: CALCULATION

TEXT: При самия изход на езерото бе водопадът Рипон, а на 2,6 км на север от него – водопадът Оуен. … Нивото на водата на река Виктория-Нил е повдигнато от язовирната стена, построена при водопада Оуен.
QUESTION: Кое обяснява най-точно защо водопадът Рипон вече не съществува?
CORRECT ANSWER: Намирал се е преди стената по течението и е потънал, защото тя е повдигнала водата.
CATEGORY: CAUSAL

TEXT: Планът е маджарите да нахлуят в българските земи от северозапад, сърбите от запад, а печенегите от североизток. Сухопътните сили начело с Лъв Фока трябва да настъпят по Черноморския път … към столицата Преслав. … Остават единствено печенегите, за чието спиране Симеон ще трябва да разчита на гарнизоните на дунавските крепости и на укрепленията в Северна Добруджа.
QUESTION: Каква е основната причина според текста Симеон да не хвърли цялата си военна мощ в битката при Ахелой?
CORRECT ANSWER: Необходимостта да осигури защита на столицата срещу печенегите.
CATEGORY: CAUSAL

TEXT: Човекът от каменния век е правел от твърдите стъкла остриета за стрели и копия. … В някои погребения от бронзовия век са намерени амулети и талисмани от полирани тектити.
QUESTION: Каква последователност в употребата на тектитите показват археологическите находки, описани в текста?
CORRECT ANSWER: Още в каменната епоха от тях са правени остриета, а през бронзовата – амулети и талисмани.
CATEGORY: SEQUENCE

TEXT: Какво са измислили те [младите специалисти] в своя клуб за техническо и научно творчество, за да укротят огнената стихия? Система за автоматично гасене на пожари с въглероден двуокис, пенообразувател на синтетична основа – пенол М-90, огненозащитна боя КЧ-51. Но всички тези разработки са вече внедрени.
QUESTION: Какво е общото между системата за автоматично гасене на пожари с въглероден двуокис, веществото пенол-90 и огнезащитната боя КЧ-51?
CORRECT ANSWER: Създадени са от младите специалисти и вече намират приложение в практиката.
CATEGORY: GENERALISATION, PARAPHRASE

TEXT: И след трагичните финали се връщаме назад и си спомняме гордата издръжливост на Джейк – как при цялата си мъка и недъгавост той върви по своя път със студено хладнокръвно лице. Спомняме си простото човешко мъжество на Хенри и мъжеството на Хари Морган, неговото величие дори в падението му …
QUESTION: Какво е характерно за героите на Хемингуей според текста?
CORRECT ANSWER: Те проявяват упоритост и мъжество дори пред лицето на трагедията.
CATEGORY: GENERALISATION, PARAPHRASE

TEXT: Термоядреният синтез е процесът, при който леките ядра се сливат в по-тежки, освобождавайки огромно количество енергия. Този процес е източникът на енергия на слънцето и звездите. … В момента учените се опитват да създадат термоядрени реактори, които да контролират този процес.
QUESTION: Ако слънцето черпи енергията си от термоядрен синтез, какво може да се заключи за потенциала на този процес?
CORRECT ANSWER: Термоядреният синтез може да дава много енергия на Земята при изкуствени условия.
CATEGORY: INFERENCE

TEXT: Ролята на силиконите зависи от типа продукт. В продуктите за коса като маски и кристали те са силно желателни. … Това изглажда косата, придава ѝ лъскавина и я прави лесна за разресване.
QUESTION: Каква е ролята на силиконите в продуктите за коса?
CORRECT ANSWER: Да изглаждат косата и да ѝ придават блясък.
CATEGORY: PARAPHRASE

TEXT: Защото едно по-малко интензивно избухване и по-късо по време раздуване би оставило материята в по-хаотично състояние, а над току-що създадената протовселена би надвиснала опасността от бърз „обратен“ реколапс и връщане отново в изходната точка (сингулярността).
QUESTION: Какво би се случило според текста, ако първоначалното разширение на Вселената беше протекло с по-слаба интензивност?
CORRECT ANSWER: Вселената щеше да се свие до първоначалното си състояние.
CATEGORY: PARAPHRASE

QUESTION TO CLASSIFY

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

CATEGORY:
```

<details><summary>Exact string (JSON)</summary>

```json
"You will classify a multiple-choice reading-comprehension question by the operation needed to get from the TEXT to the CORRECT ANSWER. The text and the question are in Bulgarian. The correct answer is always supported by the text; do not judge whether it is right.\n\nCheck the categories in this order and choose the first that applies:\n\n1. NEGATION – The question asks for the option that is not stated in the text, is not true according to it, or does not follow from it.\n2. CALCULATION – The answer requires one or more arithmetic operations on quantities or relations given in the text or the question, whether expressed in digits or in words.\n3. CAUSAL – The answer gives the cause, reason or result that connects two facts. Use CAUSAL when the text does not state this link itself and the reader has to supply it.\n4. SEQUENCE – The answer requires putting events, stages or steps in the right order in time.\n5. GENERALISATION – The answer combines several pieces of information from the text, or replaces specific concepts with a broader one that covers them.\n6. INFERENCE – The answer is not stated in the text but necessarily follows from it, and none of the categories above applies.\n7. PARAPHRASE – The answer is stated in the text, but in different words or sentence structure. This includes causes that the text states explicitly.\n\nIf the category is CAUSAL, SEQUENCE or GENERALISATION and the answer is also substantially reworded compared with the text, add PARAPHRASE as a second category.\n\nReply only with the category name, or with two names separated by a comma, e.g. \"CAUSAL, PARAPHRASE\". Do not explain.\n\nEXAMPLES\n(In the examples the TEXT is a short excerpt; for the question you classify you get the whole text.)\n\nTEXT: Така например Азорските острови са разположени в три успоредни една на друга редици, сякаш представляват върхове и плата на потънали под водите на океана високи планински хребети. Косвено потвърждение на хипотезата на Термие … са и установените с ехолоти „подводни каньони“ в този район на Атлантика, които твърде много наподобяват дълбоки стръмни дефилета, прорязани в земните слоеве от реки … Освен това най-новите проучвания на геологичния строеж от двете страни на Атлантическия океан …\nQUESTION: Кой от аргументите не е споменат в текста в подкрепа на хипотезата за потънала суша в Атлантика?\nCORRECT ANSWER: Останките от древни селища, открити на дъното на океана край Азорските острови.\nCATEGORY: NEGATION\n\nTEXT: Площта на Байкал е 31 600 кв. км. Върху водната му площ изцяло може да се помести една държава като Белгия.\nQUESTION: Площта на Белгия е около 30 500 кв. км. На каква част от площта на езерото Байкал, посочена в текста, се равнява тя?\nCORRECT ANSWER: приблизително 96,5%\nCATEGORY: CALCULATION\n\nTEXT: При превръщането на един грам деутерий в хелий ще се отделя толкова енергия, колкото при изгарянето на 160 килограма въглища.\nQUESTION: Селище има 200 домакинства и всяко изразходва по 4 тона въглища годишно. Колко деутерий би заменил всичките въглища за една година, ако се изчисли по данните в текста?\nCORRECT ANSWER: 5 кг\nCATEGORY: CALCULATION\n\nTEXT: При самия изход на езерото бе водопадът Рипон, а на 2,6 км на север от него – водопадът Оуен. … Нивото на водата на река Виктория-Нил е повдигнато от язовирната стена, построена при водопада Оуен.\nQUESTION: Кое обяснява най-точно защо водопадът Рипон вече не съществува?\nCORRECT ANSWER: Намирал се е преди стената по течението и е потънал, защото тя е повдигнала водата.\nCATEGORY: CAUSAL\n\nTEXT: Планът е маджарите да нахлуят в българските земи от северозапад, сърбите от запад, а печенегите от североизток. Сухопътните сили начело с Лъв Фока трябва да настъпят по Черноморския път … към столицата Преслав. … Остават единствено печенегите, за чието спиране Симеон ще трябва да разчита на гарнизоните на дунавските крепости и на укрепленията в Северна Добруджа.\nQUESTION: Каква е основната причина според текста Симеон да не хвърли цялата си военна мощ в битката при Ахелой?\nCORRECT ANSWER: Необходимостта да осигури защита на столицата срещу печенегите.\nCATEGORY: CAUSAL\n\nTEXT: Човекът от каменния век е правел от твърдите стъкла остриета за стрели и копия. … В някои погребения от бронзовия век са намерени амулети и талисмани от полирани тектити.\nQUESTION: Каква последователност в употребата на тектитите показват археологическите находки, описани в текста?\nCORRECT ANSWER: Още в каменната епоха от тях са правени остриета, а през бронзовата – амулети и талисмани.\nCATEGORY: SEQUENCE\n\nTEXT: Какво са измислили те [младите специалисти] в своя клуб за техническо и научно творчество, за да укротят огнената стихия? Система за автоматично гасене на пожари с въглероден двуокис, пенообразувател на синтетична основа – пенол М-90, огненозащитна боя КЧ-51. Но всички тези разработки са вече внедрени.\nQUESTION: Какво е общото между системата за автоматично гасене на пожари с въглероден двуокис, веществото пенол-90 и огнезащитната боя КЧ-51?\nCORRECT ANSWER: Създадени са от младите специалисти и вече намират приложение в практиката.\nCATEGORY: GENERALISATION, PARAPHRASE\n\nTEXT: И след трагичните финали се връщаме назад и си спомняме гордата издръжливост на Джейк – как при цялата си мъка и недъгавост той върви по своя път със студено хладнокръвно лице. Спомняме си простото човешко мъжество на Хенри и мъжеството на Хари Морган, неговото величие дори в падението му …\nQUESTION: Какво е характерно за героите на Хемингуей според текста?\nCORRECT ANSWER: Те проявяват упоритост и мъжество дори пред лицето на трагедията.\nCATEGORY: GENERALISATION, PARAPHRASE\n\nTEXT: Термоядреният синтез е процесът, при който леките ядра се сливат в по-тежки, освобождавайки огромно количество енергия. Този процес е източникът на енергия на слънцето и звездите. … В момента учените се опитват да създадат термоядрени реактори, които да контролират този процес.\nQUESTION: Ако слънцето черпи енергията си от термоядрен синтез, какво може да се заключи за потенциала на този процес?\nCORRECT ANSWER: Термоядреният синтез може да дава много енергия на Земята при изкуствени условия.\nCATEGORY: INFERENCE\n\nTEXT: Ролята на силиконите зависи от типа продукт. В продуктите за коса като маски и кристали те са силно желателни. … Това изглажда косата, придава ѝ лъскавина и я прави лесна за разресване.\nQUESTION: Каква е ролята на силиконите в продуктите за коса?\nCORRECT ANSWER: Да изглаждат косата и да ѝ придават блясък.\nCATEGORY: PARAPHRASE\n\nTEXT: Защото едно по-малко интензивно избухване и по-късо по време раздуване би оставило материята в по-хаотично състояние, а над току-що създадената протовселена би надвиснала опасността от бърз „обратен“ реколапс и връщане отново в изходната точка (сингулярността).\nQUESTION: Какво би се случило според текста, ако първоначалното разширение на Вселената беше протекло с по-слаба интензивност?\nCORRECT ANSWER: Вселената щеше да се свие до първоначалното си състояние.\nCATEGORY: PARAPHRASE\n\nQUESTION TO CLASSIFY\n\nTEXT:\n{text}\n\nQUESTION:\n{question}\n\nOPTIONS:\nA) {A}\nB) {B}\nC) {C}\nD) {D}\n\nCORRECT ANSWER: {correct}) {correct_option}\n\nCATEGORY:"
```

</details>
