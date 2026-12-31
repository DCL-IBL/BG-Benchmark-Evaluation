"""run_reasoning_bg.py for reasoning models, with the reasoning step closed before the answer.

Everything (prompt, decoding, 20 new tokens, answer rule, output files) is as in
run_reasoning_bg.py; only the start of the assistant turn is filled in, so that the model
writes the answer at once:
  DeepSeek-R1-Distill:  <｜Assistant｜><think>\\n\\n</think>\\n\\n
  gpt-oss:              <|start|>assistant<|channel|>final<|message|>
(The same endings as in the 22.12 run; Qwen3-type models get them from enable_thinking=False
and are run with run_reasoning_bg.py.)

    python run_nothink.py --model deepseek-ai/DeepSeek-R1-Distill-Qwen-14B --runs greedy notext ...
"""
import sys

import run_reasoning_bg as r
r.END_OF_TURN.append("<\uff5cend\u2581of\u2581sentence\uff5c>")  # DeepSeek end token


def assistant_prefill(rendered):
    if rendered.endswith("<|start|>assistant"):
        return "<|channel|>final<|message|>"
    if rendered.endswith("<think>\n"):
        return "\n</think>\n\n"
    if rendered.endswith("<｜Assistant｜>"):
        return "<think>\n\n</think>\n\n"
    if rendered.rstrip().endswith("</think>"):
        return ""
    sys.exit("run_nothink.py: unknown chat template ending: " + repr(rendered[-80:]))


def encode(tokenizer, chat_template, prompt):
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        chat_template=chat_template,
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=False,
    )
    rendered += assistant_prefill(rendered)
    return tokenizer(rendered, add_special_tokens=False, return_tensors="pt")


r.encode = encode

if __name__ == "__main__":
    r.main()
