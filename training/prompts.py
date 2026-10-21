"""
Shared prompt definitions for the eligibility-extraction task, used by both
the data-prep script (training/prepare_mlx_data.py) and the fine-tuning
script (training/train_lora.py) -- and, later, the eval harness -- so the
fine-tuned model is trained and evaluated against the exact same
instruction it will see at inference time.

This is a DIFFERENT prompt from the one in data/generate_gold_labels_deepseek.py.
That one used forced tool-calling (DeepSeek/Claude producing a structured
tool_use block); Mistral here is being fine-tuned to emit the JSON directly
as plain text, since open-weights base/instruct models don't have an
equivalent hosted-API guarantee of schema-conformant tool output. The
schema itself matches prepare_finetune_dataset.py's canonicalized output
(text blocks for criteria, not lists) -- keep these three files in sync if
you change the schema.
"""

import re

BASE_MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.3"

# Must match what train_lora.py passes as --max-seq-length to mlx_lm.lora.
# prepare_mlx_data.py truncates the ELIGIBILITY TEXT (never the assistant
# completion) to fit inside this budget -- see that file for why: mlx_lm.lora
# truncates from the right, which would otherwise cut off the assistant's
# JSON completion on long documents and produce a NaN loss (division by
# zero over zero unmasked tokens).
MAX_SEQ_LENGTH = 4096

# NOTE: there is deliberately NO system message. Mistral-7B-Instruct-v0.3's
# chat template only renders a system message when the user turn is the LAST
# message in the list. mlx_lm.lora computes its prompt-mask offset from
# messages[:-1] (user turn last -> system prompt rendered), but tokenizes the
# full conversation (assistant last -> system prompt silently DROPPED). The
# offset then overshoots the real assistant start by the length of the
# system prompt (~213 tokens here): short completions end up with zero
# trainable tokens (0/0 = NaN loss) and long ones are only partially trained.
# Putting the instructions in the user turn avoids the mismatch entirely.
EXTRACTION_INSTRUCTIONS = """You are a precise clinical trial data extractor. You extract \
structured information ONLY from the exact text provided -- never use outside \
medical knowledge to infer, complete, or correct anything. If a field is not \
explicitly stated in the text, its value must be null (for scalars) or an \
empty string (for text fields). Respond with ONLY a single JSON object matching \
this schema, with no explanation, no markdown code fences, and no text before or after it:

{
  "min_age": string or null (e.g. "18 years"),
  "max_age": string or null (e.g. "65 years"),
  "sex": "ALL" | "FEMALE" | "MALE",
  "inclusion_criteria_text": string (one criterion per line, prefixed with "- "),
  "exclusion_criteria_text": string (one criterion per line, prefixed with "- ")
}"""


def unescape_markdown(text: str) -> str:
    """Undo CommonMark backslash escapes (\\< \\> \\% \\* ...) that
    ClinicalTrials.gov leaves in eligibility text. Applied to training/eval
    inputs by data/prepare_finetune_dataset.py -- call it on any new text you
    send to the model, and keep it identical to that file's copy. Leaving the
    escapes in caused the model to copy things like `\\%` into its JSON
    output, which is an invalid JSON escape and broke parsing."""
    return re.sub(r"\\([!-/:-@\[-`{-~])", r"\1", text)


def build_instruction_prompt(eligibility_text: str) -> str:
    """The single user-turn prompt used for training AND evaluation."""
    return (
        f"{EXTRACTION_INSTRUCTIONS}\n\n"
        "Extract eligibility fields from this clinical trial text. "
        "Preserve specific clinical detail (lab values, dosages, time windows) "
        "rather than summarizing it away.\n\n"
        f"Eligibility text:\n\"\"\"\n{eligibility_text}\n\"\"\""
    )


def build_messages(eligibility_text: str) -> list:
    """Chat messages for inference/eval (no assistant turn)."""
    return [{"role": "user", "content": build_instruction_prompt(eligibility_text)}]
