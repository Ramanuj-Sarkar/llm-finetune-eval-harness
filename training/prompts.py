"""
Shared prompt definitions for the eligibility-extraction task, used by both
the fine-tuning script (training/train_lora.py) and, later, the eval
harness -- so the fine-tuned model is trained and evaluated against the
exact same instruction it will see at inference time.

This is a DIFFERENT prompt from the one in data/generate_gold_labels_deepseek.py.
That one used forced tool-calling (DeepSeek/Claude producing a structured
tool_use block); Mistral here is being fine-tuned to emit the JSON directly
as plain text, since open-weights base/instruct models don't have an
equivalent hosted-API guarantee of schema-conformant tool output. The
schema itself matches prepare_finetune_dataset.py's canonicalized output
(text blocks for criteria, not lists) -- keep these three files in sync if
you change the schema.
"""

EXTRACTION_SYSTEM_PROMPT = """You are a precise clinical trial data extractor. You extract \
structured information ONLY from the exact text provided -- never use outside \
medical knowledge to infer, complete, or correct anything. If a field is not \
explicitly stated in the text, its value must be null (for scalars) or an \
empty string (for text fields). Respond with ONLY a single JSON object matching \
this schema, with no explanation, no markdown code fences, and no text before or after it:

{
  "min_age": string or null,
  "max_age": string or null,
  "sex": "ALL" | "FEMALE" | "MALE",
  "healthy_volunteers_accepted": boolean or null,
  "inclusion_criteria_text": string (one criterion per line, prefixed with "- "),
  "exclusion_criteria_text": string (one criterion per line, prefixed with "- ")
}"""


def build_user_prompt(eligibility_text: str) -> str:
    return (
        "Extract eligibility fields from this clinical trial text. "
        "Preserve specific clinical detail (lab values, dosages, time windows) "
        "rather than summarizing it away.\n\n"
        f"Eligibility text:\n\"\"\"\n{eligibility_text}\n\"\"\""
    )
