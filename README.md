# Description

Fine-tune Mistral 7 with QLoRA on structured
extraction into a fixed JSON schema from the
messy domain text in clinical_raw_trials.jsonl.
Then, build a proper evaluation harness that
compares the base model against your fine-tuned
version on held-out examples with both automated
metrics and an LLM-as-judge rubric. Finally, serve the
result behind a small vLLM endpoint.

# Plan

* Hugging Face transformers + PEFT
* bitsandbytes for QLoRA
* vLLM for serving
* a lightweight eval framework
* a results dashboard


