# llm-finetune-eval-harness

Fine-tunes Mistral-7B-Instruct to extract a fixed JSON schema from messy ClinicalTrials.gov
eligibility text on a laptop (Apple Silicon, MLX). Evaluates it against the base model
and a few-shot baseline with automated metrics and an LLM judge, and serves it behind an
OpenAI-compatible endpoint.

The fine-tuned model returns schema-valid JSON on 100% of 183 held-out examples
(few-shot: 86.3%, base: 0%) and improves the 0-1 content composite by 0.037 over base and 0.053
over few-shot (95% CIs exclude zero).

## The task

- Input: the free-text "eligibility criteria" block of a ClinicalTrials.gov study.
- Output: JSON with `min_age`, `max_age`, `sex`, `inclusion_criteria_text`, `exclusion_criteria_text`.
- Why this task:
  - messy real-world text
  - a checkable schema
  - a clear gap between prompting and fine-tuning to measure

This is an example extraction:

```text
NCT07896304: Intravenous Dexamethasone to Prolong Caudal Block Analgesia in Children Undergoing Hip Surgery

{
  "min_age": "6 months",
  "max_age": "9 years",
  "sex": "ALL",
  "inclusion_criteria_text": "- Children aged 6 months to 9 years\n- Body weight of 20 kg or less\n- ASA physical status I or II\n- Scheduled for surgery for unilateral or bilateral developmental dysplasia of the hip\n- Eligible for caudal analgesia\n- Written informed consent from a parent",
  "exclusion_criteria_text": "- Parental refusal\n- Contraindication to inhalational induction with sevoflurane\n- Contraindication to caudal block\n- Coagulation disorder or anticoagulant treatment\n- Allergy to local anesthetics\n- Intellectual disability\n- Corticosteroid treatment in the days before surgery"
}
```

## Results

Test set: 183 held-out examples (182 unique trials), split by NCT ID, so no trial ID appears in
both train and test.
Three arms use identical 4-bit weights and greedy decoding: `base` (zero-shot), `fewshot`
(2 in-context examples), `finetuned` (LoRA adapter). Brackets are 95% bootstrap CIs.

**Format reliability (strict)**

|                           | base  | fewshot | finetuned |
|---------------------------|-------|---------|-----------|
| Valid JSON, nothing else  | 98.4% | 95.1%   | 100.0%    |
| Valid JSON + exact schema | 0.0%  | 86.3%   | 100.0%    |

**Extraction accuracy (content view, after forgiving format deviations)**

|                        | base              | fewshot           | finetuned         |
|------------------------|-------------------|-------------------|-------------------|
| Composite              | 0.95 [0.92, 0.96] | 0.93 [0.90, 0.96] | 0.98 [0.97, 0.99] |
| Inclusion criterion-F1 | 86.9%             | 89.3%             | 96.4%             |
| Exclusion criterion-F1 | 94.3%             | 92.8%             | 97.4%             |

"Composite" is the mean of exact match on min age, max age and sex,
plus the two criterion-F1 scores.

Paired differences (content composite): finetuned - fewshot +0.053 [+0.026, +0.085];
finetuned - base +0.037 [+0.022, +0.055]; fewshot - base -0.016 [-0.053, +0.018] (not significant).

![comparison](eval/sample_results/results_v2/comparison.png)

**How to read this**

"Accuracy" here means agreement with DeepSeek's labels.

The fine-tuned model reliably returned valid JSON in the exact schema on all 183 test examples
(few-shot: 86.3%, base: 0%). The base model returned the inclusion and exclusion criteria as
lists. Against the base model, about 90% of the strict composite gap (0.98 vs. 0.58)
comes from this format difference. Against few-shot, it's about a third.

On content alone, fine-tuning gives a small but real gain (+0.037 over base, +0.053 over
few-shot; both CIs exclude zero). The gain is small partly because the base model is already
good (0.95).

Few-shot didn't help content (-0.016, not significant) and produced valid JSON slightly less
often than base (95.1% vs 98.4%).

Arms rarely added unsupported criteria by the ungrounded-line check (0.0 to 0.3% of lines).

The LLM judge's scores sit near the ceiling (4.7-5.0) and correlate only modestly with the
automated metrics (Spearman 0.30), so I treat it as a sanity check rather than evidence.

Full tables, judge scores and the lowest-scoring examples: `eval/sample_results/results_v2/RESULTS.md`.

## Approach

### Data
- Source: ClinicalTrials.gov API v2. 2,400 records (2,368 unique trials): 300 completed studies
  with at least 200 characters of eligibility text for each of eight conditions (diabetes, breast
  cancer, Alzheimer disease, rheumatoid arthritis, major depressive disorder, hypertension, asthma,
  Parkinson disease).
- Gold labels: generated with DeepSeek (`deepseek-chat`, forced tool-calling for structured
  output). 2,386 of the 2,400 records were labeled; the other 14 had no label after the retry and
  are not in the dataset. One labeled record (NCT06884462, a 326-character source text) was flagged
  by the script's suspicious-output check and is still in the dataset. The console output of the
  labeling run was not saved, so these counts were reconstructed from the data files.
- 25 gold labels were checked by hand and found to be good.
- Split by NCT ID: 2,021 train / 182 validation / 183 test examples.
- Criteria are canonicalized into one text block per side so inconsistent list-splitting
  stops being a variable.
- Cleaning (`data/prepare_finetune_dataset.py`): the string `"null"` in age fields becomes a real
  null, ages are normalized to one form (e.g. `"18 years"`), the `healthy_volunteers_accepted`
  label is dropped, and Markdown escapes are removed from the source text. The split is the same
  as in the first (v1) run.

### Model and training
- Base: `mistralai/Mistral-7B-Instruct-v0.3`, 4-bit quantized with MLX, LoRA on the last 16 layers
  (QLoRA-style: frozen 4-bit base, trainable adapter).
- Batch size 1 with 4-step gradient accumulation, learning rate 1e-5, 1,000 iterations,
  max sequence length 4,096, loss on the completion only (`--mask-prompt`), gradient checkpointing.
- Hardware: Apple M2 Max, 32 GB. Training took about 2 h 10 min.
- Why MLX instead of transformers + PEFT + bitsandbytes + vLLM: bitsandbytes has no Apple
  Silicon backend and vLLM needs CUDA.
- Loss: final train loss 0.038. Validation loss was 0.262 at the first iteration and 0.028 at the
  last, but was noisy in between (0.022 to 0.145).

### Evaluation harness
- Metrics: JSON validity (strict and lenient), schema conformance, exact match on age/sex,
  token-F1 and criterion-level F1 on the free-text fields, and an "ungrounded line" check
  (predicted lines not supported by the source text).
- LLM judge: DeepSeek, reference-free (sees only the source text and the extraction, not the gold
  label) and blind to which arm produced the output. Reference-free because the gold labels
  also came from DeepSeek.
- Statistics: bootstrap CIs over trials; paired bootstrap for differences between arms.

### Serving
- `serving/serve.py` runs mlx-lm's OpenAI-compatible server. The default adapter mode serves
  exactly the evaluated model. It is a development server, not a production one.
- `serving/extract_client.py` is a command-line client that takes an NCT ID, a text file or stdin.
- `serving/fuse_and_verify.py` merges the adapter into the base model and measures how far
  re-quantization changes the outputs.

## What went wrong (and how it was fixed)

1. **NaN loss from a chat-template mismatch.** Mistral's template drops the system message
   unless the user turn is last, but mlx-lm computes its prompt mask from `messages[:-1]`
   (where the system prompt is rendered). The mask started ~213 tokens too late: ~27% of
   examples had zero trainable tokens (0/0 = NaN) and the rest trained on only ~a third of the
   completion. Found by replicating the masking logic on the real data. Fix: instructions moved
   into the user turn, a mask-integrity check in data prep, and a NaN guard that stops a poisoned run.
   (An earlier hypothesis, right-truncation of long documents, was a real but secondary bug.)
2. **Gold-label artifacts were scored as model errors.** The v1 evaluation exposed the literal
   string `"null"` in age fields, mixed age formats, and `healthy_volunteers_accepted` labels the
   text can't support (549 of 556 `false` labels never mention "healthy"). Fixes: normalize ages,
   drop the field, re-train, re-evaluate. The test trials are identical across v1 and v2.
3. **Markdown escapes broke JSON.** Source text contains `\<`, `\%`; the model once copied `\%`,
   an invalid JSON escape. Fix: unescape inputs.
4. **Metrics that hid content quality.** Strict scoring gave the base model 0% on text fields
   because it returned lists. A content-only view was added after seeing v1 results; it is
   disclosed as post hoc.
5. **Metal out-of-memory.** Batch size 4 at 4,096 tokens crashed on the 32 GB machine. Fix: batch
   size 1 with 4-step gradient accumulation, which keeps the same effective batch size.
6. **`huggingface_hub` regression.** Version 1.22.0 and later raised `IncompleteSnapshotError` for
   a snapshot that was not actually incomplete. Fix: downgrade to 1.21.0. A
   [diffusers issue](https://github.com/huggingface/diffusers/issues/14117) describes the same
   root cause.

## Limitations

- Gold labels are DeepSeek's output. Only 25 were checked by hand, and the judge is also DeepSeek.
- `sex` gold sometimes infers from context (e.g. breast cancer cohorts), which the prompt forbids.
- Duplicate records: one test trial (NCT00654563) appears twice, five trials are in both
  validation and test, and one test trial has the same text as a training trial under another ID.
- One small test set, one training run, one seed, greedy decoding.
- Criterion-level F1 depends on the gold's line splitting.
- Remaining model errors: multi-range ages (takes the first range), section misfiling, text
  duplicated across sections.
- Not a clinical tool; not validated for any medical use.

## Reproducing

Setup (Apple Silicon):

```bash
git clone https://github.com/Ramanuj-Sarkar/llm-finetune-eval-harness && cd llm-finetune-eval-harness
python -m venv .venv && source .venv/bin/activate
pip install -r training/requirements-train.txt -r eval/requirements-eval.txt \
    requests jsonschema python-dotenv "huggingface_hub<1.22"
hf auth login            # accept the Mistral terms on its model page if prompted
```

Rebuild the report from the committed outputs (no training, no DeepSeek calls; downloads the
Mistral tokenizer). Run this in a fresh clone, because it writes to `eval/results/`:

```bash
python data/prepare_finetune_dataset.py
python training/prepare_mlx_data.py
mkdir -p eval/results && cp eval/sample_results/results_v2/*.jsonl eval/results/
python eval/report.py
```

Train and evaluate from the committed labeled dataset:

```bash
python data/prepare_finetune_dataset.py
python training/train_lora.py                    # about 2 h 10 min on an M2 Max
export DEEPSEEK_API_KEY=...                      # for the judge
python eval/infer.py && python eval/judge.py && python eval/report.py
python serving/serve.py                          # then: python serving/extract_client.py NCT...
```

Fetching and labeling again is optional. The registry is live and the labels come from an API, so
results will differ. These two scripts read and write in the current directory:

```bash
cd data
python fetch_clinical_trials.py
python generate_gold_labels_deepseek.py          # needs DEEPSEEK_API_KEY
cd ..
```

## Repository layout

```text
data/       fetch, label (DeepSeek), clean + split
training/   prompts (shared), MLX data prep, LoRA training
eval/       inference, metrics, judge, report; sample_results/ = reported runs
serving/    mlx-lm server launcher, client, fuse-and-verify
```

## Notes
- Versions: Python 3.14.7, mlx 0.32.2, mlx-lm 0.31.3, transformers 5.16.1,
  huggingface_hub 1.21.0. Tested on macOS 26.7.3, Apple M2 Max.
- Data: ClinicalTrials.gov records are public; see the
  [terms and conditions](https://clinicaltrials.gov/about-site/terms-conditions).
- Model: Mistral-7B-Instruct-v0.3 is
  [Apache 2.0](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3).
- License: [MIT](LICENSE).
