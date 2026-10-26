# Evaluation results

Test set: **183** held-out trials (split by NCT ID from the training data), scored identically for every arm. Brackets are 95% bootstrap CIs over trials. All arms use the same 4-bit Mistral-7B-Instruct-v0.3 weights and greedy decoding; `finetuned` differs only by the LoRA adapter, `fewshot` by 2 in-context examples.

## Output format reliability

| Metric | base | fewshot | finetuned |
|---|---|---|---|
| Valid JSON, nothing else (strict) | 98.4% [96.2, 100.0] | 95.1% [91.8, 97.8] | 100.0% [100.0, 100.0] |
| JSON recoverable (lenient) | 98.9% [97.3, 100.0] | 95.6% [92.3, 98.4] | 100.0% [100.0, 100.0] |
| Strict + exact schema | 0.0% [0.0, 0.0] | 86.3% [81.4, 91.3] | 100.0% [100.0, 100.0] |

## Scalar fields (exact match)

| Metric | base | fewshot | finetuned |
|---|---|---|---|
| min_age exact | 96.7% [94.0, 98.9] | 94.5% [91.3, 97.8] | 99.5% [98.4, 100.0] |
| max_age exact | 96.7% [94.0, 98.9] | 94.0% [90.2, 97.3] | 99.5% [98.4, 100.0] |
| sex exact | 97.3% [94.5, 99.5] | 94.0% [90.2, 97.3] | 98.4% [96.2, 100.0] |

## Free-text criteria vs. gold labels

| Metric | base | fewshot | finetuned |
|---|---|---|---|
| Inclusion token-F1 | 0.0% [0.0, 0.0] | 85.4% [80.4, 90.0] | 98.0% [96.9, 98.9] |
| Exclusion token-F1 | 1.6% [0.0, 3.8] | 86.7% [81.8, 91.2] | 98.4% [96.7, 99.7] |
| Inclusion criterion-F1 | 0.0% [0.0, 0.0] | 82.6% [77.8, 87.5] | 96.4% [94.6, 97.9] |
| Exclusion criterion-F1 | 1.6% [0.0, 3.8] | 85.7% [80.7, 90.1] | 97.4% [95.4, 99.0] |
| Inclusion ungrounded lines (lower=better) | n/a | 0.2% [0.0, 0.6] | 0.0% [0.0, 0.0] |
| Exclusion ungrounded lines (lower=better) | n/a | 0.2% [0.0, 0.6] | 0.0% [0.0, 0.0] |

## Composite (mean of 3 scalar exacts + 2 criterion-F1s; unparseable output = 0)

| Arm | Composite |
|---|---|
| base | 0.58 [0.57, 0.60] |
| fewshot | 0.90 [0.87, 0.93] |
| finetuned | 0.98 [0.98, 0.99] |

## Paired differences in composite

| Comparison | Mean diff [95% CI] | CI excludes 0 |
|---|---|---|
| finetuned - fewshot | +0.080 [+0.050, +0.114] | yes |
| finetuned - base | +0.397 [+0.386, +0.411] | yes |
| fewshot - base | +0.317 [+0.285, +0.348] | yes |

## Content-only view

Scores *what was extracted* after forgiving format deviations: JSON is recovered from prose or invalid escapes, list-valued criteria are joined into lines, the string `"null"` counts as null and ages compare as number+unit (`18` == `18 years`). The strict tables above remain the measure of format reliability. (This view was added after inspecting the v1 results, where format failures and gold-label artifacts were hiding content quality; see the cleaning notes in the README.)

| Metric | base | fewshot | finetuned |
|---|---|---|---|
| min_age exact | 96.7% [94.0, 98.9] | 94.5% [90.7, 97.8] | 99.5% [98.4, 100.0] |
| max_age exact | 97.3% [94.5, 99.5] | 94.0% [90.2, 97.3] | 99.5% [98.4, 100.0] |
| sex exact | 97.3% [94.5, 99.5] | 94.0% [90.2, 97.3] | 98.4% [96.2, 100.0] |
| Inclusion token-F1 | 93.5% [91.1, 95.8] | 92.8% [89.4, 95.8] | 98.0% [97.0, 99.0] |
| Exclusion token-F1 | 96.2% [93.8, 98.1] | 94.1% [90.5, 97.1] | 98.4% [96.7, 99.7] |
| Inclusion criterion-F1 | 86.9% [83.5, 90.1] | 89.3% [85.5, 92.7] | 96.4% [94.4, 97.8] |
| Exclusion criterion-F1 | 94.3% [91.6, 96.6] | 92.8% [89.3, 95.9] | 97.4% [95.4, 98.9] |
| Inclusion ungrounded lines (lower=better) | 0.3% [0.0, 0.8] | 0.2% [0.0, 0.6] | 0.0% [0.0, 0.0] |
| Exclusion ungrounded lines (lower=better) | 0.0% [0.0, 0.0] | 0.2% [0.0, 0.5] | 0.0% [0.0, 0.0] |
| Composite (content view) | 0.95 [0.92, 0.96] | 0.93 [0.90, 0.96] | 0.98 [0.97, 0.99] |
| Parseable output (after repair) | 98.9% [97.3, 100.0] | 95.6% [92.3, 98.4] | 100.0% [100.0, 100.0] |

Paired differences, content-view composite:

| Comparison | Mean diff [95% CI] | CI excludes 0 |
|---|---|---|
| finetuned - fewshot | +0.053 [+0.026, +0.085] | yes |
| finetuned - base | +0.037 [+0.022, +0.055] | yes |
| fewshot - base | -0.016 [-0.053, +0.018] | no |

## LLM judge (DeepSeek, reference-free, blind to arm; 1-5)

Judged only on outputs that parsed as JSON (see the format table for the rest).

| Arm | Judged | Incl. faithful | Incl. complete | Excl. faithful | Excl. complete | Any scalar flagged |
|---|---|---|---|---|---|---|
| base | 181/183 | 4.89 | 4.69 | 4.94 | 4.88 | 4% |
| fewshot | 175/183 | 4.95 | 4.89 | 4.98 | 4.98 | 3% |
| finetuned | 183/183 | 4.98 | 4.95 | 4.96 | 4.96 | 3% |

Judge completeness vs. automated criterion-F1, Spearman rho = **0.30** (n=539, all arms pooled). Because the gold labels and the judge are both DeepSeek, the judge is run reference-free (source text only) so it does not simply reward agreement with its own labeling.

## Generation stats

| Arm | Mean output tokens | Mean latency | Hit max-token cap |
|---|---|---|---|
| base | 447 | 14.1s | 0 |
| fewshot | 446 | 16.1s | 0 |
| finetuned | 443 | 14.5s | 0 |

## Lowest-scoring `finetuned` examples

### test idx 42 (composite 0.73)

**Source (first 700 chars):**
```
Inclusion criteria:

No specific inclusion and exclusion criteria will be provided due to the exploratory character of the study. Patients who have initiated Twynsta tablets according to the recommended and approved usage in Korea will be consecutively enrolled.

Exclusion criteria:

No specific inclusion and exclusion criteria will be provided due to the exploratory character of the study. Patients who have initiated Twynsta tablets according to the recommended and approved usage in Korea will be consecutively enrolled.
```
**Gold:**
```json
{
 "min_age": null,
 "max_age": null,
 "sex": "ALL",
 "inclusion_criteria_text": "- No specific inclusion and exclusion criteria will be provided due to the exploratory character of the study\n- Patients who have initiated Twynsta tablets according to the recommended and approved usage in Korea will be consecutively enrolled",
 "exclusion_criteria_text": "- No specific inclusion and exclusion criteria will be provided due to the exploratory character of the study\n- Patients who have initiated Twynsta tablets according to the recommended and approved usage in Korea will be consecutively enrolled"
}
```
**Prediction:**
```
{
  "min_age": null,
  "max_age": null,
  "sex": "ALL",
  "inclusion_criteria_text": "- Patients who have initiated Twynsta tablets according to the recommended and approved usage in Korea will be consecutively enrolled",
  "exclusion_criteria_text": ""
}
```

### test idx 66 (composite 0.77)

**Source (first 700 chars):**
```
Inclusion Criteria:

* Clinical diagnosis of unilateral arm lymphedema related to breast cancer disease- Age between 18 and 75 years
* 2 cm or greater difference between the affected and unaffected arms in women with breast cancer related lymphedema
* At least 12 months after breast cancer surgery end

Exclusion Criteria:

* current recurrence of breast cancer
* bilateral involvement
* active infection
* presence of metastases
* diabetes mellitus
* hypertension
* pre-existing neuromusculoskeletal and neurological conditions
* edema due to other reasons (e.g., primary lymphedema, lung and heart diseases)
```
**Gold:**
```json
{
 "min_age": "18 years",
 "max_age": "75 years",
 "sex": "FEMALE",
 "inclusion_criteria_text": "- Clinical diagnosis of unilateral arm lymphedema related to breast cancer disease\n- Age between 18 and 75 years\n- 2 cm or greater difference between the affected and unaffected arms in women with breast cancer related lymphedema\n- At least 12 months after breast cancer surgery end",
 "exclusion_criteria_text": "- current recurrence of breast cancer\n- bilateral involvement\n- active infection\n- presence of metastases\n- diabetes mellitus\n- hypertension\n- pre-existing neuromusculoskeletal and neurological conditions\n- edema due to other reasons (e.g., primary lymphedema, lung and heart diseases)"
}
```
**Prediction:**
```
{
  "min_age": "18 years",
  "max_age": "75 years",
  "sex": "ALL",
  "inclusion_criteria_text": "- Clinical diagnosis of unilateral arm lymphedema related to breast cancer disease- Age between 18 and 75 years\n- 2 cm or greater difference between the affected and unaffected arms in women with breast cancer related lymphedema\n- At least 12 months after breast cancer surgery end",
  "exclusion_criteria_text": "- current recurrence of breast cancer\n- bilateral involvement\n- active infection\n- presence of metastases\n- diabetes mellitus\n- hypertension\n- pre-existing neuromusculoskeletal and neurological conditions\n- edema due to other reasons (e.g., primary lymphedema, lung and heart diseases)"
}
```

### test idx 108 (composite 0.79)

**Source (first 700 chars):**
```
PROTOCOL ENTRY CRITERIA:

--Disease Characteristics--

* Diagnosis of severe autoimmune hematologic disease Autoimmune hemolytic anemia OR Immune thrombocytopenia
* Failure of at least 2 standard treatment approaches (e.g., prednisone therapy, splenectomy, intravenous immunoglobulin, or other immunosuppressants)
* Inability to taper prednisone dose to less than 10 mg/day OR Autoimmune neutropenia including the following: Felty's syndrome OR Disorders of large granular lymphocytes with recurrent infections or absolute neutrophil count less than 200/mm3

--Prior/Concurrent Therapy--

* See Disease Characteristics

--Patient Characteristics--

* Age: Not specified
* Performance status: Not spec
```
**Gold:**
```json
{
 "min_age": null,
 "max_age": null,
 "sex": "ALL",
 "inclusion_criteria_text": "- Diagnosis of severe autoimmune hematologic disease: Autoimmune hemolytic anemia OR Immune thrombocytopenia\n- Failure of at least 2 standard treatment approaches (e.g., prednisone therapy, splenectomy, intravenous immunoglobulin, or other immunosuppressants)\n- Inability to taper prednisone dose to less than 10 mg/day OR Autoimmune neutropenia including the following: Felty's syndrome OR Disorders of large granular lymphocytes with recurrent infections or absolute neutrophil count less than 200/mm3\n- Renal: Creatinine no greater than 2.5 mg/dL\n- Cardiovascular: Ejection fraction at least 40%\n- Pulmonary: FVC, FEV1, or DLCO at least 50% predicted\n- Not pregnant or nursing\n- Negative pregnancy test\n- Fertile patients must use effective contraception\n- Not preterminal or moribund",
 "exclusion_criteria_text": ""
}
```
**Prediction:**
```
{
  "min_age": null,
  "max_age": null,
  "sex": "ALL",
  "inclusion_criteria_text": "- Diagnosis of severe autoimmune hematologic disease Autoimmune hemolytic anemia OR Immune thrombocytopenia\n- Failure of at least 2 standard treatment approaches (e.g., prednisone therapy, splenectomy, intravenous immunoglobulin, or other immunosuppressants)\n- Inability to taper prednisone dose to less than 10 mg/day OR Autoimmune neutropenia including the following: Felty's syndrome OR Disorders of large granular lymphocytes with recurrent infections or absolute neutrophil count less than 200/mm3\n- See Disease Characteristics\n- Renal: Creatinine no greater than 2.5 mg/dL\n- Cardiovascular: Ejection fraction at least 40%\n- Pulmonary: FVC, FEV1, or DLCO at least 50% predicted\n- Not pregnant or nursing\n- Negative pregnancy test\n- Fertile patients must use effective contraception\n- Not preterminal or moribund",
  "exclusion_criteria_text": "- Age: Not specified\n- Performance status: Not specified\n- Hematopoietic: See Disease Characteristics\n- Hepatic: Not specified\n- Pulmonary: Not specified\n- Other: Not specified"
}
```

### test idx 9 (composite 0.80)

**Source (first 700 chars):**
```
Inclusion Criteria:

* Diagnosis of invasive breast cancer (Stage I-III) and are anticipated to start neo-adjuvant chemotherapy (multiple chemotherapy regimens allowed under protocol)
* Able to read, write, and understand English and at least have a high school education.
* Able and willing to go at least 24-36 hours without narcotic pain medicine, muscle relaxants, sedatives, sleeping pills and alcohol prior to their cognitive testing. Participants should not have required chronic sedatives, sleeping aids, or narcotic pain medications on a daily basis prior to their diagnosis.
* Willing to complete required study procedures from start of study to approximately 6 months after completion of n
```
**Gold:**
```json
{
 "min_age": null,
 "max_age": null,
 "sex": "FEMALE",
 "inclusion_criteria_text": "- Diagnosis of invasive breast cancer (Stage I-III) and are anticipated to start neo-adjuvant chemotherapy (multiple chemotherapy regimens allowed under protocol)\n- Able to read, write, and understand English and at least have a high school education\n- Able and willing to go at least 24-36 hours without narcotic pain medicine, muscle relaxants, sedatives, sleeping pills and alcohol prior to their cognitive testing. Participants should not have required chronic sedatives, sleeping aids, or narcotic pain medications on a daily basis prior to their diagnosis\n- Willing to complete required study procedures from start of study to approximately 6 months after completion of neo-adjuvant chemotherapy",
 "exclusion_criteria_text": "- Women who are currently on omega-3 fatty acid supplements with > 500 mg of EPA plus DHA daily or 250 mg of DHA alone and or who have chronically been on more than 1 fish oil capsule per day\n- Individuals who are not willing to stop fish or krill oil supplements during the study\n- Diabetics requiring insulin treatment\n- Individuals who are not likely to be able to go for 2
```
**Prediction:**
```
{
  "min_age": null,
  "max_age": null,
  "sex": "ALL",
  "inclusion_criteria_text": "- Diagnosis of invasive breast cancer (Stage I-III) and are anticipated to start neo-adjuvant chemotherapy (multiple chemotherapy regimens allowed under protocol)\n- Able to read, write, and understand English and at least have a high school education\n- Able and willing to go at least 24-36 hours without narcotic pain medicine, muscle relaxants, sedatives, sleeping pills and alcohol prior to their cognitive testing. Participants should not have required chronic sedatives, sleeping aids, or narcotic pain medications on a daily basis prior to their diagnosis\n- Willing to complete required study procedures from start of study to approximately 6 months after completion of neo-adjuvant chemotherapy",
  "exclusion_criteria_text": "- Women who are currently on omega-3 fatty acid supplements with > 500 mg of EPA plus DHA daily or 250 mg of DHA alone and or who have chronically been on more than 1 fish oil capsule per day\n- Individuals who are not willing to stop fish or krill oil supplements during the study\n- Diabetics requiring insulin treatment\n- Individuals who are not likely to be able to go for
```

### test idx 53 (composite 0.80)

**Source (first 700 chars):**
```
Inclusion Criteria:

* Diagnosis of primary cervical dystonia and between the ages of 18-70, OR
* Diagnosis of DYT 1 dystonia and between the ages of 7-50, OR
* Healthy control and between the ages of 7-70

Exclusion Criteria:

* Neurological impairment from: seizure disorders, stroke, hypertension, heart disease, diabetes, traumatic brain injury (TBI), drug abuse, nerve disorders, dementia, Parkinson's Disease, dementia
* Not a candidate for magnetic resonance imaging (MRI)
* Deep brain stimulation (DBS) surgery
* Any implanted electrical device
* Pregnant or planning pregnancy
* Breastfeeding
* Claustrophobia
```
**Gold:**
```json
{
 "min_age": "7 years",
 "max_age": "70 years",
 "sex": "ALL",
 "inclusion_criteria_text": "- Diagnosis of primary cervical dystonia and between the ages of 18-70\n- Diagnosis of DYT 1 dystonia and between the ages of 7-50\n- Healthy control and between the ages of 7-70",
 "exclusion_criteria_text": "- Neurological impairment from: seizure disorders, stroke, hypertension, heart disease, diabetes, traumatic brain injury (TBI), drug abuse, nerve disorders, dementia, Parkinson's Disease, dementia\n- Not a candidate for magnetic resonance imaging (MRI)\n- Deep brain stimulation (DBS) surgery\n- Any implanted electrical device\n- Pregnant or planning pregnancy\n- Breastfeeding\n- Claustrophobia"
}
```
**Prediction:**
```
{
  "min_age": "18 years",
  "max_age": "70 years",
  "sex": "ALL",
  "inclusion_criteria_text": "- Diagnosis of primary cervical dystonia and between the ages of 18-70\n- Diagnosis of DYT 1 dystonia and between the ages of 7-50\n- Healthy control and between the ages of 7-70",
  "exclusion_criteria_text": "- Neurological impairment from: seizure disorders, stroke, hypertension, heart disease, diabetes, traumatic brain injury (TBI), drug abuse, nerve disorders, dementia, Parkinson's Disease, dementia\n- Not a candidate for magnetic resonance imaging (MRI)\n- Deep brain stimulation (DBS) surgery\n- Any implanted electrical device\n- Pregnant or planning pregnancy\n- Breastfeeding\n- Claustrophobia"
}
```
