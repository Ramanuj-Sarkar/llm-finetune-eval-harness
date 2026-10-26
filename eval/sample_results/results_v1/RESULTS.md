# Evaluation results

Test set: **183** held-out trials (split by NCT ID from the training data), scored identically for every arm. Brackets are 95% bootstrap CIs over trials. All arms use the same 4-bit Mistral-7B-Instruct-v0.3 weights and greedy decoding; `finetuned` differs only by the LoRA adapter, `fewshot` by 2 in-context examples.

## Output format reliability

| Metric | base | fewshot | finetuned |
|---|---|---|---|
| Valid JSON, nothing else (strict) | 95.6% [92.3, 98.4] | 92.3% [88.5, 95.6] | 99.5% [98.4, 100.0] |
| JSON recoverable (lenient) | 96.2% [93.4, 98.9] | 93.4% [89.6, 96.7] | 99.5% [98.4, 100.0] |
| Strict + exact schema | 0.0% [0.0, 0.0] | 84.7% [79.8, 89.6] | 99.5% [98.4, 100.0] |

## Scalar fields (exact match)

| Metric | base | fewshot | finetuned |
|---|---|---|---|
| min_age exact | 90.7% [86.3, 94.5] | 89.1% [84.7, 93.4] | 95.6% [92.3, 98.4] |
| max_age exact | 90.7% [85.8, 94.5] | 90.2% [85.8, 94.0] | 95.6% [92.3, 98.4] |
| sex exact | 88.5% [83.6, 92.9] | 91.3% [86.9, 95.1] | 98.4% [96.2, 100.0] |
| healthy_volunteers exact | 47.5% [40.4, 55.2] | 44.8% [37.2, 51.9] | 78.7% [72.7, 84.7] |

## Free-text criteria vs. gold labels

| Metric | base | fewshot | finetuned |
|---|---|---|---|
| Inclusion token-F1 | 0.0% [0.0, 0.0] | 86.0% [81.2, 90.7] | 97.2% [95.3, 98.8] |
| Exclusion token-F1 | 1.6% [0.0, 3.8] | 86.7% [81.7, 91.3] | 98.8% [97.4, 99.6] |
| Inclusion criterion-F1 | 0.0% [0.0, 0.0] | 83.0% [77.8, 87.7] | 95.1% [93.0, 97.1] |
| Exclusion criterion-F1 | 1.6% [0.0, 3.8] | 85.8% [80.9, 90.4] | 97.5% [95.8, 98.8] |
| Inclusion ungrounded lines (lower=better) | n/a | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] |
| Exclusion ungrounded lines (lower=better) | n/a | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] |

## Composite (mean of 4 scalar exacts + 2 criterion-F1s; unparseable output = 0)

| Arm | Composite |
|---|---|
| base | 0.53 [0.51, 0.55] |
| fewshot | 0.81 [0.77, 0.84] |
| finetuned | 0.93 [0.92, 0.95] |

## Paired differences in composite

| Comparison | Mean diff [95% CI] | CI excludes 0 |
|---|---|---|
| finetuned - fewshot | +0.128 [+0.094, +0.164] | yes |
| finetuned - base | +0.403 [+0.378, +0.429] | yes |
| fewshot - base | +0.275 [+0.237, +0.311] | yes |

## LLM judge (DeepSeek, reference-free, blind to arm; 1-5)

Judged only on outputs that parsed as JSON (see the format table for the rest).

| Arm | Judged | Incl. faithful | Incl. complete | Excl. faithful | Excl. complete | Any scalar flagged |
|---|---|---|---|---|---|---|
| base | 176/183 | 4.91 | 4.73 | 4.97 | 4.91 | 5% |
| fewshot | 171/183 | 4.99 | 4.94 | 4.99 | 4.98 | 5% |
| finetuned | 182/183 | 4.97 | 4.92 | 4.97 | 4.96 | 3% |

Judge completeness vs. automated criterion-F1, Spearman rho = **0.30** (n=529, all arms pooled). Because the gold labels and the judge are both DeepSeek, the judge is run reference-free (source text only) so it does not simply reward agreement with its own labeling.

## Generation stats

| Arm | Mean output tokens | Mean latency | Hit max-token cap |
|---|---|---|---|
| base | 474 | 16.0s | 1 |
| fewshot | 458 | 19.2s | 0 |
| finetuned | 454 | 15.6s | 0 |

## Lowest-scoring `finetuned` examples

### test idx 2 (composite 0.00)

**Source (first 700 chars):**
```
Inclusion Criteria:

* Are male or female participants with Type 1 Diabetes Mellitus (T1DM)
* Have a body mass index (BMI) of 18.5 to 30.0 kilogram per meter square (kg/m²)
* Have a glycated hemoglobin (HbA1c) less than (\<)9.0 percent (%)
* Have had no episodes of severe hypoglycaemia in the last 6 months

Exclusion Criteria:

* Have a history or current cardiovascular, respiratory, hepatic, renal, gastrointestinal, endocrine (apart from T1DM), hematological, or neurological disorders capable of significantly altering the absorption, metabolism, or elimination of drugs; of constituting a risk when taking the investigational product; or of interfering with the interpretation of data
* Have a
```
**Gold:**
```json
{
 "min_age": null,
 "max_age": null,
 "sex": "ALL",
 "healthy_volunteers_accepted": null,
 "inclusion_criteria_text": "- Are male or female participants with Type 1 Diabetes Mellitus (T1DM)\n- Have a body mass index (BMI) of 18.5 to 30.0 kilogram per meter square (kg/m\u00b2)\n- Have a glycated hemoglobin (HbA1c) less than (<)9.0 percent (%)\n- Have had no episodes of severe hypoglycaemia in the last 6 months",
 "exclusion_criteria_text": "- Have a history or current cardiovascular, respiratory, hepatic, renal, gastrointestinal, endocrine (apart from T1DM), hematological, or neurological disorders capable of significantly altering the absorption, metabolism, or elimination of drugs; of constituting a risk when taking the investigational product; or of interfering with the interpretation of data\n- Have a history of renal impairment\n- Have a history of deep vein thrombosis of the leg or repeated episodes of deep leg vein thrombosis in first-degree relatives\n- Have proliferative retinopathy or maculopathy and/or severe neuropathy"
}
```
**Prediction:**
```
{
  "min_age": null,
  "max_age": null,
  "sex": "ALL",
  "healthy_volunteers_accepted": null,
  "inclusion_criteria_text": "- Are male or female participants with Type 1 Diabetes Mellitus (T1DM)\n- Have a body mass index (BMI) of 18.5 to 30.0 kilogram per meter square (kg/m\u00b2)\n- Have a glycated hemoglobin (HbA1c) less than (<)9.0 percent (\%)\n- Have had no episodes of severe hypoglycaemia in the last 6 months",
  "exclusion_criteria_text": "- Have a history or current cardiovascular, respiratory, hepatic, renal, gastrointestinal, endocrine (apart from T1DM), hematological, or neurological disorders capable of significantly altering the absorption, metabolism, or elimination of drugs; of constituting a risk when taking the investigational product; or of interfering with the interpretation of data\n- Have a history of renal impairment\n- Have a history of deep vein thrombosis of the leg or repeated episodes of deep leg vein thrombosis in first-degree relatives\n- Have proliferative retinopathy or maculopathy and/or severe neuropathy"
}
```

### test idx 62 (composite 0.61)

**Source (first 700 chars):**
```
Inclusion Criteria

In order to receive eribulin under this protocol, the subjects oncologist must have documented experience treating subjects with eribulin in a prior clinical study. Subjects who meet all of the following criteria will be included in the treatment protocol:

1. Recurrent, locally advanced or metastatic breast cancer that has progressed on or after the last anti-cancer therapy.
2. Prior treatment with, ineligibility for, or commercial unavailability of each of the following therapies:

   * Anthracyclines, taxanes, and capecitabine.
   * Ixabepilone in countries where this agent is marketed.
   * Trastuzumab for Her-2 positive disease.
   * Hormonal therapy in hormone recep
```
**Gold:**
```json
{
 "min_age": "18 years",
 "max_age": "null",
 "sex": "FEMALE",
 "healthy_volunteers_accepted": false,
 "inclusion_criteria_text": "- In order to receive eribulin under this protocol, the subjects oncologist must have documented experience treating subjects with eribulin in a prior clinical study\n- Recurrent, locally advanced or metastatic breast cancer that has progressed on or after the last anti-cancer therapy\n- Prior treatment with, ineligibility for, or commercial unavailability of each of the following therapies: Anthracyclines, taxanes, and capecitabine; Ixabepilone in countries where this agent is marketed; Trastuzumab for Her-2 positive disease; Hormonal therapy in hormone receptor-positive disease; All other marketed therapies, eg, gemcitabine or vinorelbine, used for the treatment of advanced breast cancer\n- Eastern Cooperative Oncology Group (ECOG) performance status <= 2\n- Serum creatinine <= 2.0 mg/dL or creatinine clearance >= 40 mL/min according to Cockcroft and Gault formula\n- Absolute neutrophil count >= 1.5 x 10^9/L, hemoglobin >= 10 g/dL (can be corrected by growth factor or transfusion), and platelet count >= 100 x 10^9/L\n- Total bilirubin <= 1.5 x upper 
```
**Prediction:**
```
{
  "min_age": "18",
  "max_age": null,
  "sex": "FEMALE",
  "healthy_volunteers_accepted": false,
  "inclusion_criteria_text": "- Recurrent, locally advanced or metastatic breast cancer that has progressed on or after the last anti-cancer therapy\n- Prior treatment with, ineligibility for, or commercial unavailability of each of the following therapies: Anthracyclines, taxanes, and capecitabine\n- Ixabepilone in countries where this agent is marketed\n- Trastuzumab for Her-2 positive disease\n- Hormonal therapy in hormone receptor-positive disease\n- All other marketed therapies, eg, gemcitabine or vinorelbine, used for the treatment of advanced breast cancer\n- Eastern Cooperative Oncology Group (ECOG) performance status </= 2\n- Serum creatinine </= 2.0 mg/dL or creatinine clearance >/= 40 mL/min according to Cockcroft and Gault formula\n- Absolute neutrophil count >/= 1.5 x 10^9/L, hemoglobin >/= 10 g/dL (can be corrected by growth factor or transfusion), and platelet count >/= 100 x 10^9/L\n- Total bilirubin </= 1.5 x upper limit of normal (ULN). Alkaline phosphatase (AP), alanine aminotransferase, and aspartate aminotransferase </= 3 x ULN (</= 5 x ULN in case of liver metast
```

### test idx 1 (composite 0.67)

**Source (first 700 chars):**
```
Inclusion Criteria:

* Adult patients \>/=18 years of age
* Body weight \< /=130kg
* Active rheumatoid arthritis of at least 6 months duration, diagnosed according to the American College of Rheumatology (ACR) criteria of 1987
* Disease Activity Score (DAS28) of \>3.2
* Inadequate clinical response to a stable dose of traditional Disease-Modifying Anti-Rheumatic Drugs (DMARD)
* Have received permitted DMARDs, one or more; current DMARD therapy must have been at stable dose for at least 4 weeks prior to baseline

Exclusion Criteria:

* Prior treatment with TNF-inhibitors or other biologic DMARD
* Major surgery (including joint surgery) within eight weeks prior to baseline or planned major sur
```
**Gold:**
```json
{
 "min_age": "18",
 "max_age": "null",
 "sex": "ALL",
 "healthy_volunteers_accepted": false,
 "inclusion_criteria_text": "- Adult patients >/=18 years of age\n- Body weight </=130kg\n- Active rheumatoid arthritis of at least 6 months duration, diagnosed according to the American College of Rheumatology (ACR) criteria of 1987\n- Disease Activity Score (DAS28) of >3.2\n- Inadequate clinical response to a stable dose of traditional Disease-Modifying Anti-Rheumatic Drugs (DMARD)\n- Have received permitted DMARDs, one or more; current DMARD therapy must have been at stable dose for at least 4 weeks prior to baseline",
 "exclusion_criteria_text": "- Prior treatment with TNF-inhibitors or other biologic DMARD\n- Major surgery (including joint surgery) within eight weeks prior to baseline or planned major surgery within the study duration\n- Functional class IV (American College of Rheumatology classification)\n- Rheumatic autoimmune disease other than rheumatoid arthritis\n- History of or current inflammatory joint disease other than rheumatoid arthritis"
}
```
**Prediction:**
```
{
  "min_age": "18",
  "max_age": null,
  "sex": "ALL",
  "healthy_volunteers_accepted": null,
  "inclusion_criteria_text": "- Adult patients >/=18 years of age\n- Body weight < /=130kg\n- Active rheumatoid arthritis of at least 6 months duration, diagnosed according to the American College of Rheumatology (ACR) criteria of 1987\n- Disease Activity Score (DAS28) of >3.2\n- Inadequate clinical response to a stable dose of traditional Disease-Modifying Anti-Rheumatic Drugs (DMARD)\n- Have received permitted DMARDs, one or more; current DMARD therapy must have been at stable dose for at least 4 weeks prior to baseline",
  "exclusion_criteria_text": "- Prior treatment with TNF-inhibitors or other biologic DMARD\n- Major surgery (including joint surgery) within eight weeks prior to baseline or planned major surgery within the study duration\n- Functional class IV (American College of Rheumatology classification)\n- Rheumatic autoimmune disease other than rheumatoid arthritis\n- History of or current inflammatory joint disease other than rheumatoid arthritis"
}
```

### test idx 9 (composite 0.67)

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
 "healthy_volunteers_accepted": false,
 "inclusion_criteria_text": "- Diagnosis of invasive breast cancer (Stage I-III) and are anticipated to start neo-adjuvant chemotherapy (multiple chemotherapy regimens allowed under protocol)\n- Able to read, write, and understand English and at least have a high school education\n- Able and willing to go at least 24-36 hours without narcotic pain medicine, muscle relaxants, sedatives, sleeping pills and alcohol prior to their cognitive testing. Participants should not have required chronic sedatives, sleeping aids, or narcotic pain medications on a daily basis prior to their diagnosis\n- Willing to complete required study procedures from start of study to approximately 6 months after completion of neo-adjuvant chemotherapy",
 "exclusion_criteria_text": "- Women who are currently on omega-3 fatty acid supplements with > 500 mg of EPA plus DHA daily or 250 mg of DHA alone and or who have chronically been on more than 1 fish oil capsule per day\n- Individuals who are not willing to stop fish or krill oil supplements during the study\n- Diabetics requiring insulin treatment\n- Individuals wh
```
**Prediction:**
```
{
  "min_age": null,
  "max_age": null,
  "sex": "ALL",
  "healthy_volunteers_accepted": null,
  "inclusion_criteria_text": "- Diagnosis of invasive breast cancer (Stage I-III) and are anticipated to start neo-adjuvant chemotherapy (multiple chemotherapy regimens allowed under protocol)\n- Able to read, write, and understand English and at least have a high school education\n- Able and willing to go at least 24-36 hours without narcotic pain medicine, muscle relaxants, sedatives, sleeping pills and alcohol prior to their cognitive testing. Participants should not have required chronic sedatives, sleeping aids, or narcotic pain medications on a daily basis prior to their diagnosis\n- Willing to complete required study procedures from start of study to approximately 6 months after completion of neo-adjuvant chemotherapy",
  "exclusion_criteria_text": "- Women who are currently on omega-3 fatty acid supplements with > 500 mg of EPA plus DHA daily or 250 mg of DHA alone and or who have chronically been on more than 1 fish oil capsule per day\n- Individuals who are not willing to stop fish or krill oil supplements during the study\n- Diabetics requiring insulin treatment\n- Individuals 
```

### test idx 58 (composite 0.67)

**Source (first 700 chars):**
```
Inclusion Criteria:

* Age at least 18 years old, of both genders;
* Patients with diabetes mellitus type I or type II;
* Macular edema presence of clinically significant diabetic in their mixed or diffuse;
* Visual acuity worse than 20/40 corrected (\< 68 letters ETDRS)
* Glycated hemoglobin ≤ 11%;
* Systolic and diastolic blood pressure \< 170 and \< 100 mmHg, respectively;
* Women not pregnant;
* Free and informed consent term signed the screening visit;
* Ability to adhere to the visits.

Exclusion Criteria:

* Failure to comply with any of the inclusion criteria;
* Treatment for DME within the prior 3 months;
* Vitreoretinal traction within 1 disc diameter (DD) of the fovea, clinically 
```
**Gold:**
```json
{
 "min_age": "18 years",
 "max_age": null,
 "sex": "ALL",
 "healthy_volunteers_accepted": false,
 "inclusion_criteria_text": "- Age at least 18 years old, of both genders\n- Patients with diabetes mellitus type I or type II\n- Macular edema presence of clinically significant diabetic in their mixed or diffuse\n- Visual acuity worse than 20/40 corrected (< 68 letters ETDRS)\n- Glycated hemoglobin \u2264 11%\n- Systolic and diastolic blood pressure < 170 and < 100 mmHg, respectively\n- Women not pregnant\n- Free and informed consent term signed the screening visit\n- Ability to adhere to the visits",
 "exclusion_criteria_text": "- Failure to comply with any of the inclusion criteria\n- Treatment for DME within the prior 3 months\n- Vitreoretinal traction within 1 disc diameter (DD) of the fovea, clinically confirmed or with OCT\n- Atrophy or fibrosis surrounding the fovea\n- Any level of cataract\n- Vitreous hemorrhage or any opacity means\n- Eye disease related to diabetic retinopathy that can derail the central vision (eg Age Macula Degeneration, chorioretinitis scar, ...)\n- Best-corrected visual acuity to 20/40 (> 68 letters ETDRS)\n- Inability to understand the treatment and th
```
**Prediction:**
```
{
  "min_age": "18",
  "max_age": null,
  "sex": "ALL",
  "healthy_volunteers_accepted": null,
  "inclusion_criteria_text": "- Age at least 18 years old, of both genders\n- Patients with diabetes mellitus type I or type II\n- Macular edema presence of clinically significant diabetic in their mixed or diffuse\n- Visual acuity worse than 20/40 corrected (< 68 letters ETDRS)\n- Glycated hemoglobin \u2264 11%\n- Systolic and diastolic blood pressure < 170 and < 100 mmHg, respectively\n- Women not pregnant\n- Free and informed consent term signed the screening visit\n- Ability to adhere to the visits",
  "exclusion_criteria_text": "- Failure to comply with any of the inclusion criteria\n- Treatment for DME within the prior 3 months\n- Vitreoretinal traction within 1 disc diameter (DD) of the fovea, clinically confirmed or with OCT\n- Atrophy or fibrosis surrounding the fovea\n- Any level of cataract\n- Vitreous hemorrhage or any opacity means\n- Eye disease related to diabetic retinopathy that can derail the central vision (eg Age Macula Degeneration, chorioretinitis scar, ...)\n- Best-corrected visual acuity to 20/40 (> 68 letters ETDRS)\n- Inability to understand the treatment and the
```
