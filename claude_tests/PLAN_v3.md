# PLAN_v3: revision analyses after the external review (written 2026-12-24, before any of the runs below)

Source: an AI-assisted review (Claude Opus, which also helped design this study, so not independent) of the Draft v6 paper, pasted by the author on 2026-12-24; the reviewer ran nothing. Every claim in it was first checked against the code and the committed reports. Registration status: this file was **not committed** when the analyses were run; its SHA-256 is recorded in `data/eval_merged2/PLAN_v3.sha256` immediately before the first run. Commit it to make the registration formal.

## 0. Review claims checked before planning

| # | Claim | Check | Verdict |
|---|---|---|---|
| 1 | "Probe" mixes representation and classifier; LR on states beats the encoder in-domain | frozen_eval/t11_posthoc: native LR minus encoder +0.078/+0.071/+0.091 | Confirmed; reframe (T17) |
| 2 | Fusion (TF-IDF + hidden states) is missing from the paper | frozen_eval.md learning-curve block: fusion minus TF-IDF at k=378 Llama +0.030 [-0.001, +0.062], Mistral +0.078 [+0.050, +0.108] | Confirmed; report (T18) |
| 3 | Threshold result partly built in | `pick_tau` maximises macro-F1 on a 225-row validation set (149 LLM-written, 76 human, 16 human neutral), not "LLM-written text"; tau_h forces 90% neutral recall by construction; baselines learn neutral from 400 human neutral rows | Confirmed in substance, and the paper's wording was inaccurate (T19) |
| 4 | Short-text pooling falls back to the last token | `probekit_capture.py`: `s[min(skip, len(s)-1):]` | Confirmed in code; size of effect unknown (T20) |
| 5 | arXiv 2610.27603 missing | exists (Bollepally, Yamauchi, West; Llama-3.2-3B-Instruct; EmpatheticDialogues, 10 categories; 63.6% vs 54.6% TF-IDF in the abstract); baseline details not verified verbatim | Confirmed; cite with the caveat |
| 6 | LLM-only gaps are not always larger | dair-ai: Gemma 0.137 -> 0.127, Mistral 0.152 -> 0.135 | Confirmed; fix text |
| 7 | Stories are not 3-4x longer than test items | GoEmotions test median 12 words, 51% of items <= 12 words; stories about 140 words | Confirmed; fix text |
| 8 | "up to 378 per class" does not fit 4,192 | pool is 3,178 human rows (400 per class, 378 fear) + 1,014 LLM rows; k=378 curve endpoint is n=4,038 (probe 0.576), Table 1 uses all rows (0.587) | Confirmed; fix text, explain Fig. 2 vs Table 1 |
| 9 | Sadness ratio 1.32 vs limit 1.3 | 1.3 only sets the fluency-matched strengths; the fluent pass rule is median ratio <= 1.5 (`PPL_LIMIT`) | Confirmed; fix text |
| 10 | Differences do not equal score differences | `paired_bootstrap` returns the mean of the bootstrap differences | Confirmed; say so |
| 11 | Abstract numbers 56-81% and 0.13-0.17 are post hoc | mixed-training-set H5 run is post hoc; pre-registered first-run values are 69-86% and 0.121-0.173 | Confirmed; fix |
| 12 | Layout: empty Appendix A, cut-off Fig. 2 legend, `--demo` shown as `-demo` | to inspect in the PDF and the figure | to fix |

## 1. Analyses (all use cached states, the frozen manifests and the encoder cache; only T20 part B loads the models)

Common: three models; layer, estimator and skip from each model's `best_config.json`; mixed training set (all human pool rows plus the LLM-written rows), exactly as `probekit_t11.py`; predictions restricted to each test source's classes; paired bootstrap B=2000 resamples of test items (the repository's `paired_bootstrap`); frozen GoEmotions set and dair-ai/emotion, ISEAR, DailyDialog.

### T17: representation by classifier (post hoc; the new quantities were specified before computing)
Systems, all trained on identical rows: single-direction probe plus tau; logistic regression on hidden states; logistic regression on the frozen encoder (all-mpnet-base-v2); TF-IDF logistic regression; logistic regression on the bag of embeddings.
Paired differences reported for every set and model: LR-hidden minus LR-encoder, LR-hidden minus TF-IDF, LR-encoder minus TF-IDF, probe minus LR-hidden.
Verdict rule for the headline sentence, counted over the 12 model-by-set cells: LR-hidden beats LR-encoder (interval above 0) in at least 6 cells and loses (interval below 0) in at most 2 -> "with a trained classifier, hidden states read human emotion better than a generic sentence encoder"; the reverse counts -> "worse"; otherwise "mixed". The single-direction verdict (H3) is unchanged and is reported as its own finding. Note added later: all 12 LR-hidden-minus-encoder differences were already in the November reports (`t11_posthoc.md`), so this verdict is a descriptive summary and not a test of a rule fixed in advance. The title is chosen after this result: if the verdict is not "worse", the title must name the single-direction probe.

### T18: fusion (post hoc)
Fusion = sum of predicted class probabilities of TF-IDF and LR-hidden (as in `fit_systems`). Control fusion = TF-IDF plus LR-encoder.
Rule: "hidden states add information beyond lexical features" if fusion minus TF-IDF has an interval above 0 on the frozen set for at least 2 of 3 models; "beyond what a generic encoder adds" if, in addition, fusion minus control fusion has an interval above 0 on the frozen set for at least 2 of 3 models. All 12 cells are reported whatever the verdict.

### T19: threshold and neutral detection redone (post hoc; the 90%-recall run stays as reported)
Thresholds for the probe: (a) the original tau (macro-F1 on the 225-row mixed validation set); (b) tau_F: macro-F1-optimal 8-way, chosen on out-of-fold human data only (5-fold stratified over the 3,178 human pool rows plus the 160 human pool validation rows; directions refitted on each fold's training part plus all LLM rows; candidates the 5th..95th percentiles of max z in steps of 5, as in `pick_tau`); (c) tau_h as before (90th percentile of the even half of the neutral reserve).
Measured on the odd half of the neutral reserve (2,507 held-out neutral human passages, never used to choose any threshold here) and on the frozen set: neutral recall, share labelled emotional, 8-way macro-F1 with paired interval against (a).
Same for the three trained baselines (LR-hidden, TF-IDF, LR-encoder), which learn neutral from human neutral rows: neutral recall on the reserve and frozen macro-F1.
Threshold-free: AUROC for emotional versus neutral, scores max z (probe) and 1 - P(neutral) (trained classifiers), on (i) frozen emotional versus frozen neutral items and (ii) frozen emotional items versus the reserve's odd half; bootstrap interval over items.
Rule H10: tau_F gives frozen macro-F1 at least (a) minus 0.02 AND reserve neutral recall at least 0.60, for at least 2 of 3 models -> the paper replaces "one threshold cannot separate neutral from emotional text" by "the threshold must be fitted on human data; our pre-registered 90% target was too strict, and the trade-off is X"; otherwise the claim stays and gains these controls.

### T20: is the length effect a pooling artifact? (post hoc)
Part A (tokenizer only): per length bucket of the 5,014-passage reserve, the share of passages with at most skip+1 tokens (these fall back to the last token alone).
Part B (loads each model): for those passages only, re-extract mean-pooled states with skip=1 and skip=0 at the probe layer; rescore with the same probe and the same neutral calibration; report the share with any |z|>3 per bucket under: original fallback, skip=1, skip=0. Unaffected passages keep their cached states. The calibration was fitted with skip=4 on long text; this is a declared limitation of the check.
Part C (no new extraction): alarm share per bucket restricted to passages with more than skip+1 tokens.
Rule H11: the length dependence is not an artifact if, under skip=1, the shortest bucket's alarm share is at least twice the 20+ bucket's share for at least 2 of 3 models, and among buckets containing no fallback passages the alarm share never rises with length by more than 2 percentage points. Otherwise the paper states that the 1-2 word figure was a pooling artifact and reports the corrected figure.

## 2. Paper revision (after the analyses)
1. Reframe around the trained classifier versus single direction according to T17; add fusion (T18); replace the neutral-threshold section according to T19; add the pooling check (T20) and the disclosure.
2. Corrections from section 0 rows 5-12, plus: correct the validation-set description; mark post hoc status in the abstract; cite arXiv 2610.27603 and give Fang et al. its arXiv id (2609.01279, four emotions only).
3. Cut to workshop length: move the primer, the command table and the file map to appendices; move steering to an appendix with the judge caveat.
4. Rebuild the experimental log from the new reports; rerun the number audit and the preflight; do a full number pass.

## 3. Needs the author
Blind human labels for about 100 steered continuations (the annotation sheet exists in the repository); an independent reader from interpretability; deciding whether to commit this plan and the new reports; confirming the opening sentence about the visualization.

## 4. Results and deviations (appended 2026-12-24 after the runs)
The SHA-256 recorded before the runs covers this file as it stood before this section 4 was appended (sections 0 to 3 are unchanged since).
Reports: `data/eval_merged2/<model>/t17.md`, `t19.md`, `t20.md` (+ `.json`) and `data/eval_merged2/v3_summary.md`; script `probekit_v3.py`. Verdicts of the rules above: T17 mixed (LR-hidden beats LR-encoder in 4 of 12 cells, loses in 3); T18 fusion beats TF-IDF on 3 of 3 models but not beyond the encoder-fusion control (0 of 3); T19 H10 not met (0 of 3 models): the claim stays, and the baselines show neutral human text is hard for every system; T20 H11 met (3 of 3): the length dependence is not a pooling artifact, but the 1-2 word figure is pooling-dependent (Llama 76.0 -> 48.1, Gemma 83.4 -> 91.1, Mistral 69.0 -> 48.1 percent under skip 1).
Deviations from the text above: (1) tau_F candidates are the 0th to 100th percentiles in steps of 5 (exactly `pick_tau`), not 5th to 95th. (2) The T20 monotonicity check is applied to buckets with no fallback passages (5 words and up). (3) The plan was not committed before the runs; its SHA-256 and time stamp are in `data/eval_merged2/PLAN_v3.sha256`. (4) Sanity checks passed: the matrix script reproduces the published probe, native LR, TF-IDF, encoder and bag-of-embeddings scores and differences exactly, and the pooling script reproduces the original length table. A coincidence in LR-hidden neutral recall on Gemma and Mistral (both 1,229 passages) was checked: the predicted-neutral sets differ by 290 passages each way.
Also changed: `make_figures.py` (Figure 2 legend no longer clipped; figure PDFs/SVGs for Figure 2 regenerated).

### T21 (added 2026-12-24 after the first runs, in response to a second AI-assisted review; post hoc, descriptive, no decision rule)
Neutral recall per length bucket on all 5,014 reserve passages for the probe (original tau) and the three trained classifiers (`probekit_v3.py lengthrecall`; reports `t21.md`/`t21.json` per model). Motivation: the human training pool keeps comments of 4 to 80 words (`build_pool`, min_words=4) while the reserve has 1-3 word buckets, so those buckets are outside every trained system's training range. Not covered by the plan hash above.
Other changes in the second revision (no new rule): learning-curve reading corrected from the tables (human-only is higher than LLM + human for the trained classifier in 17 of 18 cells; mixed for the probe); largest Llama probe interval upper bound corrected to +0.175; description of arXiv:2610.27603 and arXiv:2609.01279 updated after reading them in the arXiv HTML.
