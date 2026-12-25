# Emotion Icosphere paper: review and rewrites

Dec 10, 2026 · @Justin VW

## Summary

The study is careful and unusually honest; the writing is what gets in the way. The draft reads like a lab notebook compiled into a paper: every sentence carries its own run code, file path, interval and caveat, so a reader can check everything and follow nothing.

This review covers `claude_tests/docs/WRITEUP.md` in the emotion-icosphere repository, Draft v6, as of the last commit on 2026-11-26 (the T16 judge limitation). It is the newest copy I could reach; if you have edited it on your Mac since then, the quoted examples may have moved. Your file is unchanged.

The three changes that would help most:

1. Lead with one plain finding and four questions, so the reader knows what each section answers.
2. Move run codes (T10, C1b, merged2, HUM), commit hashes and file paths out of the prose into one hypothesis table and a reproducibility appendix.
3. Say each caveat once, in Limitations, instead of after every number.

Rewritten title, abstract, introduction, neutral-text section and steering section are at the end. Every number in them is copied from the draft.

## Main claim as a reader takes it

What the paper shows, in one sentence: on three small open models, emotion probes read human-written emotion no better than an off-the-shelf sentence encoder trained on the same data, raise false alarms on neutral text, and only sometimes change what the model writes.

What a first-time reader takes away now: "a long list of hypotheses that mostly failed." The abstract gives nine results with equal weight and never says which one matters, and the title ("do and do not buy you") promises a ledger rather than a finding. Nothing in the first page says why someone building an emotion display or monitor should care, though that is the reason the work exists.

The paper also never mentions the icosphere. That is fine for the paper, but if you call it "the Icosphere paper" yourself, consider one sentence in the introduction on where the work started. The rewrite below includes an optional version for you to confirm.

## Where a reader gets lost

In order of how much each one costs the reader:

1. **A private codebook.** The reader has to learn HUM (17 uses), merged2 (9), T-numbers such as T10, T12, T13, T14, T16 (23), C-numbers such as C1, C1b, C3 (7) and H1 to H9 (48) to follow the results. None of these mean anything outside your repo. A reader who skims to section 2.8 meets "T12/C1", "regime N", "s\_F" and "S\*" with no definitions in sight.
2. **Paths and hashes inside sentences.** There are 72 code-formatted items in the body, such as `t11_posthoc.md` and `0d74f80`. Section headings carry file names: "2.1 In-domain, lexical features win \[`t11.md`, `t11_posthoc.md`\]". Reviewers want these in a table, not in the reading line.
3. **Steering swamps the paper.** Section 2.8 is about 1,740 words, more than sections 2.1 to 2.5 together. It describes four experiments in 15 bullets, each starting with a bold label, and the result a reader needs ("0 of 7 on Llama, 4 of 7 on Gemma") is spread across them.
4. **The practical finding is buried.** You say the neutral-text result is "the most practical finding here", but it sits in the middle of section 2.6, inside one paragraph of about 360 words.
5. **Sentences with no verb or with too many parts.** Section 2.1 opens with a fragment: "On the GoEmotions frozen set (8-way, chance 0.125), every system trained on the same HUM data (LLM-written rows plus the human GoEmotions-train pool, n=4,192)." The Caveats line in 2.2 packs six separate caveats into one 73-word sentence with five semicolons.
6. **Contribution 4 needs three readings.** "Mean-difference directions are not better than probe directions at matched fluency (H7b, H8b not established); on Gemma this holds when both are fitted on the same data (H9, 0 of 7), while on Llama the two were fitted on different corpora."
7. **The opening example undercuts itself.** Section 1.1 motivates the audit with TF-IDF 0.931 against probe 0.857, then adds "the two numbers come from different splits". A reader stops trusting the comparison in the first paragraph.
8. **The same verdict, many times.** The label H3 appears 14 times, and the encoder verdict is restated in the abstract, sections 1.3, 1.4, 2.1, 2.2 (three times) and 3. "The cross-domain advantage over lexical models is not specific to" appears twice almost word for word (1.3 and 2.2).

## What makes it read machine-written

The biggest giveaway is not word choice but texture: every sentence has the same shape (claim, colon, number, interval, semicolon, caveat), and the body holds 96 bracketed intervals, 171 semicolons and 36 bullets that open with a bold label. Human authors vary rhythm and let some sentences carry no numbers at all.

| Pattern | Example from the draft | Fix |
| --- | --- | --- |
| Aphorism headings | "Linear is enough; geometry is human-like on two models"; "human data are the lever"; "Norm-matched is not effect-matched" | Plain descriptive headings: "Linear read-outs are sufficient" |
| Stock figures of speech | "This figure carries the paper."; "leaves in-domain performance on the table"; "a weak yardstick" | Say the literal thing: "Figure 1 summarises the main comparisons." |
| Bold-label bullets | "**Result: not established.**", "**Power.**", "**Fluency rule.**", "*Reading.*" | Paragraphs with topic sentences; keep bullets for true lists |
| A hedge after every result | "this is not an effect we interpret"; "it does not count as a finding"; "Seven points; nominal." | State each limitation once, in section 4 |
| Process narration | "The LDA, random and unsteered generations of T12 were reused rather than regenerated (greedy decoding makes them identical)" | Move to Methods or the appendix; readers need the design, not the history |
| Number stacking | "Llama: dair +0.151 \[+0.122, +0.178\], ISEAR +0.132 \[+0.101, +0.163\], DailyDialog +0.103 \[+0.077, +0.130\]" | Tables or the forest plot carry the intervals; the text gives the range and the verdict |
| "X, not Y" contrasts | "so this measures sensitivity to the composition of the training set, not independent replication"; "Agreement is not accuracy" | Keep one or two where they matter; cut the rest |

Two before-and-after examples:

- Before: "Mean-pooling is a sound default. Last-token and last-4 pooling are worse on most sets (by up to −0.15; last-token is equal on two Llama sets)." After: "We pooled by averaging over tokens. Using only the last token, or the last four, was worse on most test sets, by up to 0.15 macro-F1; the last token alone tied on two Llama sets."
- Before: "Fluency breaks earlier on Gemma than on Llama (random directions already reach ratio 1.25 at 0.4)." After: "Gemma tolerates less steering than Llama: even random directions raise its perplexity ratio to 1.25 at strength 0.4."

The acknowledgments section is the most human-sounding part of the draft, and it is honest about AI use. Keep it as it is.

## Claims to check

I did not change any of these in the rewrites; each needs your decision. They are ordered by how likely a reviewer is to catch them.

1. **"Human-labelled" sources.** The abstract says "three further human-labelled sources", but section 4 says dair-ai/emotion has "machine-generated hashtag labels". One of the two needs to change. The rewritten abstract says "three other emotion datasets" to sidestep it.
2. **Novelty claim in 1.2.** "None of these compares the probe with a lexical or bag-of-embeddings classifier trained on the same data..." Fang et al. (2026) test on GoEmotions with cross-corpus transfer, and Keeman (2026) removes emotion keywords, which is a lexical control of a kind. Worth rereading both before stating this so flatly.
3. **"Headline table" in section 6.** It says `probekit_audit.py` reproduces the headline table "exactly (Llama probe 0.510, native LR 0.521, bag of embeddings 0.403, TF-IDF 0.599)". Those are the Appendix A first-run numbers; the headline table is now the HUM table in 2.1 (probe 0.587).
4. **Bag-of-embeddings claim in section 3.** "Emotion directions ... carry information beyond a bag of the model's own embeddings (all models, all human sets)." The paper only shows this on GoEmotions. CLAIMS.md has external numbers (+0.076 to +0.186), so either add them to the paper or narrow the sentence.
5. **Interval widths in 2.8.** "The 95% intervals ... are 0.075–0.225 wide (anger and love show no change at all, so their intervals are degenerate at 0)." A degenerate interval has width 0, so the range should say it covers the other five emotions.
6. **Citation years.** The text cites Marks & Tegmark (2023) and Panickssery et al. (2023); the reference list has both as 2024.
7. **Opening comparison in 1.1.** TF-IDF 0.931 and probe 0.857 "come from different splits". Either find the probe number on the same split or describe the corpus as lexically solvable without the probe comparison.
8. **Steering judge.** Every steering count rests on a judge that missed its own agreement bar on generated text (the bar was kappa 0.60 overall and on probe-steered text for both models; Gemma reached 0.556 and 0.530, while Llama passed at 0.642 and 0.646). The abstract reports the steering counts without that caveat. One clause would cover it.
9. **Test status date.** Section 6 says the 24 synthetic test files passed on 2026-11-22. The T16 commit came after that, so rerun them before release.
10. **New anecdote in my rewrite.** The rewritten introduction uses the line from CLAIMS.md that "The sky is blue." scored a sadness z of +4.9. CLAIMS.md doesn't say which model or calibration, so confirm it or drop it.

## Suggested structure

Reorganize the results around four questions a builder would ask, in the order of how much they matter to someone showing probe scores to people. The page count stays about the same; most of the change is moving material, not cutting it.

1. **Introduction.** The problem, the four questions, a one-line answer to each, and contributions. Related work becomes one paragraph at the end of the introduction, or its own short section 2.
2. **Setup.** Models, probes, the five baselines (as a small table), training sets and test sets. Give each training set a plain name once ("the mixed training set" for HUM, "the first-run set" for merged2) and use only that name afterwards.
3. **Do probes read human emotion better than simple baselines?** Today's 2.1, 2.2 and 2.7, with Figure 1 first.
4. **Is LLM-written training data enough?** Today's 2.3 and 2.9 together, since both answer the same question from two sides.
5. **Can raw scores be trusted on neutral text?** Today's 2.6, split into length and threshold, with Figure 3.
6. **Do probe directions change what the model writes?** Today's 2.8, cut to one table of the four experiments and three paragraphs (rewrite below).
7. **Smaller checks.** Today's 2.4 and 2.5 in a few sentences: linear read-out is enough, geometry, pooling, prompting.
8. **Discussion.** What a builder of a display or monitor should do differently. Today's section 3 lists already do most of this; turn them into two paragraphs.
9. **Limitations, future work, reproducibility, acknowledgments.** As now.
10. **Appendices.** (A) one table of every pre-registered hypothesis: label, rule, commit, result; (B) a file map from each table and figure to its report; (C) the first-run table; (D) dataset licences.

With appendices A and B in place, the body can drop nearly every run code, hash and file path. Keep the H-labels only where a reader needs to look up the rule.

## Rewritten title and abstract

**Title options** (my pick first):

1. Emotion probes in small language models read human text no better than a sentence encoder
2. An audit of linear emotion probes against simple baselines on three small open models
3. What linear emotion probes on LLM hidden states do and do not measure: an audit (closest to the current title)

**Abstract** (1,690 characters, under arXiv's 1,920 limit):

> Linear probes that read emotion from a language model's hidden states are used to build live visualizations and have been proposed as monitors. We asked what they measure that simpler methods miss. On three small open models (Llama-3.2-3B, Gemma-2-2B and Mistral-7B, all 4-bit), we compared probes with baselines trained on the same data, on a frozen, hash-verified GoEmotions test set (n=840) and three other emotion datasets, using pre-registered decision rules and paired bootstrap intervals. On GoEmotions, a TF-IDF classifier beats the probe by 0.09–0.13 macro-F1 on all three models. On the other datasets the probe beats TF-IDF, but a frozen 110M-parameter sentence encoder ties or beats it in every model–dataset pair. Probes trained only on LLM-written text, the usual recipe, reach about 0.31 macro-F1 on human text, against 0.55–0.59 with human training data. A published corpus of 205,200 model-written stories can be classified from its words alone (TF-IDF 0.930, probe 0.861). Raw probe scores depend strongly on text length, and with a threshold set on LLM-written text the probe labels 56–81% of neutral human text as emotional. Re-fitting the threshold on human text restores neutral recall but costs 0.13–0.17 macro-F1. Adding probe directions to the residual stream changed the emotion the model expressed more than random directions did for 0 of 7 emotions on Llama and for 4 of 7 on Gemma, the minimum our rule allowed. On these models, a probe reads human emotion no better than an off-the-shelf encoder, and its scores need calibration on human text before anyone displays them or acts on them. We release the audit tool, test-set manifests and all pre-registrations.

What changed: one sentence of motivation and one of the question up front; one result per sentence; the closing sentence says what the results mean; "human-labelled" dropped (claim 1 above). Every number is the draft's.

## Rewritten introduction

This replaces sections 1.1 and 1.3 and the last paragraph of 1.2. The first paragraph of 1.2 (related work) is the clearest part of section 1 and can stay as it is. The bracketed sentences need your check.

> **1. Introduction**
>
> &#91;Optional, confirm it is true: This work began as a live visualization of a small model's emotion probes. Before trusting what the display showed, we wanted to know what the probes measure.\]
>
> Sofroniew et al. (2026) extracted 171 emotion-concept vectors from Claude Sonnet 4.5 using model-written stories and showed that they influence the model's behaviour. Several studies have since found similar directions in small open models (van der Ben et al., 2026; Hollowell, 2026; Jeong, 2026a,b). These directions are attractive as tools: a linear probe is cheap to fit and cheap to run, and its scores can be drawn as a live display or used to flag text for review.
>
> Two things about the usual recipe made us cautious. First, probes are usually trained and tested on emotional passages written by another LLM, and such passages can often be classified from their vocabulary alone. Our own first corpus was like this: a TF-IDF classifier reached macro-F1 0.931 \[0.906, 0.953\] on it. Second, probe accuracy means little without a baseline that shows what a simpler model gets from the same data (Hewitt & Liang, 2019), and emotion-probe studies rarely report one. \[We also saw the problem directly: the neutral sentence "The sky is blue." scored a sadness z of +4.9.\]
>
> We therefore audited emotion probes on three small open models (Llama-3.2-3B, Gemma-2-2B and Mistral-7B) against baselines trained on the same data: TF-IDF, an emotion lexicon, a bag of the model's own token embeddings, a frozen sentence encoder, and a classifier trained on the same hidden states. We tested on human-written text from four sources and pre-registered each decision rule before its run. The paper answers four questions.
>
> 1. *Do probes read emotion in human text better than simpler classifiers?* Not better than a sentence encoder. TF-IDF beats the probe on GoEmotions, the same domain as the human training data, by 0.09–0.13 macro-F1. On three other datasets the probe beats TF-IDF, but the encoder ties or beats the probe on all of them.
> 2. *Is LLM-written training text enough?* No. Probes trained only on it reach about 0.31 macro-F1 on human text, against 0.55–0.59 with human training data, and once human data are present, LLM-written text adds nothing measurable. A published corpus of 205,200 model-written stories shows the same weakness from the other side.
> 3. *Can raw probe scores be trusted on neutral text?* No. Scores depend strongly on text length, and with a threshold set on LLM-written text the probe labels 56–81% of neutral human text as emotional. A threshold fitted on human text fixes that but costs 0.13–0.17 macro-F1.
> 4. *Does adding a probe direction change the emotion the model expresses?* It depends on the model: for 0 of 7 emotions on Llama and for 4 of 7 on Gemma, the minimum our rule allowed.
>
> These comparisons are our contribution. We do not claim novelty for linear emotion probing, for cross-domain transfer as such, or for the valence geometry. Nothing here is a claim about model feelings or internal states; the probes are linear read-outs that correlate with emotion-concept text. We release the audit tool (`probekit audit`), the frozen, hash-verified test sets and all pre-registrations.

What changed: the six numbered contributions became four questions with short answers; the 0.857 probe figure from a different split is gone (claim 7 above); the disclaimer from the draft banner moved into the text, where a reader will see it.

## Other rewritten sections

These are the two results sections a reader most needs and most struggles with today. Section numbers follow the suggested structure. Material left out (harness names, commit hashes, generation counts, regime N and F details) belongs in the appendix tables.

### Neutral text (today's 2.6)

> **5. Can raw scores be trusted on neutral text?**
>
> Raw probe scores depend on how long the text is. On 5,014 held-out neutral human comments, under the original calibration, at least one emotion crossed |z| > 3 in 69–83% of one- and two-word comments but in only 15–20% of comments of 20 words or more (Table 3, Figure 3).
>
> Recalibrating within each length bucket, with cross-validation, lowers false alarms to about 1–1.7% per emotion and 4.0–7.4% per passage. That still misses our pre-registered bounds (at most 2% per emotion and 5% per passage, at the upper confidence limit) in every bucket for all three models, because the score tails are heavier than Gaussian. In practice, after recalibration a single threshold of about 2.8–3.3 on the largest |z| keeps false alarms near 5% at every length; without it, the threshold would have to range from 3.7 to 10.9 depending on length.
>
> One threshold also cannot separate neutral from emotional text. With the threshold chosen on LLM-written validation text, the probe trained on the mixed training set recognizes only 0.439 (Llama), 0.291 (Gemma) and 0.193 (Mistral) of 2,507 held-out neutral human passages as neutral, so it labels 56–81% of them as emotional. We re-fitted the threshold on human neutral text, as the 90th percentile of the largest z on a separate reserve of 2,507 passages. Neutral recall rose to 0.900, 0.901 and 0.902, but 8-way macro-F1 on the frozen set fell from 0.587 to 0.416 (Llama; −0.171 \[−0.209, −0.136\]), from 0.568 to 0.406 (Gemma; −0.163 \[−0.202, −0.123\]) and from 0.549 to 0.422 (Mistral; −0.127 \[−0.167, −0.088\]). The rule we pre-registered, neutral recall within 0.05 of 0.90 with no loss in macro-F1, is not met on any model. We pre-registered it for the first-run training set, where the result was the same (macro-F1 fell by 0.121, 0.173 and 0.134); the run on the mixed set is post hoc.
>
> The cost falls on emotional text. All seven emotion classes lose recall, by 0.19–0.43 across the three models, and 62.4%, 64.2% and 63.7% of emotional items that had been labelled with an emotion move to neutral. The scores of emotional and neutral human comments overlap too much for one global threshold. For anyone building a live display or monitor this is the most practical result: without calibration on human text the probe reports emotion in much neutral text, and the simple fix costs more emotion recall than it gains.

### Steering (today's 2.8)

> **6. Do probe directions change what the model writes?**
>
> A probe that reads emotion need not be a handle that writes it. To test this, we added each emotion's probe direction to the residual stream while the model continued 40 neutral prompts, and a separate judge model labelled the emotion in each continuation. An emotion counted as steerable if its judged rate rose more than for all 20 random directions, with a bootstrap interval excluding 0, at a strength where the text stayed fluent by a perplexity limit fixed in advance. We required at least 4 of 7 emotions. We also compared probe directions with plain mean-difference directions, which Marks & Tegmark found more causally implicated in a different domain. Table 4 lists the four experiments.
>
> | Experiment | Model, layer | Question | Rule | Result |
> | --- | --- | --- | --- | --- |
> | 1 | Llama-3.2-3B, after block 16 | Probe beats random? | ≥ 4 of 7 | 0 of 7 |
> | 2 | Llama, fluency-matched strengths | Probe beats random? Mean-difference beats probe? | ≥ 4 of 7; ≥ 3 of 7 | 0 of 7; 2 of 7 |
> | 3 | Gemma-2-2B, after block 14 | Probe beats random? Mean-difference beats probe? | ≥ 4 of 7; ≥ 3 of 7 | 4 of 7; 0 of 7 |
> | 4 | Gemma, both fitted on the same data | Mean-difference beats probe? | ≥ 3 of 7 | 0 of 7 |
>
> On Llama, probe directions never beat random ones. At every strength, the change in the judged rate of the target emotion stayed within ±0.075 (point estimates). With 40 prompts this rules out large effects but not small ones: a shift of up to about +0.15 cannot be excluded. Re-running at fluency-matched strengths gave the same 0 of 7. In a post hoc check, mean-difference directions did steer joy (+0.375 \[+0.200, +0.525\] at strength 0.4) and anger (+0.125 \[+0.025, +0.225\]), and in the fluency-matched run joy and sadness, but they beat the probe directions on only 2 of 7 emotions. On Llama the two kinds of direction were fitted on different corpora, so that comparison mixes the estimator with the training data.
>
> On Gemma, probe directions passed for exactly 4 of 7 emotions: joy (+0.375 \[+0.225, +0.525\]), sadness (+0.250 \[+0.100, +0.400\]), fear (+0.125 \[+0.025, +0.250\]) and surprise (+0.125 \[+0.025, +0.225\]), all at strength 0.3, the largest fluent strength. That is the minimum the rule allows, three of the four rest on one strength, and the intervals are wide, so it is a fragile pass. Mean-difference directions were not better than probe directions at matched fluency, either as first fitted or when both were fitted on the same training data (0 of 7 both times).
>
> A direction fitted to read emotion can therefore write it, but whether it does at a fluent strength depends on the model. Two models, one layer each, one judge and 40 prompts are not enough to say whether probes are causal handles in general. Every count here also rests on a zero-shot judge that passed its gate on human GoEmotions text (macro-F1 0.648) but missed its agreement bar on generated text (section 9).

The norm-versus-effect diagnostic (cosines 0.270 against 0.274 on Llama) and the power details can follow as one short paragraph or move to the appendix. I'd move them.
