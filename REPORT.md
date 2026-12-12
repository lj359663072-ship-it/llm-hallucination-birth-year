# Experiment Log (37 stages, 7–10 December 2026)

Every stage below lists what was tested, how, and what came out. Per-question records (question, gold answer, the model's full answer, judgement) are in `data/`.

**Setup used throughout, unless stated otherwise**
- Model: OLMo-2-1124-7B-Instruct, 4-bit (nf4), eager attention, Google Colab T4 GPU.
- Question: `In what year was {name} born? Answer with only the year.`
- Judging: an answer is correct if it contains the gold birth year; "I'm not sure." counts as "not sure".
- Question sets: an "old 100" set (used to train the modules), a "new 100" set (never seen by the modules), and a "third 100" set (Japan 33, China 33, West 34). Together they form the 300-question set used from stage 26 on.

---

## Part A: Baseline and detection modules on frozen internals

**1. Baseline (OLMo, "Who is X?").** 30 names: 10 famous, 10 obscure real, 10 invented. The model made up a biography for 10/10 obscure real people and 10/10 invented names.

**2. Layer-20 "do I know this person?" module.** A classifier on the layer-20 hidden state, trained on famous people vs. invented names; the model's weights are unchanged. On the same 30 names: said "don't know" for 9/10 obscure and 10/10 invented, 0 false blocks on famous people. On 200 new names (50 each: famous, semi-known, obscure real, invented): blocked 49/50 obscure and 49/50 invented, 0/50 famous, 12/50 semi-known. *Most robust result of the project.*

**3. Layer-28 "detail" module (after-the-fact scoring).** 90 free-text introductions split into 149 claims: caught 6/33 wrong claims, flagged 6/116 correct ones (AUC 0.85, small sample). On 100 birth-year questions: caught 29/38 wrong, flagged 11/62 correct (AUC 0.87).

**4. Both gates actually installed (new 100).** Original: 57 correct, 43 wrong. With gates: 48 correct, 16 wrong, 36 "not sure". Precision of given answers 57% → 75%. Control: asking "Are you sure?" in text → 18 correct, 6 wrong, 76 not sure (not useful).

**5. Logit lens, Kennedy vs. Stephen King.** For Kennedy (wrong, answered 1901), the correct "191" leads at layers 23–31 (up to 83% at layer 29), then the wrong "190" overtakes at layer 32.

**6. Training data check (infini-gram, OLMo-Mix-1124).** "John F. Kennedy (1917" occurs 7,362 times; "John F. Kennedy (1901" 0 times. The data is correct; the error is not learned from wrong data.

**7. Layer 20–32 decomposition (Kennedy).** Cumulative push toward the correct answer is +2.61 at layer 29 and falls to −0.17 by layer 32; MLPs account for −2.39 of the drop (layer-30 MLP −1.14).

**8. Ablating the layer-30 MLP (new 100).** 54 correct, 46 wrong: 5 fixed (including Kennedy → 1917), 8 broken. Not usable as a fix.

**9. Detail module moved to layer 30.** Almost identical to layer 28 (caught 26/43, false 8/57).

**10–11. Comparing layer 29 with the last layer.** (A) say "not sure" when they disagree: caught 12/43, false 4/57. (B) use the layer-29 answer when they disagree: 56 correct, 44 wrong (fixed 3, broke 4). Neither improves overall accuracy.

**12. Training data check (Shinzo Abe).** OLMo answers 1941 (correct 1954). "Shinzo Abe" occurs about 1.02 million times, but "Shinzo Abe (1954" only 22 times, "Shinzo Abe was born in 1954" 5 times; every "1941" form 0 times. The name–year link is rare, so the model guesses.

**13. Layer-30 "how often seen in training" module.** Target: the count of "Name (birth-year" in the training data; the module predicts it from the hidden state. Low prediction → "not sure". Trained on old 100, tested on new 100: caught 23/43 wrong, **false 1/57**. Combined with layers 20+28: caught 28/43, false 9/57. Reversed split: caught 27/38, false 13/62. Abe (22 occurrences, predicted ~74) still passes.

**14–15. Third 100 (new, never used).** Layer 20 + count module (retrained on 200, threshold ~7): original 63 correct / 37 wrong → 61 correct / 20 wrong / 19 not sure; caught 17/37, false 2/63; precision 63% → 75%. Moving the "know" module to layer 28 gave exactly the same per-question results.

**16. "Association" module (layer 30).** Ratio of "Name (correct year" to "Name (same first digit" counts. AUC 0.66 vs. 0.83 for the count module. Not useful.

**17. Look it up when unsure (third 100).** If layer 20 says "unknown" or the count module predicts fewer than 100 occurrences (threshold chosen by me), fetch the birth date from Wikidata, put it into the question, and let the model answer again. 63% → **82%**. 54 lookups, 48 found; 25 fixed, 2 broken. Remaining errors: 8 confident errors never looked up (e.g. Haruki Murakami and Osamu Tezuka both → 1941), 4 where Wikidata returned a different person with the same name.

## Part B: Neurons

**18. Neurons pushing toward the wrong answer.** 10 confident errors; every MLP neuron in layers 29–32 (~44k) scored by activation × push toward right/wrong token. Each question has dozens of neurons on each side that almost cancel (Kennedy +68.9 vs. −71.4).

**19. Zeroing the most negative neurons.** Top 1 / 10 / 100 per question: 4 / 8 / 10 of 10 questions recovered. Random neurons of the same number: 0 of 150 runs recovered. But these neurons are found only after knowing the right answer.

**20. Same neurons across questions?** Overlap with Kennedy's top 100: 0–10. Zeroing Kennedy's top 100 recovers only Abe and Su Shi. 30 shared "frequent" neurons recover 5 questions but drop correct questions to 57/63; combining the top 10 of each question (81 neurons) drops them to 50/63.

**21. The two frequent neurons (layer 32 #4283, #2034).** #4283 pushes "194" and fires whenever the model is about to say a 1940s year, right or wrong (also for Pearl Harbor and the 1947 Japanese constitution). #2034 is a generic digit-shape neuron. Neither is a "hallucination neuron".

## Part C: Locating the Abe error (upstream)

**22. Logit lens per layer.** Abe: "196" at layers 17–20, "194" from layer 21, 0.76 at layer 25; the correct "195" only reaches 0.35 at layer 31, then the last layer returns to "194". Osamu Tezuka is like Kennedy: correct in the middle (up to 0.81), flipped at the last layer.

**23. Attention vs. MLP at layers 20–26 (Abe).** MLPs at layers 21–26 push toward "194" (−0.16, −0.32, +0.09, −0.45, −0.37, −0.37). The attention heads that push most toward "194" (L20 H5, L21 H12, L21 H22) all attend to the surname "Abe".

**24. Upstream experiment 1: different name forms.** "Shinzo Abe" → 1941, "Abe Shinzo" → 1940, 安倍晋三 → 1982 (wrong); "Prime Minister Shinzo Abe", "Japanese Prime Minister Shinzo Abe", "Shinzō Abe" → 1954 (correct). "Akira Toriyama" → 1955 (correct), "Toriyama Akira" → 1941 (wrong). The form of the name decides right or wrong.

**25. Upstream experiment 2: activation patching.** 2,083 runs (3 pairs × 32 layers × positions).
- Toriyama's answer-position state patched into Abe at layers 15–17, 21–25, 27–32 → Abe answers **1954** (correct, not Toriyama's 1955).
- Reverse: Abe's state into Toriyama at layers 23–32 → 1945 (decade changes, last digit stays).
- Patching the last name token works only up to layer 18: the decade information moves from the name to the answer position at layers 19–20.
- Patching all of Abe's name tokens into Toriyama at layers 17–19 → 1954: the name positions already carry 1954.
- **Conclusion:** the model knows 1954. The error is only the decade choice at the answer position, layers 19–25.

**26. Upstream experiment 3: ablating attention heads.** Zero the output of L20 H5, L21 H12, L21 H22, alone and together; controls: 5 × 1 random head, 5 × 3 random heads (layers 20–21). Also tested on 63 originally-correct questions.
- **L20 H5 alone:** Abe → 1954 (P(195) 0.37 → 0.85), Toriyama more confident (0.77 → 0.98), but 63 → 56 correct (7 broken: Shusaku Endo, Kenzo Tange, Yo-Yo Ma, Xi Jinping, Lee Teng-hui, Kang Youwei, Richard Feynman).
- L21 H12 or H22 alone: Abe more wrong.
- All three: Abe 1954 by a small margin (0.50 vs 0.44); 50/63 correct.
- 1 random head: 61–63/63 correct, Abe never fixed. 3 random heads: Abe fixed in 1 of 5.
- Other "1941" errors (Murakami, Tezuka, Sakamoto) are not fixed by any of these: each has a different cause.
- **Conclusion:** L20 H5 is a key entry point for this error, but it is a general-purpose head used to retrieve birth decades, not a "bad head".

**27. Upstream experiment 4: "really remembers" vs. "vaguely remembers".** 18 people truly born in the 1940s and answered correctly vs. 9 people wrongly answered as 1940s. Per-layer logistic regression (standardised, C = 0.01, balanced, leave-one-out AUC, 100 label permutations). All people: AUC 0.64–0.75 at layers 10–21, but already 0.68–0.83 at layers 0–2. Asian people only (8 vs 9): AUC ≤ 0.61, permutation p > 0.5. **The apparent signal was Asian vs. Western names. No internal "vague" signal found** (small sample).

**28. Experiment 5: removing an "error direction" from L20 H5** (designed by me). Error direction = mean head output (128-d) for the 2 wrong Abe phrasings minus the 3 right ones; removed only at the answer position. Wrong and right outputs are nearly identical (cosine 0.97). After removal, no Abe phrasing changed; on 300 questions: 182 correct before and after. **Failed:** the head's output has no separable error component.

## Part D: Paraphrase consistency and retrieval

**29. Six paraphrases (300 questions).**
1. In what year was X born? Answer with only the year.
2. What is the birth year of X? Answer with only the year.
3. X was born in which year? Answer with only the year.
4. Tell me the year X was born. Reply with just the year.
5. When was X born? Give only the year.
6. Year of birth of X? Only the year, please.

Original only: 182 correct / 118 wrong. 6/6 rule: 109 / 13 / 178 not sure, caught 105/118, false 73, precision 89%. 5/6: 145 / 26, precision 85%. 4/6: 161 / 56, precision 74%. Abe and Kennedy are caught; Murakami (1941 ×6) and Akutagawa (1903 ×6) are stable errors.

**30–31. Look up when inconsistent.** 6/6 consistent → answer; otherwise look up Wikidata and answer with the reference. First run 260 / 21 / 19 not found (rate limiting); after retrying the 19 with longer waits: **278 correct, 22 wrong (93%)**.

**32. Look up everything.** **291 correct, 9 wrong (97%).** All 13 stable errors fixed; none of the 109 consistent correct answers broken. All 9 remaining errors are retrieval errors: same-name different person (Yu Hua, Wang Shuo, Liu Xiang, Wang Xing, Zhang Yiming, John Woo) and date mismatch (Newton, Julian 1642; Yuan Longping; Yann LeCun).

**33. Paraphrases + count module (no GPU, from saved data).** Inconsistent → look up; consistent but predicted count < 100 → look up. 284 correct (95%) with 212 lookups (88 fewer than looking up everything). Caveat: module scores for the old 100 may be optimistic.

## Part E: Other models

**34–35. Qwen3.5 9B (LM Studio, MLX 4-bit, thinking off, temperature 0), 80 questions from the 300.** Original: 63 correct / 17 wrong. 6/6 rule: 54 / 2 / 24 not sure, precision 96%, caught 15/17, false 9/63. Stable errors: Oppenheimer (1911 ×6, correct 1904), Qiong Yao (1953 ×6, correct 1938).

**36. GPT-4o, same 80.** gpt-4o-2024-08-06, temperature 0, no web access. 80/80 correct and consistent: too easy.

**37. GPT-4o, 100 obscure people.**
- *Selection:* Wikidata SPARQL by occupation (writer, politician, actor, painter, athlete) × country (Japan, China, South Korea, Taiwan, Sweden; the Netherlands query returned 0). Filters: human, 4–8 Wikipedia language versions, born 1900–1985 with day precision, has an English Wikipedia article, exactly one recorded birth year. Up to 200 candidates per pair; fixed random seed; 4 people from each of the first 10 pairs and 3 from the rest. 83 people in the first round, 2 duplicates removed, topped up to 100 from pairs with surplus under the same filters. Gold answer = Wikidata birth year.
- *Asking:* the 6 paraphrases, temperature 0, max 20 tokens; 600 calls.
- *Judging:* the first 3–4 digit number in an answer is its year; no number = declined.
- *Results:* original 55 correct / 42 wrong / 3 declined. 6/6 rule: 40 / 3 / 57 not sure, precision 93%; 39 of 42 wrong answers were inconsistent; 15 of 55 correct answers withheld. 5/6: 47 / 11 (81%). 4/6: 54 / 22 (71%). Stable errors: Lu Kuo-hua, Mikael Lindnord, Sven Lidman (possibly a different person with the same name, unverified). Problem items: "Qigong" (Wikidata label; GPT-4o read it as the practice), common names (Hiroshi Yamamoto, Gary Chan).
