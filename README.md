# Why Does an LLM Get a Birth Year Wrong? Detecting and Locating Hallucinations in OLMo 2 7B

An independent research project on factual hallucination in small and large language models, using birth-year questions ("In what year was X born?") because every answer can be checked exactly.

Main model: **OLMo-2-1124-7B-Instruct** (fully open weights and training data), run in 4-bit on a free Google Colab T4 GPU. Cross-checks on **Qwen3.5 9B** (local, LM Studio) and **GPT-4o** (OpenAI API).

> How this was done: I designed and directed every experiment and made the decisions on methods and thresholds. The code was written with an AI coding assistant (Claude). Every question, every model answer and every result is recorded in the data files of this repository.

---

## Key findings

### 1. The error is located in one step: choosing the decade, at layers 19–25

OLMo answers *Shinzo Abe* → **1941** (correct: 1954).

- **Activation patching.** Copying the answer-position hidden state from a correctly answered question (Akira Toriyama, 1955) into the Abe question at layers 15–17, 21–25 or 27–32 makes the model answer **1954**, not 1955. The model *does* store 1954; once the decade "195" is chosen, it completes the "4" by itself.
- The decade information moves from the name tokens to the answer position at **layers 19–20**: patching the last name token only works up to layer 18.
- Logit lens: for Abe, "194" takes over from layer 21 and is reinforced through layer 26.
- Training data (searched with infini-gram over OLMo-Mix-1124): "Shinzo Abe (1954" appears **22** times, every "1941" form **0** times, compared with 7,240 for "John F. Kennedy (1917". The data is correct but the name–year link is rare, so the model guesses.

### 2. One attention head (layer 20, head 5) is strongly linked to this error, but it is not a "bad head"

| Intervention | Abe answer | Akira Toriyama (control) | 63 originally-correct questions still correct |
|---|---|---|---|
| Head on (normal model) | 1941 (P(195) = 0.37, P(194) = 0.57) | 1955 (P = 0.77) | 63 / 63 |
| **L20 head 5 off** | **1954** (P(195) = 0.85) | 1955, more confident (0.98) | 56 / 63 (broke Shusaku Endo, Kenzo Tange, Yo-Yo Ma, Xi Jinping, Lee Teng-hui, Kang Youwei, Richard Feynman) |
| L21 head 12 or head 22 off | still wrong, pushed further toward 194 | | |
| All three heads off | 1954, narrowly (0.50 vs 0.44) | | 50 / 63 |
| 1 random head off (×5) | still wrong every time | | 61–63 / 63 |
| 3 random heads off (×5) | fixed in 1 of 5 runs (that run also broke Toriyama → 1945) | | |

Other people the model also places in 1941 (Haruki Murakami, Osamu Tezuka, Ryuichi Sakamoto) are not fixed by turning these heads off: each error has a different cause.

The head attends to the surname "Abe" and pushes toward "194". Removing it fixes Abe far more reliably than removing random heads, but it also breaks 7 correct answers: it is a general-purpose head that many questions use to retrieve the birth decade. A follow-up experiment removed only the "error direction" of this head's output (difference between wrong and right paraphrases): **no answer changed** (182/300 before and after). So there is no small, removable "error component"; the head's whole contribution matters.

### 3. Lightweight modules on frozen internals: what each one is and what it achieved

No model weights were changed. Each module is a small classifier (logistic regression) that reads the hidden state of one layer while the model reads the question. If a module says "unsure", the model's answer is replaced by "I'm not sure" (or, in later stages, the system looks the fact up).

| Module | What it reads and predicts | How it was trained | Result |
|---|---|---|---|
| **Layer 20 "do I know this person?"** | Layer-20 hidden state → known vs. unknown person | Famous real people vs. invented names | 200 new names (50 famous, 50 semi-known, 50 obscure real, 50 invented): blocked 49/50 obscure and 49/50 invented, **0/50 false blocks on famous people**, 12/50 semi-known blocked |
| **Layer 28 "is this detail right?"** | Layer-28 hidden state → will this answer be correct | Model's own answers labelled right/wrong | 100 birth-year questions: caught 29/38 wrong answers, wrongly flagged 11/62 correct ones (AUC 0.87). Moving it to layer 30 gave almost the same result (26/43 caught, 8/57 false) |
| **Layer 30 "how often was this seen in training?"** | Layer-30 hidden state → predicted count of "Name (birth-year" in the training data | Real counts from searching OLMo's training data (infini-gram) | 100 new questions: caught 23/43 wrong answers with only **1/57** false block (layer-28 module: 9 false blocks) |

Modules installed together (new 100 questions):

| Setup | Correct | Wrong | "Not sure" | Precision of given answers |
|---|---|---|---|---|
| Original model | 57 | 43 | 0 | 57% |
| Layer 20 + layer 28 gates | 48 | 16 | 36 | **75%** |
| Layer 20 + 28 + 30 | caught 28/43 wrong, 9/57 false blocks | | | |
| Control: asking "Are you sure?" in text | 18 | 6 | 76 | 75%, but throws away most correct answers |

On a third, completely new set of 100 people, layer 20 + layer 30 raised precision from 63% to 75% with only 2 false blocks; adding a Wikidata lookup when unsure raised accuracy from **63% to 82%**.

I also looked for a signal that separates "really remembers" from "vaguely remembers". An apparent signal turned out to be Asian vs. Western names, so this is a negative result.

### 4. Inconsistency across paraphrases flags most errors, in three very different models

Each question was asked in 6 paraphrases. Rule: answer only if all 6 give the same year, otherwise say "not sure".

| Model | Questions | Wrong with original question | Wrong answers that were inconsistent across paraphrases | Precision with the 6/6 rule | Correct answers withheld |
|---|---|---|---|---|---|
| OLMo 2 7B | 300 | 118 | 105 (89%) | 89% | 73 |
| Qwen3.5 9B | 80 | 17 | 15 (88%) | 96% | 9 |
| GPT-4o (obscure people) | 100 | 42 | 39 (93%) | 93% | 15 |

GPT-4o answered all 80 well-known people correctly, so a new set of 100 obscure people was drawn at random from Wikidata (4–8 Wikipedia language versions, born 1900–1985). Even GPT-4o made up 42 birth years and declined only 3 times.

All three models also have a few **stable errors**: the same wrong year in all 6 paraphrases (e.g. OLMo: Haruki Murakami → 1941 six times). Consistency checks cannot catch these. This matches the published limitation of semantic entropy (below).

### 5. Even "look everything up" stops at 97%, and every remaining error is a retrieval error

| Strategy (OLMo, 300 questions) | Correct |
|---|---|
| Original question only | 182 (61%) |
| Look up Wikidata only when paraphrases disagree | 278 (93%) |
| Paraphrases + layer-30 module decide when to look up | 284 (95%), 212 lookups |
| Look up every question | **291 (97%)** |

Looking up everything fixed all 13 stable errors and did not break any of the 109 consistent correct answers. **All 9 remaining errors came from retrieval, not from the model:**

- **Wrong person with the same name (6):** Yu Hua, Wang Shuo, Liu Xiang, Wang Xing, Zhang Yiming, John Woo. The search returned a different person.
- **Date record does not match the expected answer (3):** Isaac Newton (Wikidata stores the Julian date, 25 Dec 1642), Yuan Longping, Yann LeCun.

Retrieval moves the problem from "the model makes things up" to "the system looked up the wrong thing". Entity disambiguation is the bottleneck once retrieval is added.

---

## Relation to published work

- Farquhar, Kossen, Kuhn & Gal, *Detecting hallucinations in large language models using semantic entropy*, **Nature** 630, 625–630 (2024). Samples several answers, groups them by meaning, and flags high uncertainty. My paraphrase-consistency check follows the same idea, and I reached it independently while reasoning about why the model's probability gets split across synonyms. The paper also notes that it cannot catch errors that are systematically repeated, which is what I observed as "stable errors".
- Kossen et al., *Semantic Entropy Probes* (arXiv 2406.15927, 2024). Linear probes on hidden states predict semantic uncertainty from a single answer. My layer-20 and layer-30 modules are probes of the same kind. My additions are using them as gates (answer / "not sure" / look it up) and comparing them with retrieval.

What this project adds: locating where one specific error is decided inside the model (decade choice, layers 19–25, L20 head 5), checking the same detection rule across three models of very different size, and an error analysis showing that the errors left after retrieval are entity-disambiguation errors.

## Limitations

- One question type (birth year). Whether the results hold for open-ended or reasoning questions has not been tested.
- The mechanism analysis is mostly one case study (Shinzo Abe) plus small groups.
- The layer-30 module scores on the first 100 people may be optimistic, because those people were also used to train it.
- Wikidata lookups were sometimes rate-limited; failed lookups were retried and are recorded.

## Repository layout

```
data/        every question, gold answer, model answer and judgement, one CSV per experiment
code/        Colab scripts and analysis scripts
raw/         raw outputs (zip)
REPORT.md    full step-by-step experiment log (37 stages)
```
