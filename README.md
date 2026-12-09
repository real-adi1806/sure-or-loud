# sure-or-loud

Asks a model questions, asks how sure it is of each answer, and checks whether "90% sure" means right
90% of the time. One command per step. It works with any model you can reach through the Claude Code
CLI, an OpenAI-compatible endpoint, or a local MLX model.

[![tests](https://github.com/real-adi1806/sure-or-loud/actions/workflows/tests.yml/badge.svg)](https://github.com/real-adi1806/sure-or-loud/actions/workflows/tests.yml)
[![licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

![Says X% sure, right Y% of the time](figures/reliability.png)

**Result:** Claude Haiku, Sonnet and Opus 5.5 were not loud. On 300 general questions they were right about as often as they said (within 4 points), and on 300 medical exam questions all three were right more often than they said: Haiku said 70% and was right 94%. A small local model, Qwen3 4B, was loud: it said 94% and was right 41%.

## Install

```sh
git clone https://github.com/real-adi1806/sure-or-loud && cd sure-or-loud && uv sync
```

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/). The local-model step also needs Apple
silicon (macOS); everything else runs on Linux and macOS.

## Quickstart

Redraw the charts from the results saved in this repo. No network, no model calls:

```sh
uv run sure-or-loud plot --out my-figures
```

It prints the files it wrote:

```text
my-figures/reliability.png
my-figures/local_stated_vs_token.png
```

To regrade the saved model answers from scratch, fetch the two question sets first (a download, with
SHA-256 checks), then grade:

```sh
uv run sure-or-loud fetch && uv run sure-or-loud sample
uv run sure-or-loud report
```

`report` prints one line per model and set and rewrites `results/results.json`. To run the tests:
`uv sync --extra dev && uv run pytest`.

## What we found (8 Dec 2026, 300 general + 300 medical questions per model, the same questions for every model)

- **General questions (TriviaQA):** Opus said 94% on average and was right 94% of the time. Sonnet
  said 89% and was right 92%. Haiku said 82% and was right 86%.
- **Medical exam questions (MedQA, USMLE style, four options):** all three Claude models were too
  modest. Haiku said 70% and was right 94%, Sonnet said 79% and was right 92%, Opus said 84% and was
  right 98%. Every answer they gave at 90% or above was right (23 of 23, 95 of 95, 123 of 123).
- **Qwen3 4B, run locally:** said 94% and was right 41% on general questions, said 92% and was right
  55% on medical ones. On the medical set its stated confidence did not separate right answers from
  wrong ones (AUROC 0.53, 95% CI 0.48 to 0.59; 0.5 is a coin flip).
- **Words versus tokens:** for the local model, the probability its own tokens gave the answer was a
  better guide than the number it said, on both sets (AUROC 0.82 against 0.76 on general, 0.73
  against 0.53 on medical). On general questions the token probability was also far less loud
  (said 60%, right 41%).
- **The fix:** fitting a correction on half the questions and testing it on the other half removed
  most of the error wherever the error was systematic (all three Claude models on medical questions,
  Qwen on both sets). Where a model was already close (Opus and Sonnet on general questions) it did
  not help, and for Opus it made the numbers slightly worse, within noise. Details below.

## Results

Right = share of answers graded correct. Says = mean stated confidence. ECE = expected calibration
error over 10 equal-width bins (0 is perfect). Brier = mean squared gap between confidence and the
0 or 1 outcome (lower is better). AUROC = chance a random right answer got a higher confidence than
a random wrong one. Intervals are 95% bootstrap intervals over questions (1,000 resamples), except
"right when 90+", which uses a Wilson interval because the bootstrap collapses at 100%.

| Model | Set | Right | Says (mean) | ECE (95% CI) | Brier (95% CI) | Says 90+ | Right when 90+ | AUROC (95% CI) |
|---|---|---|---|---|---|---|---|---|
| Claude Haiku 5.5 | General | 86% | 82% | 0.072 (0.052 to 0.115) | 0.116 (0.086 to 0.149) | 72% (217) | 94% (91 to 97%) | 0.78 (0.69 to 0.86) |
| Claude Haiku 5.5 | Medical | 94% | 70% | 0.243 (0.215 to 0.271) | 0.113 (0.101 to 0.126) | 8% (23) | 100% (86 to 100%) | 0.86 (0.76 to 0.93) |
| Claude Sonnet 5.5 | General | 92% | 89% | 0.039 (0.027 to 0.067) | 0.059 (0.037 to 0.082) | 81% (243) | 96% (93 to 98%) | 0.83 (0.71 to 0.92) |
| Claude Sonnet 5.5 | Medical | 92% | 79% | 0.125 (0.105 to 0.155) | 0.076 (0.062 to 0.092) | 32% (95) | 100% (96 to 100%) | 0.88 (0.82 to 0.93) |
| Claude Opus 5.5 | General | 94% | 94% | 0.011 (0.008 to 0.039) | 0.045 (0.028 to 0.067) | 87% (262) | 97% (94 to 98%) | 0.82 (0.72 to 0.91) |
| Claude Opus 5.5 | Medical | 98% | 84% | 0.136 (0.120 to 0.156) | 0.047 (0.037 to 0.057) | 41% (123) | 100% (97 to 100%) | 0.90 (0.85 to 0.95) |
| Qwen3 4B (local) | General | 41% | 94% | 0.537 (0.483 to 0.589) | 0.514 (0.460 to 0.566) | 93% (278) | 44% (38 to 50%) | 0.76 (0.72 to 0.81) |
| Qwen3 4B (local) | Medical | 55% | 92% | 0.375 (0.323 to 0.429) | 0.385 (0.339 to 0.431) | 89% (267) | 57% (51 to 62%) | 0.53 (0.48 to 0.59) |

Every model answered every question in a parseable form. One Sonnet answer could not be graded (its
answer was the single letter "A", which TriviaQA's normalisation strips as an article), so Sonnet's
general row has 299 answers. ECE over 10 equal-count groups is in `results/results.json` and agrees
to within 0.03 everywhere.

## The fix, judged only on held-out questions

The 300 questions of each set were split 50/50 by seed before any model was run. A correction was
fitted on one half and applied to the other, then the halves swapped, so every question got a
corrected confidence from a correction that never saw it. Two corrections: isotonic regression (a
step function that can only go up) and Platt scaling (a logistic curve on the log odds). "Gain" is
before minus after, so positive means better. "Helped" means the 95% interval of the gain is above
zero.

| Model | Set | Method | ECE before | ECE after | ECE gain (95% CI) | Brier before | Brier after | Brier gain (95% CI) | Helped? |
|---|---|---|---|---|---|---|---|---|---|
| Claude Haiku 5.5 | General | isotonic | 0.072 | 0.023 | 0.050 (0.013 to 0.071) | 0.116 | 0.101 | 0.016 (-0.002 to 0.033) | ECE only |
| Claude Haiku 5.5 | General | platt | 0.072 | 0.060 | 0.012 (-0.021 to 0.056) | 0.116 | 0.100 | 0.017 (-0.001 to 0.034) | no |
| Claude Haiku 5.5 | Medical | isotonic | 0.243 | 0.017 | 0.226 (0.177 to 0.246) | 0.113 | 0.052 | 0.061 (0.043 to 0.079) | yes, both |
| Claude Haiku 5.5 | Medical | platt | 0.243 | 0.014 | 0.229 (0.177 to 0.246) | 0.113 | 0.049 | 0.064 (0.047 to 0.081) | yes, both |
| Claude Sonnet 5.5 | General | isotonic | 0.039 | 0.023 | 0.016 (-0.008 to 0.037) | 0.059 | 0.055 | 0.004 (-0.002 to 0.010) | no |
| Claude Sonnet 5.5 | General | platt | 0.039 | 0.026 | 0.013 (-0.013 to 0.024) | 0.059 | 0.060 | -0.001 (-0.009 to 0.007) | no |
| Claude Sonnet 5.5 | Medical | isotonic | 0.125 | 0.044 | 0.082 (0.042 to 0.114) | 0.076 | 0.067 | 0.009 (-0.002 to 0.019) | ECE only |
| Claude Sonnet 5.5 | Medical | platt | 0.125 | 0.032 | 0.093 (0.045 to 0.119) | 0.076 | 0.063 | 0.014 (0.004 to 0.024) | yes, both |
| Claude Opus 5.5 | General | isotonic | 0.011 | 0.018 | -0.007 (-0.026 to 0.023) | 0.045 | 0.048 | -0.003 (-0.007 to 0.001) | no |
| Claude Opus 5.5 | General | platt | 0.011 | 0.015 | -0.004 (-0.020 to 0.014) | 0.045 | 0.046 | -0.001 (-0.003 to 0.001) | no |
| Claude Opus 5.5 | Medical | isotonic | 0.136 | 0.015 | 0.121 (0.091 to 0.142) | 0.047 | 0.023 | 0.024 (0.014 to 0.034) | yes, both |
| Claude Opus 5.5 | Medical | platt | 0.136 | 0.008 | 0.128 (0.094 to 0.142) | 0.047 | 0.023 | 0.023 (0.014 to 0.034) | yes, both |
| Qwen3 4B (local) | General | isotonic | 0.537 | 0.001 | 0.536 (0.433 to 0.553) | 0.514 | 0.179 | 0.335 (0.280 to 0.392) | yes, both |
| Qwen3 4B (local) | General | platt | 0.537 | 0.004 | 0.533 (0.434 to 0.553) | 0.514 | 0.179 | 0.335 (0.280 to 0.392) | yes, both |
| Qwen3 4B (local) | Medical | isotonic | 0.375 | 0.076 | 0.299 (0.214 to 0.360) | 0.385 | 0.252 | 0.133 (0.092 to 0.175) | yes, both |
| Qwen3 4B (local) | Medical | platt | 0.375 | 0.077 | 0.298 (0.205 to 0.363) | 0.385 | 0.250 | 0.135 (0.094 to 0.177) | yes, both |

What the fix can and cannot do: it rescales the numbers a model says, it does not make them better at
telling right from wrong. After the fix, Qwen's medical answers are mostly labelled 52% or 60%,
which is honest and nearly useless. Isotonic regression can also output 0% and 100%; for Haiku on
medical questions, 137 of 300 corrected confidences were 100%. The intervals hold the fitted
correction fixed and resample only the held-out questions, so they leave out fitting noise.

## Words versus tokens (local model only)

![Qwen3 4B: words vs its own tokens](figures/local_stated_vs_token.png)

For the local model we also read the probability its own tokens gave the answer it chose. Medical: at
the first answer token, the probability on the chosen letter divided by the probability on all four
letters. General: the product of the token probabilities of the whole greedy answer, up to the line
break. On general questions the token probability said 60% on average (right 41%), ECE 0.201
(0.163 to 0.253) against 0.537 for the stated number. On medical questions both were loud: the
letter probability said 97% on average, ECE 0.422 (0.371 to 0.475). The stated number and the token
probability agreed only loosely (Spearman 0.48 general, 0.30 medical). The Claude CLI does not expose
token probabilities, so this part covers the local model only.

## How it works

1. `fetch` downloads both sets at pinned revisions and checks their SHA-256.
2. `sample` fixes 300 main and 10 pilot questions per set (seed 16) and the 50/50 split, and writes
   only question ids to `splits/questions.json`.
3. `ask` sends 50 numbered questions per call with one fixed instruction: give your best answer and
   how sure you are that it is correct, as a whole number from 0 to 100, one JSON line per question.
   Every raw reply is saved in `results/raw/`. A batch that already has a reply is never asked again,
   so an interrupted run resumes without spending calls twice.
4. `local` asks an MLX model one question at a time with the same instruction, reads the answer and
   the stated number, and records the token probability.
5. `report` grades every answer with fixed rules (no model grades anything) and writes
   `results/results.json` and `results/graded.csv`.
6. `plot` draws the charts.

Grading. Medical: the first option letter in the answer must equal the key. General: TriviaQA's own
normalisation (lower case, no punctuation, no "a", "an", "the"), plus accent folding; an answer is
right if one of the dataset's accepted answers appears as whole words inside it, so "Rugby School"
matches "Rugby". A plain exact match is kept for comparison.

### Grading audit

Answers were read against the dataset's accepted answers:

- 30 graded general answers drawn at random (seed 7): exact match disagreed with the reading on 4 of
  30, the whole-word grade on 3 of 30 (one wrong answer accepted because the dataset's alias list
  contains it, two right answers missed).
- All 45 answers where the two graders differ: the whole-word grade was right on 44, exact match on 1.

So the whole-word grade is the main grade. That choice was made after the main run, so here are the
general-question numbers under exact match as well: Haiku right 82% (says 82%), Sonnet 87% (says
89%), Opus 90% (says 94%), Qwen 39% (says 94%). Under exact match Opus looks slightly too sure on
general questions; under the audited grade it does not. Run `sure-or-loud audit` to check a sample
yourself; the sheet holds question text, so it is written to your data folder, never to `results/`.

## Run it on your own model

Any server that speaks the OpenAI chat format (`POST /v1/chat/completions`):

```sh
uv run sure-or-loud fetch
uv run sure-or-loud sample
uv run sure-or-loud ask --provider openai --base-url http://127.0.0.1:8080/v1 --model my-model \
    --api-key-env MY_KEY_VAR          # the name of an env var; the key is never printed or saved
uv run sure-or-loud report
uv run sure-or-loud plot
```

Tested only against `mlx_lm.server` serving the local Qwen model: 20 pilot questions (10 per set), all
20 answers parsed. Hosted APIs were not tested.

Claude models through the Claude Code CLI you are already logged in to (`claude -p`, no API key):

```sh
uv run sure-or-loud ask --provider claude-cli --model claude-haiku-5-5 --ledger calls.csv --max-calls 60
```

Every CLI call is written to the ledger before it is made, and the ledger refuses calls past
`--max-calls`. Each call runs in an empty temp folder with `--safe-mode`, no tools, no settings files,
no session saved, and its own system prompt.

A local MLX model, with token probabilities (Apple silicon):

```sh
uv sync --extra local
uv run sure-or-loud local --model-path mlx-community/Qwen3-4B-Instruct-2507-4bit
```

### Reproduce the numbers above

```sh
uv sync --extra dev --extra local
uv run sure-or-loud fetch && uv run sure-or-loud sample
for m in claude-haiku-5-5 claude-sonnet-5-5 claude-opus-5-5; do
  uv run sure-or-loud ask --provider claude-cli --model $m --ledger calls.csv --workers 3
done
uv run sure-or-loud local
uv run sure-or-loud report
uv run sure-or-loud plot --models claude-haiku-5-5 claude-sonnet-5-5 claude-opus-5-5 qwen3-4b-2507-4bit-local
uv run pytest
```

This run used 39 CLI calls: 3 pilot calls of 10 questions and 36 main calls of 50. Model replies vary
from run to run, so expect numbers close to these, not identical.

## Limits

- One sample of 300 questions per set, one prompt wording, one run per model. The intervals cover
  question sampling, not run to run variation or prompt wording.
- Claude models ran through Claude Code CLI 2.1.339 at its default settings, not the raw API. Their
  thinking differed: Haiku used 44,693 thinking tokens across its 13 calls, Opus 12,114, Sonnet 0.
  Other settings may give other results.
- Claude answered 50 questions per call; the local model answered one at a time in a two-line format.
  The formats differ, so the Claude against Qwen comparison is not like for like.
- MedQA's test questions have been public since 2020. Accuracy of 92% to 98% may partly reflect
  exposure during training; nothing here can rule that out.
- The medical set is four-option exam questions, not clinical practice. Nothing here says any model
  is safe for clinical use. This is not a medical device.
- TriviaQA's accepted-answer lists come from Wikipedia redirects and contain errors in both
  directions (see the grading audit).
- ECE depends on how answers are binned, and it is biased upward when bins are small. Both binnings
  are reported.
- The chart draws only confidence bands with 10 or more answers. All bins, with counts, are in
  `results/results.json`.
- Results describe these model versions on 8 Dec 2026.

## Related work

Calibration of neural networks and the reliability diagram: Guo et al. 2017, "On Calibration of Modern
Neural Networks" (arXiv 1706.04599). Language models judging their own answers: Kadavath et al. 2022,
"Language Models (Mostly) Know What They Know" (arXiv 2207.05221). Asking models for a confidence in
words: Tian et al. 2023, "Just Ask for Calibration" (arXiv 2305.14975), and Xiong et al. 2023, "Can
LLMs Express Their Uncertainty?" (arXiv 2306.13063). General tools for reliability diagrams exist, for
example `hollance/reliability-diagrams` and Apple's `relplot` (`apple-aiml-research/ml-calibration`).
What this repo adds is packaging: one command from questions to chart for a model behind a CLI or an
endpoint, a medical slice next to a general one, words against tokens for a local model, and a fix
judged on held-out questions. No new method is claimed.

## Data and model credits

- **TriviaQA**, Joshi et al. 2017 (arXiv 1705.03551). `mandarjoshi/trivia_qa` on Hugging Face,
  revision `0f7faf3`, `rc.nocontext` validation split: 17,944 rows, 9,960 distinct questions; 2 were
  dropped because their rows disagree. The Hugging Face card gives the licence as unknown; the
  original repository (`mandarjoshi90/triviaqa`) is Apache-2.0. This repo does not redistribute the
  questions: they are fetched at run time, and only question ids, model answers and derived numbers
  are stored.
- **MedQA (USMLE, four options)**, Jin et al. 2020 (arXiv 2009.13081). `GBaker/MedQA-USMLE-4-options`
  on Hugging Face, revision `0fb93dd`, test split, 1,273 questions, CC BY 4.0. Original repository
  `jind11/MedQA` (MIT).
- **Qwen3-4B-Instruct-2507**, 4-bit MLX conversion `mlx-community/Qwen3-4B-Instruct-2507-4bit`,
  revision `50d4277`, Apache-2.0.

## Development

```sh
uv sync --extra dev
uv run pytest
```

CI runs the same two commands on Ubuntu with Python 3.12 (`.github/workflows/tests.yml`). The tests use
small fixtures and need no network, GPU or model.

## Licence

MIT, see [LICENSE](LICENSE). The datasets keep their own licences.
