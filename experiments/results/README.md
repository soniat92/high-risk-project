# Shared medical-question experiment

Run from the repository root on Python 3.11. A CPU suffices. XGBoost needs
`libomp` on macOS. The public datasets and encoder are pinned. The hosted
evaluation makes billable requests and should be run only with approval.

## Reproduce local results

```sh
uv sync --locked --group training --python 3.11
uv run --locked --group training jupyter lab
```

Run `notebooks/distraction_filtering.ipynb` to write
`data/prepared/cases.jsonl`. Then run each stage in its own process to keep the
PyTorch and XGBoost OpenMP runtimes separate.

```sh
uv run --locked --group training python experiments/results/local.py prepare
uv run --locked --group training python experiments/results/local.py train-text
uv run --locked --group training python experiments/results/local.py train-xgb
uv run --locked --group training python experiments/results/local.py predict
```

`settings.json` records the training row counts and encoder revision.
`cutoffs.json` records decisions based on `calibration.csv`. A null cutoff means
the filter abstains on all inputs. `filter_predictions.csv` and
`filter_summary.csv` cover the 750 test inputs. The 150 clean questions are
shared controls for both distracted datasets and appear once.

Logistic and neural training use both inserted sentences per training question
and all candidates from the clean training questions. MedDistractQA XGBoost uses
features from the distracted input for an inserted sentence and from the clean
input for a negative candidate. For five training insertions that did not map
to a single exact candidate, its contextual similarities use the clean context
and question, and its position comes from replacing the insertion with a
single placeholder sentence. Evaluation uses the shared splitter throughout.

The MedPAIR XGBoost arm uses the existing consensus-label and feature builder
and calibrates on MedDistractQA. The MedPAIR overlap check compares normalized
full question text and flags near matches with at least ten shared distinct
word trigrams and a Sørensen–Dice coefficient of at least 0.80. Training
excludes a near match with a MedDistractQA calibration or test input. The
MedPAIR test split is checked against all MedDistractQA splits and the retained
MedPAIR training questions. `medpair_overlap.csv` records the decisions.
When the shared splitter yields a candidate without a uniquely aligned
consensus relevance label, a removal is counted separately as unlabeled.

## Reproduce hosted results

```sh
uv run --locked --group training python experiments/results/answer.py --limit 20
uv run --locked --group training python experiments/results/answer.py
```

These commands only count requests. With approval and the API key in the
environment or repository `.env`, add `--execute` to the pilot, inspect its
outputs, then add `--execute` to the full run. The response cache is shared
between them. The same answer prompt shares one call across methods. Answer
changes are paired with the unfiltered answer to the same test input. Accuracy
intervals bootstrap the difference over matched question IDs, keeping both
variants together. Invalid answer replies count as incorrect and are tallied
separately. Unreadable filter replies leave the input unchanged and are also
tallied separately.

### Direct GPT follow-up prompt

`unrelated_aside.txt` narrows the removal rule and was written after the
original test results were available. It is a follow-up on the same test
questions. The filter model, numbered input, output schema and answer model
are identical. Output files carry the suffix `_unrelated_aside` and the pilot
also carries `_20`. Existing answer prompts share the same cache.

```sh
uv run --locked --group training python experiments/results/answer.py --limit 20 \
  --filter-instruction-file experiments/results/unrelated_aside.txt
uv run --locked --group training python experiments/results/answer.py \
  --filter-instruction-file experiments/results/unrelated_aside.txt
```

With approval, add `--execute` to the pilot first, then to the full command
after checking the pilot.

## MedGemma (MedDistractQA test only)

`medgemma_results/` holds the filter edits of Colab run `458110678a` and their scores. The run ID matches the model, llama.cpp build and prompt in `notebooks/medgemma_colab.ipynb`; the prompt is the one in `unrelated_aside.txt`. The outputs saved inside that notebook are not from the reported edits. `medgemma_answers.py` scores the edits with GPT-4.1 mini (needs `OPENAI_API_KEY`). `medpair_counts.py` (local, no API calls) writes the held-out MedPAIR label counts to `medpair_counts.csv`.

`extra_analyses.py` (local, no API calls) reports prompt reconstruction, missed removals and the one-type logistic transfer check (`transfer.csv`).
