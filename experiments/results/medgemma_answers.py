"""Answer the MedGemma-filtered MedDistractQA test questions (filter edits come from a Colab run)."""
import sys
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path[:0] = [str(OUT.parents[1]), str(OUT)]
import study
from study import ANSWER_INSTRUCTION, ANSWER_MODEL, cached_choice, read_cases, run_jobs
from answer import KEYS, choices_text, paired_intervals
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(study.ROOT / '.env')
study.RESULTS = OUT
cases = read_cases().query("split == 'test' and dataset == 'MedDistractQA'")
edits = pd.read_json(OUT / 'medgemma_results/holdout_edits_458110678a.jsonl', lines=True)
frame = cases.merge(edits, on=['question_id', 'kind'], validate='one_to_one')
assert len(frame) == 450
prompts = [f'{r.filtered}\n\n{choices_text(r.choices)}' for r in frame.itertuples()]
with OpenAI(timeout=45, max_retries=2) as client:
    jobs = list(dict.fromkeys(prompts))
    answers = dict(zip(jobs, run_jobs(lambda p: cached_choice(
        client, ANSWER_MODEL, ANSWER_INSTRUCTION, p, list('ABCD'), 'answer'), jobs)))
frame['prediction'] = [answers[p] for p in prompts]
frame['correct'] = frame.prediction.eq(frame.answer)
base = pd.read_csv(OUT / 'answer_predictions.csv').query(
    "method == 'unfiltered' and dataset == 'MedDistractQA'")
base = base[[*KEYS, 'prediction', 'correct']].rename(
    columns={'prediction': 'baseline', 'correct': 'baseline_correct'})
frame = frame.merge(base, on=KEYS, validate='one_to_one')
frame['changed'] = frame.prediction.ne(frame.baseline)
frame['method'] = 'medgemma'
frame[[*KEYS, 'method', 'edited', 'exact_removal', 'other_deletion', 'invalid', 'prediction',
       'correct', 'baseline', 'baseline_correct', 'changed']].to_csv(
    OUT / 'medgemma_results/answer_predictions.csv', index=False)
summary = frame.groupby('kind')[['exact_removal', 'other_deletion', 'edited', 'correct',
                                 'baseline_correct', 'changed']].sum()
summary.to_csv(OUT / 'medgemma_results/answer_summary.csv')
print(summary.to_string())
distracted = frame[frame.kind.ne('clean')]
print(paired_intervals(frame).to_string(index=False))
print('wrong->right', (distracted.correct & ~distracted.baseline_correct).sum(),
      'right->wrong', (~distracted.correct & distracted.baseline_correct).sum())
