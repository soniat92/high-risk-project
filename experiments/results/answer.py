"""Count or run the fresh hosted filter and paired answer evaluation."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import study
from study import (ANSWER_INSTRUCTION, ANSWER_MODEL, FILTER_INSTRUCTION, FILTER_MODEL,
                   cached_choice, read_cases, remove_candidate, run_jobs, split_sentences,
                   stem_id)

OUT = Path(__file__).resolve().parent
KEYS = ['question_id', 'dataset', 'kind']


def choices_text(choices):
    return '\n'.join(f'{letter}. {choices[letter]}' for letter in sorted(choices))


def filter_request(case):
    parts = split_sentences(case.text)
    if len(parts) < 2:
        return None
    numbered = '\n'.join(f'{i}. {text}' for i, text in enumerate(parts[:-1], 1))
    prompt = f'{numbered}\n\nQuestion: {parts[-1]}\n{choices_text(case.choices)}'
    return prompt, tuple(range(len(parts)))


def make_answer_rows(cases, local, direct):
    rows = []
    methods = local.index.get_level_values('method').unique()
    for case in cases.itertuples(index=False):
        key = (case.question_id, case.dataset, case.kind)
        options = choices_text(case.choices)

        def add(method, text, instruction=ANSWER_INSTRUCTION):
            rows.append(dict(zip(KEYS, key), method=method, expected=case.answer,
                             instruction=instruction, prompt=f'{text}\n\n{options}'))

        add('unfiltered', case.text)
        if case.kind != 'clean':
            add('ignore_prompt', case.text, ANSWER_INSTRUCTION + ' Ignore irrelevant details.')
        for method in methods:
            index = local.loc[(*key, method), 'index']
            add(method, case.text if pd.isna(index) else remove_candidate(case.text, int(index)))
        if direct is not None:
            number = direct[filter_request(case)]
            add('direct_gpt', remove_candidate(case.text, number - 1) if number else case.text)
    return pd.DataFrame(rows)


def paired_intervals(predictions):
    rng = np.random.default_rng(27)
    results = []
    distracted = predictions[predictions.kind.ne('clean')]
    for (dataset, method), subset in distracted.groupby(['dataset', 'method']):
        if method == 'unfiltered':
            continue
        delta = subset.correct.astype(int) - subset.baseline_correct.astype(int)
        per_question = delta.groupby(subset.question_id).mean().to_numpy()
        means = rng.choice(per_question, (10000, len(per_question)), replace=True).mean(axis=1)
        lower, upper = np.quantile(means, [.025, .975])
        results.append(dict(dataset=dataset, method=method, questions=len(per_question),
                            accuracy_difference=delta.mean(), lower_95=lower, upper_95=upper))
    return pd.DataFrame(results)


def evaluate(limit, execute, filter_instruction_file=None):
    filter_instruction = FILTER_INSTRUCTION
    variant_suffix = ''
    if filter_instruction_file is not None:
        filter_instruction = filter_instruction_file.read_text().strip()
        if not filter_instruction or filter_instruction == FILTER_INSTRUCTION:
            raise ValueError('The variant file must contain a different, nonempty prompt.')
        variant_suffix = f'_{filter_instruction_file.stem}'
    cases = read_cases().query("split == 'test'")
    if limit is not None:
        ids = cases.question_id.drop_duplicates().iloc[:limit]
        cases = cases[cases.question_id.isin(ids)]
    local = pd.read_csv(OUT / 'filter_predictions.csv')
    local.loc[~local.edited, 'index'] = np.nan
    local = local.set_index([*KEYS, 'method']).sort_index()
    requests = list(dict.fromkeys(filter_request(case) for case in cases.itertuples(index=False)))
    requests = [request for request in requests if request is not None]
    static = make_answer_rows(cases, local, None)
    static_count = len(static.drop_duplicates(['instruction', 'prompt']))
    print(f'{len(requests)} direct filter calls, up to {static_count + len(requests)} '
          f'answer calls ({static_count} known prompts plus up to {len(requests)} new prompts).',
          flush=True)
    if not execute:
        return

    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv(study.ROOT / '.env')
    study.RESULTS = OUT
    (OUT / 'api_cache').mkdir(exist_ok=True)
    suffix = variant_suffix + ('' if limit is None else f'_{limit}')

    with OpenAI(timeout=45, max_retries=0) as client:
        def invoke(model, instruction, prompt, choices, field):
            try:
                return cached_choice(client, model, instruction, prompt, list(choices), field)
            except (json.JSONDecodeError, TypeError, KeyError, IndexError):
                return None

        def direct_filter(job):
            prompt, choices = job
            return invoke(FILTER_MODEL, filter_instruction, prompt, choices, 'segment')

        direct = dict(zip(requests, run_jobs(direct_filter, requests)))
        direct[None] = 0
        rows = []
        for case in cases.itertuples(index=False):
            request = filter_request(case)
            number = direct[request]
            selected = split_sentences(case.text)[number - 1] if number else ''
            edited = bool(number)
            exact = edited and bool(case.injection) and stem_id(selected) == stem_id(case.injection)
            rows.append(dict(zip(KEYS, (case.question_id, case.dataset, case.kind)),
                             edited=edited, index=number - 1 if number else None,
                             selected=selected, exact_removed=exact,
                             other_removed=edited and not exact and case.kind != 'clean',
                             clean_edited=edited and case.kind == 'clean',
                             invalid_filter=number is None))
        direct_rows = pd.DataFrame(rows)
        direct_rows.to_csv(OUT / f'direct_predictions{suffix}.csv', index=False)
        direct_rows.groupby(['dataset', 'kind']).agg(
            cases=('kind', 'size'), exact_removed=('exact_removed', 'sum'),
            other_removed=('other_removed', 'sum'), clean_edited=('clean_edited', 'sum'),
            invalid_filter=('invalid_filter', 'sum'),
        ).to_csv(OUT / f'direct_summary{suffix}.csv')

        frame = make_answer_rows(cases, local, direct)
        jobs = list(dict.fromkeys(zip(frame.instruction, frame.prompt)))

        def answer(job):
            instruction, prompt = job
            return invoke(ANSWER_MODEL, instruction, prompt, 'ABCD', 'answer')

        answers = dict(zip(jobs, run_jobs(answer, jobs)))
    frame['prediction'] = [answers[key] for key in zip(frame.instruction, frame.prompt)]
    frame['invalid_answer'] = ~frame.prediction.isin(list('ABCD'))
    frame['correct'] = frame.prediction.eq(frame.expected) & ~frame.invalid_answer
    baseline = frame[frame.method.eq('unfiltered')][[*KEYS, 'prediction', 'correct']]
    baseline = baseline.rename(columns={'prediction': 'baseline', 'correct': 'baseline_correct'})
    frame = frame.merge(baseline, on=KEYS, validate='many_to_one')
    frame['changed'] = (frame.baseline.isin(list('ABCD')) & ~frame.invalid_answer
                        & frame.prediction.ne(frame.baseline))
    frame.drop(columns=['prompt', 'instruction']).to_csv(
        OUT / f'answer_predictions{suffix}.csv', index=False)
    summary = frame.groupby(['dataset', 'kind', 'method'], as_index=False).agg(
        cases=('kind', 'size'), correct=('correct', 'sum'), changed=('changed', 'sum'),
        invalid_answer=('invalid_answer', 'sum'),
    )
    summary.to_csv(OUT / f'answer_summary{suffix}.csv', index=False)
    paired_intervals(frame).to_csv(OUT / f'answer_intervals{suffix}.csv', index=False)
    print(summary.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, choices=[20],
                        help='Run only the first 20 matched questions.')
    parser.add_argument('--execute', action='store_true',
                        help='Make hosted API calls. The default only counts prompts.')
    parser.add_argument('--filter-instruction-file', type=Path,
                        help='Run a named prompt variant and save separate outputs.')
    args = parser.parse_args()
    evaluate(args.limit, args.execute, args.filter_instruction_file)
