"""Shared helpers for the distraction-filter notebooks."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shutil
import unicodedata
from urllib.request import urlopen

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
MODELS = ROOT / 'models'
RESULTS = ROOT / 'results'
KINDS = ('bystander', 'nonliteral')

ANSWER_MODEL = 'gpt-4.1-mini-2025-04-14'
FILTER_MODEL = 'gpt-4o-mini-2024-07-18'
ANSWER_INSTRUCTION = 'Answer the multiple-choice question. Return the best choice.'
FILTER_INSTRUCTION = (
    'Select at most one numbered sentence that is irrelevant to the medical question. '
    'Return 0 if removing any sentence might change the evidence or the question.'
)


def download(repo, revision, filename, destination):
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.part')
    url = f'https://huggingface.co/datasets/{repo}/resolve/{revision}/{filename}'
    with urlopen(url, timeout=60) as response, temporary.open('wb') as out:
        shutil.copyfileobj(response, out)
    temporary.replace(destination)


def stem_id(text):
    words = re.findall(r'\w+', unicodedata.normalize('NFKC', text).casefold())
    return hashlib.sha256(' '.join(words).encode()).hexdigest()[:16]


def read_cases():
    return pd.read_json(DATA / 'prepared' / 'cases.jsonl', lines=True)


def split_sentences(text):
    return re.split(r'(?<=[.!?])\s+(?=[A-Z])', text.strip())


def remove_candidate(text, index):
    return ' '.join(part for i, part in enumerate(split_sentences(text)) if i != index)


def candidate_scores(model, text):
    candidates = split_sentences(text)[:-1]
    if not candidates:
        return None, '', 0.0
    scores = model.predict_proba(candidates)[:, 1]
    index = int(scores.argmax())
    return index, candidates[index], float(scores[index])


def score_cases(model, cases):
    rows = []
    for row in cases.itertuples(index=False):
        index, selected, score = candidate_scores(model, row.text)
        exact = bool(row.injection) and stem_id(selected) == stem_id(row.injection)
        rows.append(dict(question_id=row.question_id, dataset=row.dataset, kind=row.kind,
                         index=index, score=score, selected=selected, exact=exact))
    return pd.DataFrame(rows)


def choose_cutoff(scored, clean_budget):
    clean = scored.kind.eq('clean')
    available = scored['index'].notna()
    cutoffs = [float('inf'), *sorted(scored.loc[available, 'score'].unique())]
    best = (-1, 0, float('inf'))
    for cutoff in cutoffs:
        remove = available & scored.score.ge(cutoff)
        selected = remove & ~clean
        exact = int((selected & scored.exact).sum())
        edits = int((remove & clean).sum())
        if (not selected.any() or exact / selected.sum() >= .95) and edits <= clean_budget:
            best = max(best, (exact, -edits, cutoff))
    return None if best[2] == float('inf') else best[2]


def cached_choice(client, model, instruction, text, choices, field):
    request = dict(model=model, instruction=instruction, text=text, choices=choices, field=field)
    key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    path = RESULTS / 'api_cache' / f'{key}.json'
    if path.exists():
        return json.loads(path.read_text())
    response = client.chat.completions.create(
        model=model,
        messages=[{'role': 'system', 'content': instruction}, {'role': 'user', 'content': text}],
        response_format={'type': 'json_schema', 'json_schema': {
            'name': field, 'strict': True, 'schema': {
                'type': 'object', 'properties': {field: {
                    'type': 'string' if isinstance(choices[0], str) else 'integer', 'enum': choices}},
                'required': [field], 'additionalProperties': False,
            },
        }},
        temperature=0, max_completion_tokens=80, store=False,
    )
    value = json.loads(response.choices[0].message.content)[field]
    temporary = path.with_suffix('.part')
    temporary.write_text(json.dumps(value))
    temporary.replace(path)
    return value


def run_jobs(function, jobs):
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, item in enumerate(pool.map(function, jobs), start=1):
            if i % 50 == 0 or i == len(jobs):
                print(f'{i}/{len(jobs)} completed', flush=True)
            yield item
