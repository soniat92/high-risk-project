"""Prompt reconstruction, missed removals, and one-type transfer. Local only, no API calls."""
from pathlib import Path
import sys

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[1]))
from study import (KINDS, choose_cutoff, read_cases, remove_candidate, score_cases,
                   split_sentences, stem_id)

cases = read_cases()
local = pd.read_csv(OUT / 'filter_predictions.csv')
test = cases[cases.split.eq('test')]
clean_text = test[test.kind.eq('clean')].set_index('question_id').text.to_dict()

print('== prompt reconstruction and misses')
for method in ['logistic', 'neural']:
    for dataset in ['MedDistractQA', 'MedQA-TD']:
        rows = local[(local.method == method) & (local.dataset == dataset) & local.kind.ne('clean')]
        same = sum(r.edited and ' '.join(remove_candidate(r.text, int(r.index_)).split())
                   == ' '.join(clean_text[r.question_id].split())
                   for r in rows.rename(columns={'index': 'index_'}).itertuples())
        identical = sum(r.edited and remove_candidate(r.text, int(r.index_))
                        == clean_text[r.question_id]
                        for r in rows.rename(columns={'index': 'index_'}).itertuples())
        missed = rows[~rows.exact_removed]
        selectable = missed.apply(lambda r: any(stem_id(p) == stem_id(r.injection)
                                  for p in split_sentences(r.text)[:-1]), axis=1)
        below = (missed.exact & ~missed.edited).sum()
        print(method, dataset, 'same', same, 'identical', identical, 'missed', len(missed),
              'first_below_cutoff', below, 'ranked_lower', (selectable & ~missed.exact).sum(),
              'not_selectable', (~selectable).sum())

answers = pd.read_csv(OUT / 'answer_predictions.csv')
a = answers[answers.method.eq('logistic') & answers.kind.ne('clean')]
a = a.merge(local[local.method.eq('logistic')][['question_id', 'dataset', 'kind', 'exact_removed']])
a['gain'] = a.correct.astype(int) - a.baseline_correct.astype(int)
print(a.groupby(['dataset', 'exact_removed']).gain.agg(['size', 'sum']))

print('== one-type transfer')
train = cases[cases.split.eq('train')]
negatives = [s for t in train[train.kind.eq('clean')].text for s in split_sentences(t)[:-1]]
calibration = cases[cases.split.eq('calibration')]
results = []
for source in KINDS:
    positives = train[train.kind.eq(source)].injection.tolist()
    model = make_pipeline(
        TfidfVectorizer(analyzer='char', ngram_range=(3, 5), min_df=2, sublinear_tf=True),
        LogisticRegression(class_weight='balanced', max_iter=500, random_state=27))
    model.fit(positives + negatives, [1] * len(positives) + [0] * len(negatives))
    cutoff = choose_cutoff(score_cases(model, calibration[calibration.kind.isin(['clean', source])]), 5)
    scored = score_cases(model, test[test.dataset.eq('MedDistractQA')])
    edited = scored['index'].notna() & scored.score.ge(float('inf') if cutoff is None else cutoff)
    for kind, group in scored.groupby('kind'):
        e = edited[group.index]
        results.append(dict(trained_on=source, tested_on=kind, cutoff=cutoff, inputs=len(group),
                            ranked_first=int(group.exact.sum()),
                            exact_removed=int((e & group.exact).sum()),
                            other_edits=int((e & ~group.exact).sum())))
frame = pd.DataFrame(results)
frame.to_csv(OUT / 'transfer.csv', index=False)
print(frame.to_string(index=False))
