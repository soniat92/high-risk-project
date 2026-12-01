"""Regenerate features, fit the four local filters, then evaluate the frozen cutoffs."""

import argparse
import ast
from collections import defaultdict
import json
from pathlib import Path
import re
import sys
import unicodedata

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import study
from study import choose_cutoff, read_cases, score_cases, split_sentences, stem_id
from study import training
from study.training import FEATURES, fit_xgboost, load_encoder, medpair_sentences

OUT = Path(__file__).resolve().parent
SEED = 27
BUDGET = 5


def grams(text):
    tokens = re.findall(r'\w+', unicodedata.normalize('NFKC', text).casefold())
    return set(zip(tokens, tokens[1:], tokens[2:]))


def overlap_index(texts):
    keys = set()
    sets = {}
    inverted = defaultdict(set)
    for qid, text in texts.items():
        keys.add(stem_id(text))
        sets[qid] = grams(text)
        for gram in sets[qid]:
            inverted[gram].add(qid)
    return keys, sets, inverted


def overlap(text, reference):
    keys, sets, inverted = reference
    if stem_id(text) in keys:
        return 'exact'
    query = grams(text)
    candidates = set().union(*(inverted.get(gram, ()) for gram in query))
    for key in candidates:
        other = sets[key]
        shared = len(query & other)
        if shared >= 10 and 2 * shared >= .80 * (len(query) + len(other)):
            return 'near'
    return ''


def medpair_inputs(cases):
    labeled = medpair_sentences()
    raw = pd.read_csv(study.DATA / 'raw' / 'Sentence_Label_Original_2k.csv',
                      dtype=str, keep_default_na=False).set_index('ID')
    clean = cases[cases.kind.eq('clean')].set_index('question_id')
    md_test = overlap_index(clean.loc[clean.split.ne('train'), 'text'].to_dict())
    md_all = overlap_index(clean.text.to_dict())
    records = []
    for qid, group in labeled.groupby('question_id'):
        context = [re.sub(r'^\s*\d+\.\s*', '', item).strip()
                   for item in ast.literal_eval(raw.at[qid, 'step1_sentences'])]
        query = group['query'].iloc[0]
        text = ' '.join([*context, query])
        label_by_position = group.set_index('position').irrelevant.to_dict()
        by_hash = defaultdict(list)
        for position, sentence in enumerate(context, 1):
            by_hash[stem_id(sentence)].append(label_by_position.get(position))
        labels = {}
        for index, sentence in enumerate(split_sentences(text)[:-1]):
            matches = by_hash[stem_id(sentence)]
            if len(matches) == 1 and matches[0] is not None:
                labels[index] = matches[0]
        records.append(dict(question_id=qid, split=group.split.iloc[0], text=text,
                            labels=labels))
    training_texts = {row['question_id']: row['text'] for row in records
                      if row['split'] == 'train' and not overlap(row['text'], md_test)}
    mp_train = overlap_index(training_texts)
    audit = []
    heldout = []
    for row in records:
        split, qid, text = row['split'], row['question_id'], row['text']
        md_overlap = overlap(text, md_test if split == 'train' else md_all)
        mp_overlap = overlap(text, mp_train) if split == 'test' else ''
        included = qid in training_texts if split == 'train' else (
            split == 'test' and not md_overlap and not mp_overlap
        )
        audit.append(dict(question_id=qid, split=split, meddistract_overlap=md_overlap,
                          medpair_train_overlap=mp_overlap, included=included,
                          aligned_candidates=len(row['labels'])))
        if split == 'test' and included:
            heldout.append(row)
    pd.DataFrame(audit).to_csv(OUT / 'medpair_overlap.csv', index=False)
    return training_texts, heldout


def prepare():
    cases = read_cases()
    expected = {('MedDistractQA', 'train'): 1023, ('MedDistractQA', 'calibration'): 100,
                ('MedDistractQA', 'test'): 150, ('MedQA-TD', 'test'): 150}
    assert cases.groupby(['dataset', 'split']).question_id.nunique().to_dict() == expected
    assert not cases.duplicated(['dataset', 'question_id', 'kind']).any()
    assert cases[cases.split.eq('test')].groupby('dataset').size().to_dict() == {
        'MedDistractQA': 450, 'MedQA-TD': 300}
    cases['case_id'] = cases.index
    mp_training, mp_cases = medpair_inputs(cases)
    candidate_rows = []
    texts = dict.fromkeys(cases.loc[cases.split.eq('train'), 'injection'])
    texts.pop('', None)
    for row in cases.itertuples(index=False):
        parts = split_sentences(row.text)
        texts.update(dict.fromkeys(parts))
        for index, sentence in enumerate(parts[:-1]):
            candidate_rows.append({
                'case_id': row.case_id, 'index': index, 'selected': sentence,
                'exact': bool(row.injection) and stem_id(sentence) == stem_id(row.injection),
            })
    for i, row in enumerate(mp_cases, start=len(cases)):
        row['case_id'] = i
        parts = split_sentences(row['text'])
        texts.update(dict.fromkeys(parts))
        for index, sentence in enumerate(parts[:-1]):
            candidate_rows.append({
                'case_id': i, 'index': index, 'selected': sentence,
                'medpair_label': row['labels'].get(index),
            })

    encoder = load_encoder()
    embeddings = encoder.encode(list(texts), batch_size=64, normalize_embeddings=True,
                                show_progress_bar=False)
    indices = {text: i for i, text in enumerate(texts)}
    rows = pd.DataFrame(candidate_rows)
    rows['embedding'] = rows.selected.map(indices)
    questions = dict(zip(cases.case_id, cases.text))
    questions.update({row['case_id']: row['text'] for row in mp_cases})
    for case_id, group in rows.groupby('case_id'):
        vectors = embeddings[group.embedding]
        query = embeddings[indices[split_sentences(questions[case_id])[-1]]]
        other = vectors.sum(axis=0) - vectors
        other /= np.maximum(np.linalg.norm(other, axis=1, keepdims=True), 1e-8)
        rows.loc[group.index, FEATURES] = np.column_stack([
            vectors @ query, np.sum(vectors * other, axis=1),
            group.selected.str.split().str.len(), group['index'] + 1,
        ])

    # Use the documented MedPAIR feature builder and retrain from its allowed rows.
    training.MEDPAIR_FEATURES = OUT / 'medpair_minilm.csv'
    training.prepare_medpair_features()
    medpair = training.medpair_features()
    medpair = medpair[medpair.question_id.isin(mp_training)]
    medpair.to_pickle(OUT / 'medpair_training.pkl')
    rows.to_pickle(OUT / 'candidates.pkl')
    cases.to_pickle(OUT / 'cases.pkl')
    pd.DataFrame(mp_cases).drop(columns=['labels']).to_pickle(OUT / 'medpair_test.pkl')
    np.save(OUT / 'embeddings.npy', embeddings)
    (OUT / 'embedding_index.json').write_text(json.dumps(indices, ensure_ascii=False))


def train_neural(embeddings, train_indices, labels, score_indices):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    model = nn.Sequential(nn.Linear(embeddings.shape[1], 128), nn.ReLU(),
                          nn.Dropout(.2), nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 1))
    x = torch.from_numpy(embeddings[train_indices])
    y = torch.from_numpy(labels.astype(np.float32))
    batches = DataLoader(TensorDataset(x, y), batch_size=128, shuffle=True)
    objective = nn.BCEWithLogitsLoss(pos_weight=(1 - y).sum() / y.sum())
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    for _ in range(12):
        for values, targets in batches:
            optimizer.zero_grad()
            loss = objective(model(values).squeeze(1), targets)
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.inference_mode():
        scores = model(torch.from_numpy(embeddings[score_indices])).squeeze(1).sigmoid()
    torch.save(model.state_dict(), OUT / 'neural.pt')
    return scores.numpy()


def fit_text():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    cases = pd.read_pickle(OUT / 'cases.pkl')
    rows = pd.read_pickle(OUT / 'candidates.pkl')
    train = cases[cases.split.eq('train')]
    positives = train.loc[train.kind.ne('clean'), 'injection'].tolist()
    negatives = rows.loc[rows.case_id.isin(train.loc[train.kind.eq('clean'), 'case_id']),
                         'selected'].tolist()
    sentences = positives + negatives
    labels = np.array([1] * len(positives) + [0] * len(negatives))
    logistic = make_pipeline(
        TfidfVectorizer(analyzer='char', ngram_range=(3, 5), min_df=2, sublinear_tf=True),
        LogisticRegression(class_weight='balanced', max_iter=500, random_state=SEED),
    )
    logistic.fit(sentences, labels)
    joblib.dump(logistic, OUT / 'logistic.joblib')
    rows['logistic'] = logistic.predict_proba(rows.selected)[:, 1]
    # Cross-check the vectorized logistic scores with the notebook helper.
    calibration = cases[cases.split.eq('calibration')]
    shared = score_cases(logistic, calibration)
    check = top_candidates(rows, calibration, 'logistic')
    np.testing.assert_allclose(shared.score, check.score)
    assert shared.selected.tolist() == check.selected.tolist()
    idx = json.loads((OUT / 'embedding_index.json').read_text())
    rows['neural'] = train_neural(np.load(OUT / 'embeddings.npy'),
                                  [idx[sentence] for sentence in sentences],
                                  labels, rows.embedding.to_numpy())
    rows.to_pickle(OUT / 'text_scores.pkl')


def fit_xgb():
    cases = pd.read_pickle(OUT / 'cases.pkl')
    rows = pd.read_pickle(OUT / 'text_scores.pkl')
    medpair = pd.read_pickle(OUT / 'medpair_training.pkl')
    train = cases[cases.split.eq('train')]
    clean = rows[rows.case_id.isin(train.loc[train.kind.eq('clean'), 'case_id'])]
    distracted = rows[rows.case_id.isin(train.loc[train.kind.ne('clean'), 'case_id'])]
    # Compute the hypothetical injection feature from its actual textual span, even
    # when the evaluation splitter cannot return the entire injection as a candidate.
    indices = json.loads((OUT / 'embedding_index.json').read_text())
    embeddings = np.load(OUT / 'embeddings.npy')
    positive = []
    for row in train.loc[train.kind.ne('clean')].itertuples(index=False):
        match = distracted[(distracted.case_id == row.case_id) & distracted.exact.eq(True)]
        if len(match) == 1:
            positive.append(match[FEATURES].iloc[0].tolist())
            continue
        before, injection, after = row.text.partition(row.injection)
        assert injection
        # Replace the whole injection with one sentence to recover the other candidates.
        sentinel = 'Placeholdersentence'
        collapsed = split_sentences(f'{before}{sentinel}.{after}')
        position = next(i for i, part in enumerate(collapsed) if sentinel in part)
        # Use the normalized sum of clean context candidates for these boundary cases.
        clean_text = train.loc[(train.question_id == row.question_id) & train.kind.eq('clean'),
                               'text'].iat[0]
        parts = split_sentences(clean_text)
        vector = embeddings[indices[row.injection]]
        other = embeddings[[indices[part] for part in parts[:-1]]].sum(axis=0)
        other /= max(np.linalg.norm(other), 1e-8)
        positive.append([vector @ embeddings[indices[parts[-1]]], vector @ other,
                         len(row.injection.split()), position + 1])
    feature_rows = pd.concat([clean[FEATURES], pd.DataFrame(positive, columns=FEATURES)],
                             ignore_index=True)
    y = pd.Series([0] * len(clean) + [1] * len(positive))
    datasets = {'xgb_meddistract': (feature_rows, y),
                'xgb_medpair': (medpair[FEATURES], medpair.irrelevant)}
    for method, (features, labels) in datasets.items():
        model = fit_xgboost(features, labels)
        model.save_model(OUT / f'{method}.ubj')
        rows[method] = model.predict_proba(rows[FEATURES])[:, 1]
    settings = {
        'seed': SEED, 'clean_budget': BUDGET, 'distracted_precision_minimum': .95,
        'encoder': training.ENCODER, 'encoder_revision': training.ENCODER_REVISION,
        'training_rows': {
            'MedDistractQA': {'positive': len(positive), 'negative': len(clean)},
            'MedPAIR': {'positive': int(medpair.irrelevant.sum()),
                        'negative': int(medpair.irrelevant.eq(0).sum())},
        },
        'xgb_positive_boundary_fallbacks': len(positive) - distracted.exact.eq(True).groupby(
            distracted.case_id).sum().eq(1).sum().item(),
    }
    (OUT / 'settings.json').write_text(json.dumps(settings, indent=2) + '\n')
    rows.to_pickle(OUT / 'all_scores.pkl')


def top_candidates(rows, cases, method):
    available = rows[rows.case_id.isin(cases.case_id)]
    best = available.loc[available.groupby('case_id')[method].idxmax()]
    columns = ['case_id', 'index', 'selected', method, 'exact', 'medpair_label']
    result = cases.merge(best[columns], on='case_id', how='left')
    result = result.rename(columns={method: 'score'})
    result['exact'] = result.exact.eq(True)
    result['selected'] = result.selected.fillna('')
    result['score'] = result.score.fillna(0)
    return result


def predict():
    cases = pd.read_pickle(OUT / 'cases.pkl')
    rows = pd.read_pickle(OUT / 'all_scores.pkl')
    calibration = cases[cases.split.eq('calibration')]
    test = cases[cases.split.eq('test')]
    medpair = pd.read_pickle(OUT / 'medpair_test.pkl')
    methods = ['logistic', 'neural', 'xgb_meddistract', 'xgb_medpair']
    cutoffs = {}
    cal_predictions = []
    for method in methods:
        scores = top_candidates(rows, calibration, method)
        cutoff = choose_cutoff(scores, BUDGET)
        cutoffs[method] = None if cutoff is None else float(cutoff)
        cal_predictions.append(scores.assign(method=method))
    (OUT / 'cutoffs.json').write_text(json.dumps(cutoffs, indent=2) + '\n')
    pd.concat(cal_predictions).to_csv(OUT / 'calibration.csv', index=False)
    test_predictions, medpair_predictions = [], []
    for method, cutoff in cutoffs.items():
        for frame, predictions in [(test, test_predictions), (medpair, medpair_predictions)]:
            scored = top_candidates(rows, frame, method)
            edited = scored['index'].notna() & scored.score.ge(np.inf if cutoff is None else cutoff)
            predictions.append(scored.assign(method=method, edited=edited))
    shared = pd.concat(test_predictions)
    shared['exact_removed'] = shared.edited & shared.exact
    shared['other_removed'] = shared.edited & ~shared.exact & shared.kind.ne('clean')
    shared['clean_edited'] = shared.edited & shared.kind.eq('clean')
    shared.drop(columns=['medpair_label']).to_csv(OUT / 'filter_predictions.csv', index=False)
    summary = shared.groupby(['method', 'dataset', 'kind'], as_index=False).agg(
        cases=('case_id', 'size'), exact_removed=('exact_removed', 'sum'),
        other_removed=('other_removed', 'sum'), clean_edited=('clean_edited', 'sum'),
    )
    summary.to_csv(OUT / 'filter_summary.csv', index=False)
    predicted = pd.concat(medpair_predictions)
    predicted['irrelevant_removed'] = predicted.edited & predicted.medpair_label.eq(1)
    predicted['relevant_removed'] = predicted.edited & predicted.medpair_label.eq(0)
    predicted['unlabeled_removed'] = predicted.edited & predicted.medpair_label.isna()
    predicted.to_csv(OUT / 'medpair_predictions.csv', index=False)
    predicted.groupby('method').agg(
        questions=('case_id', 'size'), irrelevant_removed=('irrelevant_removed', 'sum'),
        relevant_removed=('relevant_removed', 'sum'), unlabeled_removed=('unlabeled_removed', 'sum'),
    ).to_csv(OUT / 'medpair_summary.csv')
    print(summary.to_string(index=False))


if __name__ == '__main__':
    steps = {'prepare': prepare, 'train-text': fit_text, 'train-xgb': fit_xgb, 'predict': predict}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=steps)
    steps[parser.parse_args().stage]()
