"""Shared training data and calibration for the additional filters."""

import ast
import json
import re
import subprocess
import sys

import numpy as np
import pandas as pd

from study import DATA, KINDS, ROOT, download, stem_id

ARCHIVE = DATA / 'original_comparison'
ENCODER = 'sentence-transformers/all-MiniLM-L6-v2'
ENCODER_REVISION = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
MEDPAIR_REVISION = '7aa49d0c4729aa173c3e71a2f442654913f4d21f'
MEDDISTRACT_REVISION = '4e57408a3a1113a350674088cdcd34c770d81a25'
FEATURES = ['query_similarity', 'case_similarity', 'sentence_words', 'position']
MEDPAIR_FEATURES = DATA / 'prepared' / 'medpair_minilm.csv'
QUERY_START = re.compile(
    r'\b(?:Which of the following|What (?:is|changes|should|ribosome)|'
    r'To comprehensively treat|The patient[’\']s disorder is caused)\b',
    flags=re.IGNORECASE,
)
BOUNDARY = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')


def load_encoder():
    from sentence_transformers import SentenceTransformer
    import torch

    torch.set_num_threads(4)
    return SentenceTransformer(ENCODER, revision=ENCODER_REVISION, device='cpu')


def medpair_sentences():
    filenames = ('Sentence_Label_Original_2k.csv', 'Raw_Physician_Labels.csv')
    for filename in filenames:
        download('YuexingHao/MedPAIR', MEDPAIR_REVISION, filename, DATA / 'raw' / filename)
    questions, votes = [
        pd.read_csv(DATA / 'raw' / filename, dtype=str, keep_default_na=False)
        for filename in filenames
    ]
    questions = questions.loc[questions.ID.ne('') & questions.step1_excerpts.ne('')]
    questions = questions.set_index('ID')
    if not questions.index.is_unique:
        raise ValueError('Duplicate MedPAIR question IDs')
    votes = votes.loc[votes['Labeling state'].eq('Labeled') & votes.Origin.isin(questions.index)]
    answers = votes.Origin.map(questions.answer)
    votes = votes.loc[votes.q1.str.strip().str.upper().eq(answers.str.strip().str.upper())]
    if votes.duplicated(['Origin', 'User ID ']).any():
        raise ValueError('Duplicate physician votes')

    labels = {'high relevance': 1, 'low relevance': 1, 'not relevant': 0}
    rows = []
    for qid, group in votes.groupby('Origin'):
        question = questions.loc[qid]
        sentences = ast.literal_eval(question.step1_sentences)
        if len(sentences) != int(question.sentence_number) or len(sentences) > 21:
            continue
        if any(s.strip() != question[f'sentence_{i}'].strip() for i, s in enumerate(sentences, 1)):
            continue
        query = re.split(r'(?m)^\s*A\.\s+', question.question_options, maxsplit=1)[0].strip()
        for position, sentence in enumerate(sentences, 1):
            valid = group[f'q{position + 1}'].str.strip().str.lower().map(labels).dropna()
            if len(valid) < 2 or valid.mean() == .5:
                continue
            sentence = re.sub(r'^\s*\d+\.\s*', '', sentence).strip()
            rows.append((qid, position, sentence, query, int(valid.mean() < .5)))

    frame = pd.DataFrame(rows, columns=['question_id', 'position', 'sentence', 'query', 'irrelevant'])
    ids = np.random.default_rng(27).permutation(sorted(frame.question_id.unique()))
    extra = np.random.default_rng(20261127).permutation(sorted(ids[500:]))[:300]
    splits = dict.fromkeys(ids, 'test')
    splits.update(dict.fromkeys(ids[400:500], 'calibration'))
    splits.update(dict.fromkeys([*ids[:400], *extra], 'train'))
    frame['split'] = frame.question_id.map(splits)
    return frame


def medpair_features():
    if not MEDPAIR_FEATURES.is_file():
        # Separate PyTorch and XGBoost OpenMP runtimes on macOS.
        subprocess.run([sys.executable, '-m', 'study.training'], cwd=ROOT, check=True)
    return pd.read_csv(MEDPAIR_FEATURES)


def prepare_medpair_features():
    data = medpair_sentences()
    texts = pd.unique(data[['sentence', 'query']].to_numpy().ravel())
    vectors = load_encoder().encode(texts.tolist(), batch_size=64, normalize_embeddings=True)
    index = {text: i for i, text in enumerate(texts)}
    sentence = vectors[[index[text] for text in data.sentence]]
    query = vectors[[index[text] for text in data['query']]]
    other = pd.DataFrame(sentence).groupby(data.question_id).transform('sum').to_numpy() - sentence
    other /= np.maximum(np.linalg.norm(other, axis=1, keepdims=True), 1e-8)
    features = data[['question_id', 'position', 'split', 'irrelevant']].assign(
        query_similarity=np.sum(sentence * query, axis=1),
        case_similarity=np.sum(sentence * other, axis=1),
        sentence_words=data.sentence.str.split().str.len(),
    )
    MEDPAIR_FEATURES.parent.mkdir(parents=True, exist_ok=True)
    temporary = MEDPAIR_FEATURES.with_suffix('.part')
    features.to_csv(temporary, index=False)
    temporary.replace(MEDPAIR_FEATURES)


def fit_xgboost(features, labels):
    from xgboost import XGBClassifier

    model = XGBClassifier(
        n_estimators=100, max_depth=3, random_state=27, n_jobs=4,
        scale_pos_weight=float(labels.eq(0).sum() / labels.eq(1).sum()),
    )
    return model.fit(features, labels)


def xgboost_cutoffs(scores, labels):
    from sklearn.metrics import precision_recall_curve

    precision, recall, cutoffs = precision_recall_curve(labels, scores)
    eligible = np.flatnonzero((precision[:-1] >= .5) & (recall[:-1] > 0))
    strict = float(cutoffs[eligible[np.argmax(recall[eligible])]]) if len(eligible) else 1.000001
    relevant = np.sort(scores[labels.to_numpy() == 0])
    allowed = int(.05 * len(relevant))
    guarded = float(np.nextafter(relevant[-(allowed + 1)], np.float32(np.inf)))
    return {'precision_50': strict, 'retain_95': guarded}


def score_xgboost(scores, labels, cutoffs):
    from sklearn.metrics import average_precision_score

    rows = []
    for rule, cutoff in cutoffs.items():
        remove = scores >= cutoff
        caught = int((remove & labels.eq(1)).sum())
        removed = int(remove.sum())
        rows.append(dict(
            rule=rule, threshold=cutoff, average_precision=average_precision_score(labels, scores),
            irrelevant_caught=caught, irrelevant_total=int(labels.sum()),
            relevant_removed=removed-caught, relevant_total=int(labels.eq(0).sum()),
            precision=caught / removed if removed else None,
        ))
    return pd.DataFrame(rows)


def neural_cases():
    split = pd.read_csv(ARCHIVE / 'neural_splits.csv', dtype={'question_id': str})
    for kind in KINDS:
        filename = f'MedDistractQA_{kind.title()}.json'
        path = DATA / 'raw' / filename
        download('KrithikV/MedDistractQA', MEDDISTRACT_REVISION, filename, path)
        variant = {}
        for row in json.loads(path.read_text()):
            injection = row['distracting_sentence']
            clean = ' '.join(row['question'].replace(injection, '', 1).split())
            variant[stem_id(clean)] = (clean, row['question'], injection)
        matched = [variant[qid] for qid in split.question_id]
        split[[f'{kind}_{field}' for field in ('clean', 'text', 'injection')]] = pd.DataFrame(matched)
    return split.rename(columns={'bystander_clean': 'clean'}).drop(columns='nonliteral_clean')


def neural_segments(text, keep_final=False):
    queries = list(QUERY_START.finditer(text))
    context = text[:queries[-1].start()].strip() if queries else text
    segments = BOUNDARY.split(context)
    if not queries and not keep_final:
        segments = segments[:-1]
    return [s for s in segments if s]


if __name__ == '__main__':
    prepare_medpair_features()
