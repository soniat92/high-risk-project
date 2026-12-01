"""Count the held-out MedPAIR labels quoted in the report. Local only, no API calls."""
from pathlib import Path
import sys

import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[1]))
from study.training import medpair_sentences

heldout = pd.read_pickle(OUT / 'medpair_test.pkl')
candidates = pd.read_pickle(OUT / 'candidates.pkl')
labels = medpair_sentences()

labeled = labels[labels.question_id.isin(heldout.question_id) & labels.irrelevant.eq(1)]
mapped = candidates[candidates.case_id.isin(heldout.case_id) & candidates.medpair_label.eq(1)]
audit = pd.read_csv(OUT / 'medpair_overlap.csv')
included = audit[audit.included]

counts = pd.Series({
    'heldout_questions': len(heldout),
    'not_relevant_sentences': len(labeled),
    'questions_with_not_relevant': labeled.question_id.nunique(),
    'not_relevant_selectable_sentences': len(mapped),
    'questions_with_selectable_not_relevant': mapped.case_id.nunique(),
    'medpair_training_questions': int(included.split.eq('train').sum()),
}, name='count')
counts.rename_axis('measure').to_csv(OUT / 'medpair_counts.csv')
print(counts.to_string())
