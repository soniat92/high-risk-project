# Filtering Distractions in Medical Exam Questions

Can a filter remove an inserted sentence without deleting evidence from the original question?

## Run without an API key

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/). On macOS, also run `brew install libomp`.
2. From the repo root, run `uv sync --locked --group training --python 3.11`.
3. Run `uv run --locked --group training jupyter lab` and open `notebooks/distraction_filtering.ipynb`. Run it top to bottom.

The first run downloads the pinned public datasets and the sentence encoder, so it needs internet. The notebook trains the local filters and reads the saved GPT and MedGemma outputs, so it makes no paid calls. XGBoost counts are sensitive to tiny numerical differences and can differ on another computer.

## Files

- `notebooks/distraction_filtering.ipynb`: data preparation, local filters and results.
- `notebooks/medgemma_colab.ipynb`: the MedGemma filter, run on a Colab GPU.
- `study/`: shared helper code.
- `experiments/results/`: saved model outputs and the scripts that produced them (see its README).
- `paper/report.pdf`: the report. `paper/report.tex` is its source.
- `presentation/slides.pptx`: the slides.

Recording label: Thomas, S.
# ai_high_risk_project
# high-risk-project
