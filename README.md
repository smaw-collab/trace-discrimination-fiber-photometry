# Trace-discrimination fiber photometry pipeline

Python code for preprocessing, statistics and plotting of fiber photometry recordings
(GCaMP / GRAB sensors, 405 nm isosbestic + 465 nm signal) collected during a
trace-discrimination fear conditioning paradigm: habituation, training and extinction
sessions in which a CS+ tone predicts a shock after a trace interval and a CS- tone does not.

## What's here

| File | Purpose |
| --- | --- |
| `analyzer.py` | Assembles the three analyzer classes: `PhotometryAnalyzer` (training), `ExtinctionAnalyzer`, `HabituationAnalyzer` |
| `preprocessing.py` | Loading, cleaning, TTL trimming, motion correction (OLS or robust IRLS regression of 465 nm on 405 nm), optional low-pass filtering, pre-tone baseline dF/F normalization, trial alignment |
| `stats.py` | Paired / independent CS+ vs CS- tests, per-phase comparisons, early vs late trials, pre/post stats, repeated-measures ANOVA helpers, sex comparisons |
| `plotting.py` | Session structure, raw channels, per-animal and group trial averages, peak and mean signal over trials, bar plots with significance annotations |
| `Phase components/` | Excel trial-schedule templates (`component`, `start`, `end` in seconds) for each session type |
| `example_analysis.ipynb` | Worked example of the full workflow for all three session types |

## Installation

Python 3.11 or newer.

```bash
git clone https://github.com/smaw-collab/trace-discrimination-fiber-photometry.git
cd trace-discrimination-fiber-photometry
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Input data

**Raw recordings.** One `.csv` per animal per session, all in one folder. The animal ID must
appear in the filename as `m` followed by digits (e.g. `m12_training.csv`). For the sex-comparison
methods, add `male` or `female` to the filename as well (e.g. `m12 female.csv`). The default
column mapping matches Doric exports:

| Column in CSV | Used as |
| --- | --- |
| `Time(s)` | `time` |
| `AIn-1 - Dem (AOut-1)` | `405nm` (isosbestic reference) |
| `AIn-1 - Dem (AOut-2)` | `465nm` (sensor signal) |
| `DI/O-1` | `ttl` (session-start / trial TTL) |

Pass your own names with `PhotometryAnalyzer(column_mapping={...})` if they differ.

**Trial schedule.** An Excel file with `component`, `start`, `end` columns describing the
session in seconds. Component names follow `tone-CS+-01`, `trace-CS+-01`, `shock-01`,
`iti-01`, `tone-CS--02`, ... Templates for each session type are in `Phase components/`.

## Quick start

```python
from analyzer import PhotometryAnalyzer

analyzer = PhotometryAnalyzer()
data = analyzer.process_and_plot(
    data_dir='path/to/training_csvs',
    schedule_file='Phase components/TD training phase components.xlsx',
    output_dir='output',            # optional
    exclude_animals=None,           # e.g. ['m3']
    fit_method='ols',               # or 'irls'
)

analyzer.compare_cs_plus_vs_minus_ttest(data, time_window=(0, 20), test_type='paired')
analyzer.analyze_cs_comparison_by_phase(data, phases=['Baseline', 'CS', 'Trace', 'shock', 'ITI'])
analyzer.plot_trial_averages_across_animals(data)
```

`process_and_plot` returns a long-format DataFrame with one row per sample per trial,
including `animal`, `trial`, `cs_type`, `time_trial` (seconds from CS onset) and the
normalized signal column (`465nm_dFF_baseline` by default). Every statistics and plotting
method takes this DataFrame as its first argument. See `example_analysis.ipynb` for the
extinction and habituation workflows.

## Processing steps

1. Load each CSV and standardize column names.
2. Interpolate short gaps and drop remaining NaNs.
3. Trim the recording to the TTL falling edges that mark the session.
4. Motion-correct: regress 465 nm on 405 nm (OLS, or Huber/Tukey IRLS) and take the residual dF/F.
5. Optionally low-pass filter the continuous trace (zero-phase Butterworth).
6. Cut trials from the schedule and normalize each to its pre-tone baseline.
7. Statistics and figures on the aligned trial data.

## Citation

If you use this code, please cite it. GitHub's "Cite this repository" button (from `CITATION.cff`)
gives APA and BibTeX entries, or use:

> Maw, S. (2026). *Trace-discrimination fiber photometry pipeline* (Version 1.0.0) [Computer software].
> https://github.com/smaw-collab/trace-discrimination-fiber-photometry

```bibtex
@software{maw2026tracedisc,
  author  = {Maw, Savannah},
  title   = {Trace-discrimination fiber photometry pipeline},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/smaw-collab/trace-discrimination-fiber-photometry}
}
```

## License

MIT. See `LICENSE`.
