# Project 2 — Classifier visualisation (Iris)

Reproducible code for Tasks #1–#4. Every figure is drawn by Matplotlib from two
supplied scikit-learn models; nothing is hand-drawn and no result is hard-coded.

- `main.py` — supplied pipeline: data, split, scaling, model fitting, job loop.
- `tasks.py` — the five plotting functions that produce the figures.
- `outputs/` — seven PNG files at 160 dpi, ready to be placed in the report.

## Requirements

- Python 3.10 or newer (tested on 3.13.14, Windows 11)
- `numpy`, `matplotlib`, `scikit-learn`, `Pillow` — version ranges in `requirements.txt`

## Reproduce

```bash
python -m pip install -r requirements.txt
python main.py                 # writes 7 PNG files into outputs/
python main.py --completed     # same, but exits with code 1 if a task is unfinished
```

`--completed` is the check used for marking: it prints `Unfinished plotting
calls: 0` and returns exit code 0 when every required figure has been produced.

On Windows there are also `run.bat` (normal run) and `run_check.bat` (the
`--completed` run); both keep the console open so errors stay readable. **They
point at an absolute interpreter path** — on another machine, edit the
`set PY=...` line to your own `python.exe`.

## Outputs

| File | Task | What the figure shows |
| --- | --- | --- |
| `logistic_regions.png` | #1 | Predicted class regions and measured species, logistic regression |
| `forest_regions.png` | #1 | Same, random forest |
| `logistic_probabilities.png` | #1 | Three probability panels on a shared 0–1 scale, logistic |
| `forest_probabilities.png` | #1 | Same, random forest |
| `boundary_3d.png` | #2 | 100 flowers in (x₂, x₃, x₄) plus the plane where P(virginica) = 0.5 |
| `probability_3d.png` | #3 | 1815 probes coloured by P(virginica), fixed 0–1 scale |
| `boundary_probability_3d.png` | #4 | Decision plane and probability probes overlaid in one view |

## Project layout

```
main.py                     supplied data / model / job pipeline
tasks.py                    the five plotting functions, each section commented
requirements.txt            dependency ranges
run.bat / run_check.bat     Windows one-click runners
data/learning_states.npz    301 saved (W, b) pairs — not used in this submission
data/learning_history.csv   301 epochs of train/val accuracy — not used
task-sources/Task-1..4.pdf  lecture slides the tasks are based on
outputs/                    generated figures
README_assignment.md        the original assignment brief, kept for reference
```

## What the pipeline does

1. `X = iris.data[:, 2:4]` — petal length `x₃` and petal width `x₄`, in cm.
2. A stratified 70/30 split (`random_state=42`) gives 105 training and 45
   validation flowers. The scaler is fitted on the 105 rows only and reused for
   the validation rows and every probe grid, so no held-out information leaks in.
3. The probe grid spans `x₃ ∈ [0.6, 7.3]`, `x₄ ∈ [−0.1, 2.8]` at 160 × 120
   points; both classifiers are evaluated on the same grid and the same limits.
4. The 3D models are a separate binary problem: the 100 non-setosa flowers, three
   raw features `(x₂, x₃, x₄)` in cm, fitted **without** standardisation. This is
   why the boundary plane can be solved directly from `model.coef_`.
5. `tasks.py` only draws. Splitting, scaling and fitting all stay in `main.py`.

## Results obtained

| Quantity | Value |
| --- | --- |
| Logistic regression, 45 held-out flowers | 41/45 = 91.1 % |
| Random forest, 45 held-out flowers | 43/45 = 95.6 % |
| Logistic regression, 5-fold CV over all 150 | 0.960 ± 0.013 |
| Random forest, 5-fold CV over all 150 | 0.947 ± 0.040 |
| Binary 3D model, training flowers | 97/100 |

Because the held-out set has 45 flowers, one flower is 2.2 percentage points, so
the 4.5-point gap between the two classifiers on that split is two flowers and
should not be read as a stable ranking. The cross-validation row is the evidence
for that caveat; it is not part of the assignment and reproduces in five lines:

```python
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
for name, m in [("logistic", LogisticRegression(max_iter=500)),
                ("forest", RandomForestClassifier(n_estimators=100, random_state=42))]:
    r = cross_validate(make_pipeline(StandardScaler(), m), X_all, y_all, cv=cv)
    print(name, r["test_score"].mean().round(3), r["test_score"].std().round(3))
```

`X_all, y_all` are the full 150 × 2 petal matrix and its labels.

## Design decisions worth knowing

- **Agg backend.** `main.py` calls `matplotlib.use("Agg")`, so no window opens;
  figures are written straight to disk. That is why the console prints
  `SAVED ...` with nothing appearing on screen.
- **Explicit levels in Task #1.** `region` holds integer class ids 0/1/2, so
  `contourf` receives `levels=[-0.5, 0.5, 1.5, 2.5]`. Without them Matplotlib
  interpolates the ids and the region edges drift away from the model boundary.
- **Probability column order.** The three-class models expose virginica as column
  2 of `predict_proba`; the binary 3D model has `classes_ = [1, 2]`, so there
  virginica is column **1**. Both are read from `predict_proba`, never assumed.
- **Plane cropping.** Solved `x₄` values run from −0.86 to +6.51 across the
  `(x₂, x₃)` grid, far outside the observed 1.0–2.5 cm range. The plane is masked
  to that range, otherwise it stretches the z axis and flattens the flowers.
- **Task #4 choice.** The extension combines the 3D boundary and the probability
  volume in a single view, showing which positions sit close to the decision
  plane. The alternative saved-state replay is not used: `draw_frame` keeps the
  supplied signature and raises `NotImplementedError` on purpose, with a comment
  explaining the choice.
