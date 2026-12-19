# Geochem Classifier

Predicts the category of a geochemical sample from its ICP analysis
(36 variables: 10 oxides, 25 elements and loss on ignition).

## Classes

| Class       | Meaning |
|-------------|---------|
| `MINERAI`   | Sample from a mineralized zone. |
| `POTENTIEL` | Sterile zone that could be mineralized laterally or vertically. |
| `STERILE`   | Sample far from any mineralized zone. |

`POTENTIEL` is the hardest class. Its recall is printed on its own line during training.

## Input columns

The target column is `Type`. The 36 feature columns, in the order used when a
sample is given as a list:

```
SiO2 (%), Al2O3 (%), Fe2O3 (%), CaO (%), MgO (%), K2O (%), MnO (%), TiO2 (%), P2O5 (%), Na2O (%),
Ag (g/t), As (ppm), B (g/t), Ba (g/t), Be (g/t), Bi (g/t), Cd (g/t), Co (ppm), Cr (g/t), Cu (g/t),
Ge (g/t), Hg (ppm), Li (g/t), Mo (ppm), Nb (g/t), Ni (g/t), Pb (g/t), S (%), Sb (ppm), Se (g/t),
Sn (g/t), Sr (g/t), W (g/t), Y (g/t), Zn (g/t), PF (%)
```

Column names are matched ignoring case, spaces and accents. Other columns, such as a
sample ID, hole name or coordinates, are ignored and kept unchanged in prediction outputs.
The list is defined in `src/config.py`.

## Installation

Python 3.10+.

```bash
pip install -r requirements.txt          # training, inference, analyses, tests
pip install -r requirements-app.txt      # + Streamlit web interface (optional)
```

Put the data file at `dataset/raw/BDD_ICP.xlsx`, or pass `--data`. Data files, trained
models and `results/` are git-ignored and must never be committed.

## Usage

Always run the scripts as modules from the repository root (`python -m src.<script>`).

### Train

```bash
python -m src.train --model all
python -m src.train --data path/to/file.xlsx --model rf --test-size 0.2
python -m src.train --model all --group-col Sondage          # grouped validation
python -m src.train --model all --drop-cols "Nb (g/t)"       # exclude a variable
```

- `--model {rf,extratrees,hgb,svm,logreg,all}`. With `all`, the models are compared by
  5-fold cross-validated macro-F1 **on the training set only**. The best one is refitted on
  the whole training set and evaluated **once** on the hold-out set.
- `--group-col`: drillhole or zone ID. When given, `StratifiedGroupKFold` and a grouped
  hold-out keep all samples of a group on the same side of every split. Use it whenever
  neighbouring samples are correlated, otherwise scores are optimistic.

Outputs:

- `models/geochem_pipeline.joblib`: one object holding the full pipeline and its metadata
  (columns, classes, scikit-learn version, metrics, date).
- `results/metrics.json`: accuracy, macro-F1, balanced accuracy, ROC-AUC (one-vs-rest),
  per-class precision/recall/F1, confusion matrix, cross-validation scores.
- `results/confusion_matrix.png`, `results/permutation_importance.{csv,png}`: permutation
  importance measured on the test set.

### Predict

```bash
python -m src.infer --input nouveaux.xlsx --output predictions.csv
```

The output is the input table with `prediction`, `proba_STERILE`, `proba_POTENTIEL` and
`proba_MINERAI` added. Missing columns are reported and imputed. Unexpected columns are
reported and ignored.

```python
from src.infer import predict_sample, predict_file

predict_sample({"Ag (g/t)": "<0,5", "Pb (g/t)": 1250, "Zn (g/t)": "3400", "S (%)": "1,2"})
# {'prediction': ..., 'probabilities': {'STERILE': ..., 'POTENTIEL': ..., 'MINERAI': ...},
#  'missing_columns': [...], 'unexpected_columns': []}

predict_sample([57.86, 16.46, 7.96, ...])   # 36 values in the order above
predict_file("nouveaux.csv")                # pandas DataFrame
```

A dict is recommended: it does not depend on column order, and any column you leave out is
imputed with the training median.

### Web interface

```bash
streamlit run app.py
```

You can upload an Excel/CSV file to get a table of predictions and probabilities and download
it as CSV, or fill in a form for a single sample.

### Analyses

All analysis scripts read the raw file through the same loader as training and write to `results/`.

```bash
python -m src.analyze_thresholds          # P(MINERAI) vs raw Ag, Pb, Zn, Cu, As, Sb, S (partial dependence / ICE)
python -m src.analyze_ag --with-lasso     # what explains Ag: correlations, hold-out regressions
python -m src.geochemical_analysis        # differences between classes, hold-out importance
python -m src.silver_analysis             # Ag associations, ratios, typology, hold-out models
python -m src.preprocess                  # cleaning report: class counts, missing values
python -m src.make_figures --data "data/BDD ICP.xlsx"   # retrain and rebuild every figure in reports/
```

`analyze_thresholds` needs a trained model. It varies one element's raw value over its P1 to P99
range on a log scale, keeps every other variable of each sample unchanged, and plots the
predicted probability of `MINERAI`. These curves show how the model behaves. They are not
geological cut-off grades. Correlations and per-class statistics are descriptive. Importances
and model scores are computed on a hold-out set.

## Data cleaning

One function, `src.preprocess.parse_value`, is used for training, inference and analyses:

| Raw value                       | Interpreted as | Reason |
|---------------------------------|----------------|--------|
| `12,5`                          | 12.5           | decimal comma |
| `<x` (e.g. `<0,5`)              | x / 2          | below detection limit |
| `>x` (e.g. `>10000`)            | x              | above upper limit (a lower bound, never 0) |
| negative number `-x`            | x / 2          | lab convention for `< x` |
| negative `PF (%)`               | kept as is     | loss on ignition can be negative (mass gain) |
| empty, `nd`, `-`, unparsable    | missing (NaN)  | never 0; imputed later |

- Labels are normalized for case, accents and spaces (`Stérile`, `STERILE`, `minerai ` …).
  Unknown labels are logged and their rows dropped.
- Exact duplicate rows are removed before splitting, and the count is logged.

## Model pipeline

Every step learned from data is inside one scikit-learn `Pipeline`:

```
median imputation -> sign(x)·log1p(|x|) -> standardization -> classifier (class_weight="balanced")
```

The data is split **before** anything is fitted, so imputation medians, scaling and the model
only see training folds. Class imbalance is handled with class weights, not oversampling. The
log transform handles very skewed concentrations (Ag's standard deviation is about 10× its mean).

## Performance

Scores are not hard-coded here. Train on the real data and read `results/metrics.json`.
Earlier versions of this repository oversampled and scaled the whole dataset before
splitting, so duplicated rows ended up in the test set and the scores they reported were
inflated. Pay particular attention to the `POTENTIEL` recall and, if drillhole IDs are
available, to the scores obtained with `--group-col`.

## Figures

Every figure in `reports/` is rebuilt by `python -m src.make_figures --data "data/BDD ICP.xlsx"`.
That command retrains the model with `src.train` and evaluates it on the hold-out set. Each figure
shows its values. Classes always use the same colours: STERILE grey, POTENTIEL orange, MINERAI red.

| Figure | Shows |
|---|---|
| ![](reports/Figure_1.png) | Overview: class counts, permutation importance, correlation with the class, Ag per class, Ag vs its most correlated element, correlation matrix. |
| ![](reports/matrice_confusion.png) | Hold-out confusion matrix, with the count and row percentage in each cell. |
| ![](reports/metriques_par_classe.png) | Precision, recall and F1 per class on the hold-out set. POTENTIEL is the weakest class. |
| ![](reports/importance_des_features.PNG) | Permutation importance on the hold-out set, top 15, mean ± std. |
| ![](reports/boxplots_elements_cles.png) | Per-class distributions of Ag, Pb, Zn, Cu, As, Sb and S (log scale), with the median written on each box. |
| ![](reports/heatmap_spearman_clusterisee.png) | Spearman correlations between all variables, ordered by hierarchical clustering (only \|ρ\| ≥ 0.30 written). |
| ![](reports/Figure_argent.png) | Ag: distribution, associated elements, per-class grades, scatter plots, concentration curve. |

Also in `reports/`: `distribution_echantillons.PNG` (class counts) and `heatmap_corr.PNG`
(correlations of the most important variables with the class).

## Ag ablation experiment

`experiments/ag_ablation/` measures what the model learns without silver. It compares six feature
sets (all variables, without Ag, without Ag and its most correlated element, without Ag's
correlation cluster, major oxides only, Ag only) on the same 5-fold × 10-repeat cross-validation
folds, with corrected paired t-tests. Run it with:

```bash
python -m experiments.ag_ablation.run_ablation --data "data/BDD ICP.xlsx"
```

The methods, results, discussion and limits are in
[`experiments/ag_ablation/results/REPORT.md`](experiments/ag_ablation/results/REPORT.md). In short:
removing Ag costs a small but significant amount of macro-F1, mostly through MINERAI recall.
POTENTIEL recall does not change. Most of the signal remains without Ag and even without its whole
correlation cluster.

![](experiments/ag_ablation/results/comparaison_scores.png)

## Project structure

```
app.py                       Streamlit interface
src/
├── config.py                columns, classes, paths, seed
├── preprocess.py            parse_value, normalize_label, load_dataset
├── train.py                 leak-free training and evaluation
├── infer.py                 predict_sample, predict_file, CLI
├── make_figures.py          rebuilds every figure in reports/
├── plotting.py              shared plotting helpers (class colours, values on figures)
├── analyze_thresholds.py    partial dependence / ICE per element
├── analyze_ag.py            Ag relations
├── geochemical_analysis.py  class differences
└── silver_analysis.py       Ag mineralization
experiments/ag_ablation/
├── run_ablation.py          Ag ablation experiment
└── results/                 REPORT.md, scores, figures
reports/                     figures of the current model
tests/
├── make_synthetic.py        synthetic data generator
└── test_*.py                pytest suite
```

## Tests

```bash
pytest -q
```

The tests generate their own synthetic data and do not need the real file. To try the full
workflow on synthetic data:

```bash
python -m tests.make_synthetic
python -m src.train --data dataset/synthetic/BDD_ICP_synthetic.xlsx --model all
python -m src.infer --input dataset/synthetic/BDD_ICP_synthetic.xlsx --output preds.csv
```

## License

MIT. See `LICENSE`.
