[README.md](https://github.com/user-attachments/files/31185363/README.md)
# Fake News Detection: Comparative Evaluation of Classical Machine Learning Models, with a DistilBERT Deep Learning Extension

## Project aim
A comparative evaluation of classical machine learning models for binary
fake news classification, using two public datasets (ISOT and LIAR) to
measure both in distribution and cross distribution performance. A
DistilBERT deep learning baseline is included to test whether a more
capable model resolves the cross distribution failure observed in the
classical models.

## Models compared
- Logistic Regression
- Multinomial Naive Bayes
- Linear Support Vector Machine
- Random Forest
- XGBoost 
- DistilBERT 

## Datasets
1. **ISOT Fake News Dataset** - University of Victoria. ~45,000 news articles
   (real from Reuters, fake from various flagged sources). Approximately balanced.
   Source: https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/
2. **LIAR** - Wang (2017). 12,836 short political statements from PolitiFact
   with six truthfulness labels, mapped to binary for compatibility with ISOT.
   Source: https://www.cs.ucsb.edu/~william/data/liar_dataset.zip

The Kaggle "Fake and Real News Dataset" was originally
considered as a second dataset but discovered to be byte-for-byte identical
to ISOT. It was replaced with LIAR.

## Folder structure
```
Graduation Project/
├── data/
│   ├── raw/                  Original datasets (ISOT, LIAR)
│   └── processed/            Cleaned and tokenised intermediate files
│       └── masterbook_data/  Outputs from the master notebook only
├── notebooks/                Jupyter notebooks (see below)
├── models/                   Fitted models and vectorisers (.joblib)
├── results/
│   ├── figures/              Plots for the final report (.png)
│   └── tables/               Metric tables and result CSVs
├── report/                   The 10,000-word final report
├── video_assets/             Materials for the showcase video
└── references/               PDFs of cited papers 
```

## Notebooks
There are four notebooks in `notebooks/`, intended to be read in order:

| Notebook | Purpose |
|----------|---------|
| `00_master_notebook.ipynb` | End-to-end pipeline: loads both datasets, preprocesses, trains the five classical models, runs the cross-distribution experiment, and produces all of the project's primary results. |
| `01_ablation_leakage.ipynb` | Targeted byline-stripping experiment that quantifies the contribution of Reuters wire bylines to ISOT in-distribution accuracy. |
| `02_error_analysis.ipynb` | Per-model error inventory, confidence-stratified errors, length-stratified errors on LIAR, and cross-dataset class-collapse analysis. |
| `03_distilbert.ipynb` | Fine-tunes DistilBERT on ISOT and evaluates it in-distribution and cross-distribution against the five classical baselines. |

## Project structure note (notebook dependencies)
The `00_master_notebook.ipynb` is the primary end-to-end pipeline and runs
standalone, producing its own outputs prefixed with `master_*` (in
`data/processed/masterbook_data/`, `results/tables/`, `results/figures/`,
and `models/`).

The three focused experimental notebooks (`01_ablation_leakage.ipynb`,
`02_error_analysis.ipynb`, `03_distilbert.ipynb`) reuse intermediate
files generated during the project's earlier exploration phase -
specifically the cleaned-text CSVs in `data/processed/`, the saved TF-IDF
vectorisers and trained classical models in `models/`, and the baseline
results tables in `results/tables/`. These files are included in the
supporting material so the focused notebooks can be re-run independently
without first re-running the entire master notebook.

## How to run (Windows, Python 3.13)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('wordnet')"
jupyter notebook
```

For `03_distilbert.ipynb` you also need PyTorch with GPU:
```powershell
pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128
pip install transformers datasets accelerate
```

Open notebooks in order: `00`, then `01`, `02`, `03`.
