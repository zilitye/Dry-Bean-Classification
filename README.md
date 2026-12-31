# Dry Bean Classification

A machine-learning project that predicts the variety of a dry bean from its measured physical characteristics. It compares three scikit-learn multilayer perceptron (MLP) configurations and provides an interactive Streamlit app for trying predictions.

The project uses the Dry Bean dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset). The dataset files are included in this repository, so you do not need to download them separately.

## How it works

1. `train.py` loads the dataset, reports missing and duplicate records, and removes duplicate rows.
2. It encodes the `Class` labels, then creates a stratified 80/20 train/test split using a fixed random seed.
3. A `StandardScaler` is fitted on the training data and applied to both splits.
4. Three MLP classifiers are trained and evaluated. The script reports accuracy, macro and weighted precision/recall/F1, and per-class metrics. It also generates exploratory data analysis plots and confusion matrices.
5. The model with the highest macro F1 score is saved with the scaler, label encoder, feature ranges, and example inputs.
6. `app.py` loads the saved model artifacts bundled in `model/`. Users select a sample bean (including two borderline ones) or enter six measurements; the other ten features are calculated by formula. The result updates automatically, with the most likely alternatives, a short variety description and a size comparison outline.

## Tech stack

- **Python** — project language
- **pandas, NumPy** — dataset loading and data manipulation
- **scikit-learn** — preprocessing, train/test splitting, MLP models, and evaluation
- **joblib** — saving and loading the trained model artifacts
- **Matplotlib, Seaborn** — plots and confusion matrices
- **Streamlit** — interactive web app
- **openpyxl** — reading the Excel dataset

## Run locally

Run these commands from the repository root. Python 3 must be installed.

```shell
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```shell
# macOS/Linux
source .venv/bin/activate
```

Install dependencies. To regenerate the model artifacts or evaluation outputs, train the models:

```shell
python -m pip install -r requirements.txt
python train.py Dry_Bean_Dataset.xlsx
```

Start the app after training:

```shell
python -m streamlit run app.py
```

Open the local URL printed by Streamlit (usually <http://localhost:8501>).

To train from another dataset file, pass its path to `train.py`. Excel (`.xlsx`) and CSV files are supported; the input must have a `Class` target column and the dry-bean feature columns expected by the app.

## Project files and generated artifacts

| Path | Purpose |
|---|---|
| `train.py` | Data preparation, model comparison, evaluation, and artifact generation |
| `app.py` | Streamlit prediction interface |
| `requirements.txt` | Python package dependencies |
| `Dry_Bean_Dataset.xlsx` | Dataset used by the training command |
| `Dry_Bean_Dataset.txt`, `Dry_Bean_Dataset.arff` | Additional dataset-format files |
| `model/` | Bundled model, preprocessing, feature-range, and sample files used by the app |
| `outputs/` | Locally generated metrics, plots, and feature summary (ignored by Git) |

The model files are included in the repository so the app can run on Streamlit Community Cloud without a separate training step. Run `train.py` when you want to regenerate them.
