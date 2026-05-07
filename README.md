# Housing Price Intelligence App

CMPE 188 — Tanish Shah, Dorian Vail

A Streamlit web app that predicts Ames, Iowa residential housing prices using
structural and neighborhood features and explains the drivers behind each prediction.

## Features

- Three regression models trained and compared: Linear Regression, Random Forest, XGBoost
- Interactive Streamlit UI with property input form
- Predicted price + comparison to neighborhood average
- Tabs for feature importance, model performance comparison, and EDA visuals
- Jupyter notebook with full EDA + model-training walkthrough
- 12-slide presentation deck (`presentation/CMPE188_Housing_Price.pptx`)

## Setup

```bash
cd ~/Desktop/housing-price-app
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If XGBoost complains about `libomp` on Apple Silicon:

```bash
brew install libomp
```

## Data

The Ames Housing dataset (Dean De Cock, ~2,930 rows) is downloaded automatically
when you run training. If it fails, manually save the CSV to `data/AmesHousing.csv`
from <http://jse.amstat.org/v19n3/decock/AmesHousing.xls> (export as CSV) or any
public mirror.

## Train models

```bash
python -m src.train
```

This writes `models/preprocessor.pkl`, `models/linear.pkl`, `models/random_forest.pkl`,
`models/xgboost.pkl`, and `models/metrics.json`.

## Run the app

```bash
streamlit run app.py
```

Opens at <http://localhost:8501>.

## Build the slide deck

```bash
python presentation/build_deck.py
```

Produces `presentation/CMPE188_Housing_Price.pptx`.

## Project structure

```
housing-price-app/
├── app.py                        # Streamlit UI
├── src/
│   ├── preprocessing.py          # ColumnTransformer pipeline
│   ├── train.py                  # trains LR / RF / XGB
│   └── predict.py                # load + predict helpers
├── notebooks/01_eda_and_training.ipynb
├── presentation/build_deck.py    # generates .pptx
├── data/AmesHousing.csv
├── models/                       # trained .pkl + metrics.json
└── requirements.txt
```
