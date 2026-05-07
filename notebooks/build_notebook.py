"""One-shot script that produces 01_eda_and_training.ipynb."""

from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s))


def code(s):
    cells.append(nbf.v4.new_code_cell(s))


md("""# Housing Price Intelligence — EDA & Model Training
**CMPE 188** · Tanish Shah & Dorian Vail

This notebook walks through:
1. Loading the Ames Housing dataset
2. Exploratory data analysis
3. Preprocessing pipeline
4. Training and comparing Linear Regression, Random Forest, and XGBoost
5. Feature importance analysis
""")

code("""import sys, os
sys.path.insert(0, os.path.abspath('..'))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style='whitegrid')
pd.set_option('display.max_columns', 100)""")

md("## 1. Load data")
code("""from src.preprocessing import load_data
df = load_data()
print(df.shape)
df.head()""")

md("## 2. Target distribution\n\nThe raw `SalePrice` is right-skewed; `log1p` produces a near-normal distribution and is what we train on.")
code("""fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(df['SalePrice'], bins=40, kde=True, ax=axes[0])
axes[0].set_title('SalePrice (raw)')
sns.histplot(np.log1p(df['SalePrice']), bins=40, kde=True, ax=axes[1])
axes[1].set_title('log1p(SalePrice)')
plt.tight_layout()
plt.show()""")

md("## 3. Missingness")
code("""miss = df.isna().mean().sort_values(ascending=False)
miss = miss[miss > 0]
print(f'{len(miss)} columns have missing values')
miss.head(15)""")

md("## 4. Top numeric correlations with SalePrice")
code("""numeric = df.select_dtypes(include='number')
corr = numeric.corr()['SalePrice'].drop('SalePrice').abs().sort_values(ascending=False)
top = corr.head(15)
plt.figure(figsize=(8, 5))
sns.barplot(x=top.values, y=top.index, color='steelblue')
plt.xlabel('|Pearson correlation|')
plt.title('Top 15 numeric features by |correlation| with SalePrice')
plt.tight_layout()
plt.show()""")

md("## 5. Sale price by neighborhood")
code("""order = df.groupby('Neighborhood')['SalePrice'].median().sort_values().index
plt.figure(figsize=(12, 5))
sns.boxplot(data=df, x='Neighborhood', y='SalePrice', order=order)
plt.xticks(rotation=75)
plt.title('Sale price distribution by neighborhood (sorted by median)')
plt.tight_layout()
plt.show()""")

md("## 6. Train all three models\n\nDelegates to `src.train.main()` so the notebook and the CLI use exactly the same training pipeline.")
code("""from src.train import main as train_main
train_main()""")

md("## 7. Load metrics and compare models")
code("""import json
with open('../models/metrics.json') as f:
    metrics = json.load(f)

perf = pd.DataFrame(metrics['models']).T
perf""")

code("""fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, col in zip(axes, ['rmse', 'mae', 'r2']):
    sns.barplot(x=perf.index, y=perf[col], ax=ax)
    ax.set_title(col.upper())
plt.tight_layout()
plt.show()""")

md("## 8. XGBoost feature importance (top 15)")
code("""xgb_imp = pd.DataFrame(metrics['top_features']['xgboost']).head(15)
plt.figure(figsize=(8, 5))
sns.barplot(data=xgb_imp.iloc[::-1], x='importance', y='feature', color='darkorange')
plt.title('XGBoost — top 15 features')
plt.tight_layout()
plt.show()""")

md("""## 9. Takeaways

- **XGBoost** wins on test RMSE, MAE, and R² — it captures non-linear interactions between OverallQual, GrLivArea, and Neighborhood that Linear Regression cannot.
- The biggest single driver is **OverallQual**, followed by living area and garage capacity.
- Neighborhood acts as our socioeconomic proxy and shows a strong location effect (see boxplot).
""")

nb["cells"] = cells

out = Path(__file__).parent / "01_eda_and_training.ipynb"
nbf.write(nb, out)
print("wrote", out)
