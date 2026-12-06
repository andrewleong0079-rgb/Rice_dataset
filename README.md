# Paddy Yield Prediction

AIT201 Applied Machine Learning – Group Project

This project predicts **paddy (rice) productivity** for farmers using the
[UCI Paddy Dataset](https://archive.ics.uci.edu/dataset/1186/paddy+dataset) (CC BY 4.0), included in this repository with credit to its source.

- **Regression:** predicts yield per hectare (kg/ha), and from it the total yield (kg)
- **Classification:** predicts whether a farm's productivity is **Low, Medium or High**

## Repository contents

| Folder | Contents |
|---|---|
| [`code/`](code) | Jupyter notebooks, run in this order: |
| | 1. `preprocessing.ipynb` – cleaning, feature creation, feature selection, encoding |
| | 2. `eda.ipynb` – exploratory data analysis |
| | 3. `regression.ipynb` – regression models (target: yield per hectare) |
| | 4. `classification.ipynb` – classification models (Low / Medium / High) |
| | 5. `analysis.ipynb` – overfitting, tree depth, KNN feature selection, feature importance |
| | `app.py` – Streamlit demo app (run after the notebooks) |
| [`code/data/`](code/data) | `paddydataset.csv` – the original dataset from UCI |
| [`docs/`](docs) | PDF notes: what each notebook does and why, a guide for the Results and Discussion, conclusion notes, and notes on the demo app |

## Method

1. **Preprocessing:** removed 451 duplicate rows (2,789 → 2,338 farms), created the target
   **yield per hectare**, and kept 5 features (Hectares, Agriblock, Variety, Soil Types, Nursery).
   The 10 input columns (fixed rate × hectares), 28 weather columns (one set per agriblock)
   and Trash (known only at harvest, data leakage) were dropped.
2. **Models:** Linear Regression, KNN, Decision Tree, Random Forest and CatBoost,
   compared against a simple baseline.
3. **Evaluation:** the same 80/20 train/test split for every model (`random_state = 42`).
   Settings are tuned with 5-fold cross-validation on the training set only; the test set
   is used once, for the final scores.

## Key results

| Task | Best model (chosen by CV) | Test result |
|---|---|---|
| Regression (yield per hectare) | Random Forest | R² = 0.48, MAE = 169 kg/ha (2.8% of the average yield) |
| Classification (Low / Medium / High) | KNN (Hectares + Variety) | Accuracy = 56%, macro F1 = 0.54 (random guess: 33%) |

- **Farm size is the main driver of productivity:** farms of 4–6 ha produce about 6–8% more
  per hectare than farms of 1–3 ha. It accounts for about 95% of the models' feature importance.
- Variety, agriblock, soil type and nursery type change yield per hectare by less than 1%.
- Simple models (a depth-3 Decision Tree, or KNN with only Hectares + Variety) perform as well as Random Forest and CatBoost.
- The Medium class is the hardest to predict, because the features mainly separate small farms (Low) from large farms (High).

## How to run

**Requirements:** Python 3.10 or newer and Jupyter, with these packages:

```
pip install pandas numpy matplotlib seaborn scikit-learn catboost joblib streamlit
```

**Steps:**

1. Download or clone this repository. The original dataset is already included at
   `code/data/paddydataset.csv`.
2. Open the notebooks in `code/` and run them in order (1 → 5) with
   **Kernel → Restart Kernel and Run All Cells**.
   Each one takes about a minute or less.

The notebooks create these folders inside `code/`:

- `data/` – cleaned and model-ready datasets (next to the original file)
- `results/` – tables (.csv) and charts (.png)
- `models/` – the saved best models

**Demo app:** after running the notebooks, start the app from the `code/` folder:

```
cd code
streamlit run app.py
```

It opens in the browser (http://localhost:8501). Choose a farm's size, agriblock, variety, soil type and
nursery type to see the predicted yield per hectare, total yield and productivity class.

**Note:** CatBoost uses `one_hot_max_size=10`, which makes it much faster on these
small categorical features (on our Windows laptop: about 13 s → 0.24 s per model).
