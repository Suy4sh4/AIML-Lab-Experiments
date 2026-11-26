# AIML Lab Experiments

Artificial Intelligence & Machine Learning Lab — B.Tech CSE, Semester V  
Course code **23CSE3089** · Academic year **2026–27**

**Suyash Patil** · Roll No. **53** · Enrollment No. **ADT25SOCBD072**

Twelve Python programs written from the lab syllabus and the lab assignment
sheets. Every file carries its aim, a short theory note, the algorithm and the
complexity in the docstring, so it can be used as the lab record as well as the
code.

## Experiments

| # | File | Experiment |
|---|------|------------|
| 1 | [`01_bfs.py`](01_bfs.py) | Breadth First Search |
| 2 | [`02_astar.py`](02_astar.py) | A* search (f = g + h) |
| 3 | [`03_tictactoe.py`](03_tictactoe.py) | Tic-Tac-Toe (CLI) |
| 4 | [`04_statistics.py`](04_statistics.py) | Arithmetic and statistical calculations |
| 5 | [`05_libraries.py`](05_libraries.py) | Math, NumPy, SciPy, Pandas, Matplotlib, Seaborn |
| 6 | [`06_preprocessing.py`](06_preprocessing.py) | Missing values, encoding, normalization |
| 7 | [`07_linear_regression.py`](07_linear_regression.py) | Linear regression on Auto MPG |
| 8 | [`08_logistic_regression.py`](08_logistic_regression.py) | Logistic regression on Breast Cancer |
| 9 | [`09_bayes.py`](09_bayes.py) | Gaussian Naive Bayes on Iris |
| 10 | [`10_tree_rf.py`](10_tree_rf.py) | Decision Tree and Random Forest on Heart Disease |
| 11 | [`11_kmeans.py`](11_kmeans.py) | K-Means with silhouette score |
| 12 | [`12_hierarchical.py`](12_hierarchical.py) | Hierarchical clustering vs K-Means |

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

## Run

```bash
python 01_bfs.py
python 07_linear_regression.py
python 12_hierarchical.py
```

Experiments 1–4 need only the standard library. Experiments 6, 7, 10 and 11
read the CSV files in `data/`, so they run without internet access. Plots made
by experiments 5, 8 and 12 are written to `output/`, which is created when
needed and is not tracked by git.

## Data

- `data/auto-mpg.csv` — UCI Auto MPG, 398 rows (mirrored from `seaborn-data`).
- `data/heart.csv` — UCI Heart Disease, 270 rows, via OpenML. OpenML ships this
  copy with the features already scaled, hence the neutral column names `f1…f13`.
