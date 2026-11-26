# 🎬 CineMatch — Personalised Movie Recommendation System

CineMatch is a machine learning application that recommends unseen movies based on user-rating patterns. It compares collaborative filtering, matrix factorisation and a weighted hybrid against a popularity baseline.

The application supports existing MovieLens users and new users who provide initial movie ratings.

**[Open the Live Application](https://cinematch-recommender-hvmwoae5zkmeayj3ecmhlf.streamlit.app/)**

---

## Overview

Finding a suitable movie becomes difficult when a catalogue contains thousands of choices. CineMatch addresses this problem by learning from historical ratings and generating a ranked list of movies a user may enjoy.

The project covers the complete recommendation workflow:

- Dataset validation and exploration.
- Chronological training, validation and test splitting.
- Implementation of three personalised recommendation algorithms.
- Hybrid score blending and validation-based selection.
- Evaluation using ranking and rating-prediction metrics.
- An interactive Streamlit application deployed online.

## Features

- **Existing-user recommendations:** Generate suggestions from a stored rating history.
- **New-user recommendations:** Build a preference profile by rating selected movies.
- **Multiple recommendation methods:** Switch between the baseline, individual models and hybrid.
- **Similar-movie discovery:** Explore movies with related user-rating patterns.
- **Genre filtering:** Narrow recommendations to a selected genre.
- **Model comparison:** Inspect recorded evaluation results and charts.
- **CSV export:** Download generated recommendations.
- **Cold-start fallback:** Use the popularity baseline when personalisation evidence is unavailable.

## Recommendation Methods

| Method | How it works |
|---|---|
| **Popularity baseline** | Ranks movies using average ratings adjusted for the amount of available evidence. |
| **Item-based collaborative filtering** | Uses similarities between movie-rating patterns to estimate preferences. |
| **User-based collaborative filtering** | Uses ratings from users with similar preference patterns. |
| **Matrix factorisation** | Learns compact user and movie vectors, along with rating biases. |
| **Weighted hybrid** | Blends item-based and matrix-factorisation scores using a validation-selected weight. |

### Popularity Baseline

A movie with very few ratings can have an unreliable average. The baseline therefore adjusts each movie’s average towards the overall training average:

```text
Baseline score = (v × R + m × C) / (v + m)
```

Where:

- `v` is the movie’s rating count.
- `R` is the movie’s average rating.
- `C` is the overall average rating.
- `m` controls the strength of the adjustment.

The baseline also provides fallback recommendations when a user has insufficient history.

### Collaborative Filtering

Both neighbourhood methods use user-mean-centred ratings and cosine similarity.

The implementation reduces the influence of similarities based on limited shared evidence and uses positive neighbours to adjust baseline scores.

- **Item-based:** Finds related movies among the user’s rated movies.
- **User-based:** Finds related users and combines their rating evidence.

Similarity refers to **rating patterns**, rather than movie plots or genre descriptions.

### Matrix Factorisation

The model estimates ratings using:

```text
Predicted rating =
    global average
    + user bias
    + movie bias
    + dot product(user factors, movie factors)
```

Factors and biases are trained using stochastic gradient descent on observed ratings, with regularisation to discourage excessively large parameters.

For new users, a fold-in step estimates a user representation while keeping trained movie factors fixed.

### Hybrid Model

The hybrid combines predictions on the same rating scale:

```text
Hybrid score =
    α × item-based score
    + (1 − α) × matrix-factorisation score
```

The project compares weights of `0.25`, `0.50` and `0.75` using validation data. A hybrid is not assumed to outperform the individual methods.

## Dataset

The project uses **MovieLens Small**, provided by GroupLens.

| Property | Count |
|---|---:|
| Ratings | 100,836 |
| Users | 610 |
| Movie metadata records | 9,742 |
| Movies with ratings | 9,724 |
| Rating scale | 0.5–5.0 stars |

### Main Files

| File | Description |
|---|---|
| `ratings.csv` | User IDs, movie IDs, ratings and timestamps. |
| `movies.csv` | Movie IDs, titles and genres. |

Movie titles and genres support display and filtering. The core collaborative models learn from rating interactions.

**Missing ratings represent unknown preferences—not zero-star ratings or confirmed dislikes.**

Dataset source: [GroupLens MovieLens](https://grouplens.org/datasets/movielens/)

### Dataset Preparation

The preprocessing workflow:

1. Checks required columns and numeric fields.
2. Validates identifiers, timestamps and rating values.
3. Removes records missing essential information.
4. Checks movie references against available metadata.
5. Retains the latest interaction if duplicate user–movie ratings exist.
6. Saves cleaned copies while preserving the source files.

## Project Workflow

```text
Load and validate data
        ↓
Explore ratings and user activity
        ↓
Split each user's history chronologically
        ↓
Fit baseline and recommendation models
        ↓
Compare methods and hybrid weights on validation data
        ↓
Freeze the selected configuration
        ↓
Refit on training + validation ratings
        ↓
Evaluate on held-out test ratings
        ↓
Save models and serve recommendations through Streamlit
```

### Data Splitting

Each user’s ratings are ordered by timestamp, with movie ID used to break ties. Approximately 80% are allocated to training, 10% to validation and 10% to testing.

| Split | Ratings | Purpose |
|---|---:|---|
| Training | 81,200 | Initial model fitting. |
| Validation | 9,818 | Method comparison and hybrid-weight selection. |
| Test | 9,818 | Final evaluation after selection. |

Users with fewer than ten ratings remain in training.

This is a **per-user chronological split**, not a single global time cutoff. It evaluates recommendations for users with existing histories rather than fully simulating historical production deployment.

## Evaluation

All methods are compared using consistent candidate and filtering rules.

A held-out movie is considered relevant when its rating is **4 stars or above**.

| Metric | Purpose |
|---|---|
| **Precision@10** | Measures relevant hits among the first ten recommendations. |
| **Recall@10** | Measures the fraction of relevant held-out movies retrieved. |
| **NDCG@10** | Rewards relevant movies appearing nearer the top. |
| **MAE** | Measures average absolute rating-prediction error. |
| **RMSE** | Measures rating error with greater penalties for large mistakes. |
| **Catalogue coverage** | Measures how broadly recommendations span the fitted catalogue. |

### Evaluation Rules

- Training statistics and representations are fitted without held-out ratings.
- Previously observed movies are excluded from recommendation candidates.
- Ranking averages include users with at least one relevant held-out movie.
- Relevant movies absent from the fitted catalogue remain in recall denominators.
- Unknown-movie rating predictions use the fitted-data global mean.
- Unobserved movies remain unknown preferences, making offline relevance incomplete.
- The primary selection metric is validation `NDCG@10`, with `RMSE` as a secondary tie-breaker.
- Core model settings are fixed for the declared validation comparison; the workflow does not perform exhaustive hyperparameter optimisation.
- The validation-selected method is not reselected using test results.

The recorded outputs are available in:

| File | Contents |
|---|---|
| `artifacts/validation_results.csv` | Validation comparison for the individual methods and hybrid weights. |
| `artifacts/selected_config.json` | Validation-selected method, settings and hybrid weight. |
| `artifacts/final_test_results.csv` | Final held-out test metrics. |
| `artifacts/final_evaluation_manifest.json` | Evaluation configuration, limitations and file fingerprints. |

Rating-prediction quality and ranking quality are different objectives. Lower RMSE does not necessarily imply better top-ten recommendations.

## Technology Stack

| Technology | Use |
|---|---|
| Python | Application and modelling logic. |
| pandas | Dataset preparation and analysis. |
| NumPy | Numerical operations and factor updates. |
| SciPy | Sparse rating matrices. |
| scikit-learn | Vector normalisation and supporting utilities. |
| Matplotlib / Seaborn | Exploratory and evaluation visualisations. |
| Streamlit | Interactive application. |
| GitHub | Source control and deployment integration. |
| Streamlit Community Cloud | Application hosting. |

## Repository Structure

```text
cinematch-recommender/
├── app.py
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
├── run_popularity.py
├── run_item_based.py
├── run_user_based.py
├── run_matrix_factorization.py
├── run_validation.py
├── run_final_evaluation.py
├── src/
│   ├── __init__.py
│   ├── data_processing.py
│   ├── exploration.py
│   ├── data_split.py
│   ├── popularity.py
│   ├── item_based.py
│   ├── user_based.py
│   ├── matrix_factorization.py
│   ├── hybrid.py
│   └── evaluation.py
├── data/
│   ├── movies.csv
│   ├── ratings.csv
│   └── README.txt
└── artifacts/
    ├── charts/
    ├── train_ratings.csv
    ├── validation_ratings.csv
    ├── test_ratings.csv
    ├── selected_config.json
    ├── validation_results.csv
    ├── final_test_results.csv
    ├── final_evaluation_manifest.json
    └── evaluation_models.pkl
```

Some dataset and intermediate artifact files may need to be generated locally, depending on the repository contents.

## Run Locally

### 1. Clone the Repository

```bash
git clone https://github.com/PranavTechSpire/cinematch-recommender.git
cd cinematch-recommender
```

### 2. Create a Virtual Environment

Use the same Python major/minor version as the working deployment.

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Start the Application

If the saved model bundle is available:

```bash
python -m streamlit run app.py
```

Open the local URL printed in the terminal.

**Use the Streamlit command above rather than running `python app.py`.**

## Reproduce Model Development

These commands are for rebuilding the project from source, not for starting an application with existing trained models.

Place `movies.csv`, `ratings.csv` and the original dataset terms in `data/`.

### Prepare the Dataset

```bash
python main.py
```

### Run Individual Methods

```bash
python run_popularity.py
python run_item_based.py
python run_user_based.py
python run_matrix_factorization.py
```

These runners demonstrate the individual methods. The validation workflow fits its own models.

### Compare on Validation Data

```bash
python run_validation.py
```

### Perform Final Evaluation

After freezing the validation-selected configuration:

```bash
python run_final_evaluation.py
```

The final-evaluation script records a manifest and prevents accidental reruns after completion. Repeatedly changing models in response to test results would compromise the test set’s role as held-out evaluation data.

## Using the Application

### Existing User

1. Open **Recommendations**.
2. Select **Existing user**.
3. Choose a MovieLens user ID.
4. Select a method and optional genre.
5. Click **Recommend movies**.

The stored history contains training and validation interactions used to fit the saved models.

### New User

1. Select **New user**.
2. Choose movies you have watched.
3. Provide ratings.
4. Select a recommendation method.
5. Generate suggestions.

If no usable ratings are supplied, the system uses the popularity fallback.

### Additional Pages

- **Similar movies:** Explore rating-pattern neighbours.
- **Model comparison:** Inspect saved final metrics.
- **Project guide:** Read the workflow and limitations.

## Deployment

The application is hosted on Streamlit Community Cloud using:

- **Repository:** `PranavTechSpire/cinematch-recommender`
- **Entry point:** `app.py`
- **Dependencies:** `requirements.txt`
- **Saved models:** `artifacts/evaluation_models.pkl`

The application loads saved models during use. It does not rerun full training or final evaluation on startup.

## Limitations and Responsible Use

- **Historical data:** The dataset does not represent current movie releases.
- **New-user cold start:** Personalisation depends on initial ratings.
- **New-movie cold start:** Movies without fitted rating evidence cannot be represented by these collaborative methods.
- **Sparse histories:** Limited overlap can weaken similarity estimates.
- **Popularity bias:** Recommendations may concentrate on well-rated or frequently rated movies.
- **Incomplete feedback:** An unrated movie may still be enjoyable.
- **Limited fairness assessment:** The dataset does not provide demographic attributes.
- **No persistent new-user profiles:** Ratings entered in the application are not saved to a database.

Recommendation scores are estimates on a rating scale. **A score of 4.5 does not mean a 90% probability of enjoyment.**

Saved pickle files should only be loaded from trusted sources. The application uses the model bundle generated by this project.

## Future Improvements

- Content-based features for movies with limited rating history.
- Persistent user profiles and feedback.
- Diversity-aware reranking.
- Broader validation-based hyperparameter search.
- Globally chronological evaluation.
- More detailed analysis of performance across user-history lengths and movie popularity.

## Dataset Acknowledgement

This project uses MovieLens data provided by GroupLens.

> F. Maxwell Harper and Joseph A. Konstan. 2015.  
> *The MovieLens Datasets: History and Context.*  
> ACM Transactions on Interactive Intelligent Systems, 5(4), Article 19.  
> https://doi.org/10.1145/2827872

Refer to the original dataset conditions in `data/README.txt`. MovieLens data is used here for educational purposes; commercial or revenue-bearing use requires the permission specified by GroupLens.

No endorsement by GroupLens or the University of Minnesota is implied.
