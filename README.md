# Hypertension Risk Analytics and Decision-Support Application

**Module:** CMP7005 Programming for Data Analysis

**Student:** Bhavani Sankar Chandu (st20373232)

## Project overview

Exploratory analysis of 5,000 anonymised patient records to understand factors associated with hypertension, plus a Streamlit app that helps GPs and practice nurses explore these patterns. **The app is an educational and decision-support tool, not a diagnostic tool.**

## Repository structure

- `data/` – dataset (`hypertension_dataset_5000.csv`)
- `notebooks/` – Jupyter notebook with the full analysis (Tasks 1–4)
- `app/app.py` – Streamlit application
- `app/data_utils.py` – data cleaning, feature engineering and analysis functions used by the app (the same steps as the notebook)
- `requirements.txt` – Python libraries

## Setup

Requires Python 3.10 or later. From the repository folder:

```bash
pip install -r requirements.txt
```

## How to run the notebook

- **Google Colab (no installation):** open the notebook on GitHub and click the **Open in Colab** badge at the top, then choose **Runtime → Run all**.
- **Locally (Jupyter or VS Code):** open `notebooks/st20373232_CMP7005_PRAC1.ipynb` and run all cells. The notebook loads the dataset directly from this repository, so an internet connection is needed.

## How to run the app

```bash
streamlit run app/app.py
```

If the `streamlit` command is not found (common in GitHub Codespaces), use:

```bash
python3 -m streamlit run app/app.py
```

The app opens in the browser at `http://localhost:8501`.

## The app

| Page | Purpose |
|---|---|
| Population overview | Who the patients are, their blood pressure profile, and how the data was prepared |
| Explore patterns | Choose a factor (and optionally a second one to compare within) to see the % of patients with hypertension; filter by age, gender and family history; a "How to read these charts" guide |
| Key findings | The main results of the analysis, with an age-adjustment option and what each means for practice |
| About & limitations | Purpose, how to use the app, and the limitations of the data and the app |

Sidebar filters are remembered between pages and can be cleared with **Reset filters**. Groups with fewer than 30 patients are flagged as unreliable.

## Testing

The app was tested on every page and every factor/comparison combination, plus edge cases (no patients selected, very small groups, the age-adjustment toggle and the reset button), with no errors.
