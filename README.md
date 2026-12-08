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

## The app

| Page | Purpose |
|---|---|
| Population overview | Who the patients are, their blood pressure profile, and how the data was prepared |
| Explore patterns | Choose a factor (and optionally a second one to compare within) to see the % of patients with hypertension; filter by age, gender and family history |
| Key findings | The main results of the analysis, with an age-adjustment option and what each means for practice |
| About & limitations | Purpose, how to use the app, and the limitations of the data and the app |

## How to run the app

```bash
pip install -r requirements.txt
streamlit run app/app.py
```
