"""
Data preparation and analysis helpers for the Hypertension Insights app.

These functions repeat the cleaning and feature-engineering steps from the
analysis notebook (Task 2b), so the app and the notebook always use the same data.

Student: Bhavani Sankar Chandu (st20373232) - CMP7005 PRAC1
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# Location of the dataset, relative to this file (works locally and on Streamlit Cloud)
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "hypertension_dataset_5000.csv"

# ---------------------------------------------------------------------------
# Settings carried over from the notebook
# ---------------------------------------------------------------------------
MEDIAN_COLS = ["Fasting_Glucose_mg_dL", "Sleep_Hours", "Cholesterol_mg_dL",
               "Waist_Circumference_cm", "Creatinine_mg_dL"]
MODE_COLS = ["Stress_Level", "Salt_Intake"]
UNKNOWN_COLS = ["Alcohol_Consumption"]

CATEGORY_ORDER = {
    "Salt_Intake": ["Low", "Normal", "High", "Very High"],
    "Physical_Activity": ["Sedentary", "Light", "Moderate", "Active"],
    "Alcohol_Consumption": ["Occasional", "Moderate", "Heavy", "Unknown"],
    "Smoking_Status": ["Never", "Former", "Current"],
    "Stress_Level": ["Low", "Moderate", "High", "Very High"],
    "BP_Category": ["Normal", "Elevated", "Stage 1 Hypertension", "Stage 2 Hypertension"],
    "Family_History_HTN": ["No", "Yes"],
    "Hypertension": ["No", "Yes"],
    "Gender": ["Female", "Male"],
}

# Factors a clinician can explore, with plain-English labels
FACTORS = {
    "Age_Group": "Age group",
    "Gender": "Gender",
    "Family_History_HTN": "Family history of hypertension",
    "Physical_Activity": "Physical activity",
    "Salt_Intake": "Salt intake",
    "Alcohol_Consumption": "Alcohol consumption",
    "Smoking_Status": "Smoking status",
    "Stress_Level": "Stress level",
    "Sleep_Category": "Sleep duration",
    "BMI_Category": "BMI category (NHS)",
    "Waist_Risk": "Waist circumference risk (WHO)",
    "Glucose_Category": "Fasting glucose category (WHO)",
    "Lifestyle_Risk_Group": "Number of lifestyle risk factors",
}

# Numerical measurements, with units
MEASUREMENTS = {
    "Age": "Age (years)",
    "BMI": "BMI (kg/m²)",
    "Waist_Circumference_cm": "Waist circumference (cm)",
    "Fasting_Glucose_mg_dL": "Fasting glucose (mg/dL)",
    "Cholesterol_mg_dL": "Cholesterol (mg/dL)",
    "Creatinine_mg_dL": "Creatinine (mg/dL)",
    "Sleep_Hours": "Sleep (hours per night)",
}

# Colours used consistently in the notebook and the app
HTN_COLOURS = {"No": "#4C78A8", "Yes": "#E45756"}
BP_COLOURS = {"Normal": "#54A24B", "Elevated": "#EECA3B",
              "Stage 1 Hypertension": "#F58518", "Stage 2 Hypertension": "#E45756"}
GENDER_COLOURS = {"Female": "#B279A2", "Male": "#72B7B2"}

MIN_GROUP_SIZE = 30  # groups smaller than this get a "interpret with caution" warning


# ---------------------------------------------------------------------------
# Data preparation (same steps as the notebook)
# ---------------------------------------------------------------------------
def load_raw(path=DATA_PATH):
    """Read the original CSV file."""
    return pd.read_csv(path)


def clean_data(data):
    """Remove duplicates and fill missing values (median, mode, or 'Unknown' for alcohol)."""
    cleaned = data.copy().drop_duplicates()
    for col in MEDIAN_COLS:
        cleaned[col] = cleaned[col].fillna(cleaned[col].median())
    for col in MODE_COLS:
        cleaned[col] = cleaned[col].fillna(cleaned[col].mode()[0])
    for col in UNKNOWN_COLS:
        cleaned[col] = cleaned[col].fillna("Unknown")
    return cleaned


def set_category_order(data, order_map=CATEGORY_ORDER):
    """Turn categorical columns into ordered categories so charts follow a logical order."""
    ordered = data.copy()
    for col, order in order_map.items():
        ordered[col] = pd.Categorical(ordered[col], categories=order, ordered=True)
    return ordered


def add_features(data):
    """Add the clinically meaningful features created in Task 2b."""
    out = data.copy()
    out["HTN_Flag"] = (out["Hypertension"] == "Yes").astype(int)

    out["Age_Group"] = pd.cut(out["Age"], bins=[18, 30, 40, 50, 60, 70, 90],
                              labels=["18-29", "30-39", "40-49", "50-59", "60-69", "70+"],
                              right=False)
    out["BMI_Category"] = pd.cut(out["BMI"], bins=[0, 18.5, 25, 30, np.inf],
                                 labels=["Underweight", "Healthy weight", "Overweight", "Obese"],
                                 right=False)

    male = out["Gender"] == "Male"
    waist = out["Waist_Circumference_cm"]
    conditions = [(male & (waist >= 102)) | (~male & (waist >= 88)),
                  (male & (waist >= 94)) | (~male & (waist >= 80))]
    out["Waist_Risk"] = pd.Categorical(np.select(conditions, ["High", "Increased"], default="Low"),
                                       categories=["Low", "Increased", "High"], ordered=True)

    out["Glucose_Category"] = pd.cut(out["Fasting_Glucose_mg_dL"], bins=[0, 110, 126, np.inf],
                                     labels=["Normal", "Impaired fasting glucose", "Diabetes range"],
                                     right=False)
    out["Sleep_Category"] = pd.cut(out["Sleep_Hours"], bins=[0, 7, 9, np.inf],
                                   labels=["Short (under 7 h)", "Recommended (7 to under 9 h)",
                                           "Long (9 h or more)"],
                                   right=False)

    score = (out["Salt_Intake"].isin(["High", "Very High"]).astype(int)
             + (out["Physical_Activity"] == "Sedentary").astype(int)
             + (out["Smoking_Status"] == "Current").astype(int)
             + (out["Alcohol_Consumption"] == "Heavy").astype(int)
             + out["Stress_Level"].isin(["High", "Very High"]).astype(int))
    out["Lifestyle_Risk_Score"] = score.clip(upper=4)
    out["Lifestyle_Risk_Group"] = pd.Categorical(
        out["Lifestyle_Risk_Score"].map({0: "0", 1: "1", 2: "2", 3: "3", 4: "4+"}),
        categories=["0", "1", "2", "3", "4+"], ordered=True)
    return out


def prepare_data(path=DATA_PATH):
    """Full pipeline: load, clean, order categories and add features."""
    return add_features(set_category_order(clean_data(load_raw(path))))


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------
def filter_data(data, age_range, genders, family_history):
    """Keep only patients matching the sidebar filters."""
    mask = (data["Age"].between(age_range[0], age_range[1])
            & data["Gender"].isin(genders)
            & data["Family_History_HTN"].isin(family_history))
    return data[mask]


def htn_rate_table(data, group_col):
    """Patients, hypertension cases and hypertension rate (%) for each group."""
    table = (data.groupby(group_col, observed=True)["HTN_Flag"]
                 .agg(Patients="size", HTN_Cases="sum", HTN_Rate="mean")
                 .reset_index())
    table["HTN_Rate"] = (table["HTN_Rate"] * 100).round(1)
    return table


def chi_square_test(data, group_col):
    """Chi-square test and Cramér's V. Returns None if there are too few groups to test."""
    table = pd.crosstab(data[group_col], data["Hypertension"])
    table = table.loc[table.sum(axis=1) > 0, table.sum(axis=0) > 0]
    if table.shape[0] < 2 or table.shape[1] < 2:
        return None
    chi2, p, _, _ = stats.chi2_contingency(table)
    k = min(table.shape) - 1
    return {"chi2": chi2, "p": p, "v": float(np.sqrt(chi2 / (table.to_numpy().sum() * k)))}


def strength_label(v):
    """Plain-English label for Cramér's V."""
    if v < 0.1:
        return "very weak"
    if v < 0.2:
        return "weak"
    if v < 0.3:
        return "weak-to-moderate"
    if v < 0.5:
        return "moderate"
    return "strong"


def age_adjusted_rates(data, group_col):
    """Crude and age-adjusted hypertension rates (%) for each group (direct standardisation)."""
    weights = data["Age_Group"].value_counts(normalize=True, sort=False)
    rates = data.pivot_table(index="Age_Group", columns=group_col, values="HTN_Flag",
                             aggfunc="mean", observed=True)
    adjusted = rates.mul(weights, axis=0).sum() / rates.notna().mul(weights, axis=0).sum()
    crude = data.groupby(group_col, observed=True)["HTN_Flag"].mean()
    table = pd.DataFrame({"Crude_rate": (crude * 100).round(1),
                          "Age_adjusted_rate": (adjusted * 100).round(1)})
    return table.reset_index()
