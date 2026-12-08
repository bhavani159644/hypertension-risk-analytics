"""
Hypertension Insights: a decision-support and educational tool for clinical staff.

Explores patterns in 5,000 anonymised primary-care records. It is NOT a diagnostic tool
and does not make predictions about individual patients.

Run from the repository root:  streamlit run app/app.py

Student: Bhavani Sankar Chandu (st20373232) - CMP7005 PRAC1
"""

import plotly.express as px
import streamlit as st

from data_utils import (BP_COLOURS, FACTORS, GENDER_COLOURS, HTN_COLOURS, MEASUREMENTS,
                        MIN_GROUP_SIZE, age_adjusted_rates, chi_square_test, filter_data,
                        htn_rate_table, prepare_data, strength_label)

st.set_page_config(page_title="Hypertension Insights", page_icon="🩺", layout="wide")


# ---------------------------------------------------------------------------
# Data (cached so it is only prepared once)
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    return prepare_data()


df = load_data()
OVERALL_RATE = df["HTN_Flag"].mean() * 100


# ---------------------------------------------------------------------------
# Reusable display helpers
# ---------------------------------------------------------------------------
def show_disclaimer():
    st.info("**For education and decision support only.** This app shows patterns across groups of "
            "patients. It does not diagnose hypertension or predict risk for any individual patient.",
            icon="ℹ️")


def rate_bar_chart(data, group_col, title):
    """Bar chart of the % of patients with hypertension in each group, with the clinic average."""
    table = htn_rate_table(data, group_col)
    label = FACTORS.get(group_col, group_col)
    fig = px.bar(table, x=group_col, y="HTN_Rate", text="HTN_Rate",
                 hover_data={"Patients": True, "HTN_Cases": True},
                 labels={group_col: label, "HTN_Rate": "Patients with hypertension (%)",
                         "HTN_Cases": "Patients with hypertension"},
                 title=title)
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside",
                      marker_color=HTN_COLOURS["Yes"])
    fig.add_hline(y=OVERALL_RATE, line_dash="dash", line_color="grey",
                  annotation_text=f"Clinic average {OVERALL_RATE:.0f}%",
                  annotation_position="top right")
    fig.update_layout(yaxis_range=[0, 100], xaxis_type="category")
    return fig, table


def describe_pattern(table, group_col):
    """Plain-English summary of the highest and lowest groups (ignoring very small groups)."""
    label = FACTORS[group_col].lower()
    reliable = table[table["Patients"] >= MIN_GROUP_SIZE]
    if len(reliable) < 2:
        return "There are not enough patients in this selection to compare groups reliably."
    high = reliable.loc[reliable["HTN_Rate"].idxmax()]
    low = reliable.loc[reliable["HTN_Rate"].idxmin()]
    ratio = high["HTN_Rate"] / low["HTN_Rate"] if low["HTN_Rate"] > 0 else None
    text = (f"By **{label}**, the highest rate is in the **{high[group_col]}** group "
            f"(**{high['HTN_Rate']:.1f}%** of {int(high['Patients'])} patients) and the lowest is in "
            f"**{low[group_col]}** (**{low['HTN_Rate']:.1f}%** of {int(low['Patients'])} patients)")
    if ratio:
        text += f", about **{ratio:.1f} times** higher."
    return text


def describe_significance(data, group_col):
    """Plain-English summary of the chi-square test."""
    result = chi_square_test(data, group_col)
    if result is None:
        return None
    if result["p"] < 0.05:
        p_text = "p < 0.001" if result["p"] < 0.001 else f"p = {result['p']:.3f}"
        return (f"This difference is **unlikely to be due to chance** ({p_text}), and the association "
                f"is **{strength_label(result['v'])}** (Cramér's V = {result['v']:.2f}).")
    return (f"This difference **could be due to chance** (p = {result['p']:.2f}), so it should not "
            "be relied on.")


def warn_small_groups(table, group_col):
    small = table[table["Patients"] < MIN_GROUP_SIZE]
    if not small.empty:
        names = ", ".join(f"{row[group_col]} ({int(row['Patients'])})" for _, row in small.iterrows())
        st.warning(f"Some groups have fewer than {MIN_GROUP_SIZE} patients, so their rates are "
                   f"unreliable: {names}.", icon="⚠️")


# ---------------------------------------------------------------------------
# Sidebar: navigation and filters
# ---------------------------------------------------------------------------
st.sidebar.title("🩺 Hypertension Insights")
page = st.sidebar.radio("Go to",
                        ["Population overview", "Explore patterns", "Key findings",
                         "About & limitations"])

if page in ("Population overview", "Explore patterns"):
    st.sidebar.markdown("---")
    st.sidebar.subheader("Filter patients")
    age_range = st.sidebar.slider("Age range (years)", 18, 90, (18, 90))
    genders = st.sidebar.multiselect("Gender", ["Female", "Male"], default=["Female", "Male"])
    family = st.sidebar.multiselect("Family history of hypertension", ["No", "Yes"],
                                    default=["No", "Yes"])
    fdf = filter_data(df, age_range, genders, family)
    st.sidebar.metric("Patients selected", f"{len(fdf):,} of {len(df):,}")
else:
    fdf = df

st.sidebar.markdown("---")
st.sidebar.caption("CMP7005 PRAC1 · Bhavani Sankar Chandu (st20373232)")


def stop_if_empty(data):
    if data.empty:
        st.warning("No patients match these filters. Please widen the age range or select at "
                   "least one gender and family-history option.", icon="⚠️")
        st.stop()


# ---------------------------------------------------------------------------
# Page 1: Population overview
# ---------------------------------------------------------------------------
if page == "Population overview":
    st.title("What is our patient population like?")
    show_disclaimer()
    stop_if_empty(fdf)
    if len(fdf) < len(df):
        st.caption(f"Showing {len(fdf):,} patients that match the sidebar filters.")

    n = len(fdf)
    elevated = (fdf["BP_Category"] == "Elevated").sum()
    female_pct = (fdf["Gender"] == "Female").mean() * 100
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Patients", f"{n:,}")
    c2.metric("With hypertension", f"{fdf['HTN_Flag'].mean() * 100:.1f}%",
              help="Stage 1 or Stage 2 blood pressure (130/80 mmHg or above).")
    c3.metric("Elevated BP", f"{elevated:,}",
              help="Blood pressure above normal but below the hypertension threshold: "
                   "a key group for prevention.")
    c4.metric("Age range", f"{fdf['Age'].min():.0f}–{fdf['Age'].max():.0f}",
              help=f"Median age {fdf['Age'].median():.0f} years.")
    c5.metric("Female / Male", f"{female_pct:.0f}% / {100 - female_pct:.0f}%")

    left, right = st.columns(2)
    with left:
        bp = fdf["BP_Category"].value_counts(sort=False).reset_index()
        bp.columns = ["BP_Category", "Patients"]
        bp["Percent"] = (bp["Patients"] / bp["Patients"].sum() * 100).round(1)
        fig = px.bar(bp, x="BP_Category", y="Patients", text="Percent", color="BP_Category",
                     color_discrete_map=BP_COLOURS, title="Blood pressure categories",
                     labels={"BP_Category": "", "Patients": "Number of patients"})
        fig.update_traces(texttemplate="%{text}%", textposition="outside")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, width="stretch")
    with right:
        measure = st.selectbox("Look at the distribution of a measurement",
                               list(MEASUREMENTS), format_func=MEASUREMENTS.get)
        fig = px.histogram(fdf, x=measure, color="Hypertension", nbins=40, barmode="overlay",
                           opacity=0.65, color_discrete_map=HTN_COLOURS,
                           title=f"{MEASUREMENTS[measure]} by hypertension status",
                           labels={measure: MEASUREMENTS[measure]})
        fig.update_yaxes(title="Number of patients")
        st.plotly_chart(fig, width="stretch")
        med = fdf.groupby("Hypertension", observed=True)[measure].median()
        if {"No", "Yes"}.issubset(med.index):
            st.caption(f"Median: {med['No']:.1f} without hypertension vs {med['Yes']:.1f} with "
                       "hypertension. The groups overlap a lot, so this cannot identify individuals.")

    with st.expander("How the data was prepared"):
        st.markdown("""
- **5,000 anonymised patient records**; no duplicates were found.
- **Small gaps (1–4%)** in glucose, sleep, cholesterol, waist and creatinine were filled with the
  **median**; small gaps in stress and salt (under 2%) with the most common answer.
- **Alcohol was missing for 27% of patients.** The form had no "None" option, so these are shown as
  **"Unknown"** rather than guessed. Many may be non-drinkers.
- **Unusual values were kept**: they are clinically plausible (e.g. glucose in the diabetic range).
- **New groupings** use recognised thresholds: NHS BMI categories, WHO waist and glucose cut-offs.
""")
    with st.expander("Why blood pressure is not shown as a risk factor"):
        st.markdown("In this dataset, a patient is labelled hypertensive exactly when their reading "
                    "reaches **130/80 mmHg**, so blood pressure *defines* hypertension rather than "
                    "predicting it. The app therefore explores the **other** factors (age, lifestyle, "
                    "family history and clinical measurements) that are linked to hypertension.")


# ---------------------------------------------------------------------------
# Page 2: Explore patterns
# ---------------------------------------------------------------------------
elif page == "Explore patterns":
    st.title("Explore patterns")
    show_disclaimer()
    stop_if_empty(fdf)
    st.markdown("Choose a factor to see **what percentage of patients in each group have "
                "hypertension**. Add a second factor to compare, for example activity *within* "
                "age groups. Use the sidebar to focus on particular patients.")

    col1, col2 = st.columns(2)
    factor = col1.selectbox("Factor", list(FACTORS), format_func=FACTORS.get,
                            index=list(FACTORS).index("Physical_Activity"))
    compare_options = ["None"] + [f for f in FACTORS if f != factor]
    compare = col2.selectbox("Compare within (optional)", compare_options,
                             format_func=lambda f: "No comparison" if f == "None" else FACTORS[f])

    if compare == "None":
        fig, table = rate_bar_chart(fdf, factor, f"Hypertension by {FACTORS[factor].lower()}")
        st.plotly_chart(fig, width="stretch")
        st.markdown(describe_pattern(table, factor))
        significance = describe_significance(fdf, factor)
        if significance:
            st.markdown(significance)
        warn_small_groups(table, factor)
    else:
        table = (fdf.groupby([compare, factor], observed=True)["HTN_Flag"]
                    .agg(Patients="size", HTN_Rate="mean").reset_index())
        table["HTN_Rate"] = (table["HTN_Rate"] * 100).round(1)
        fig = px.line(table, x=compare, y="HTN_Rate", color=factor, markers=True,
                      hover_data={"Patients": True},
                      labels={compare: FACTORS[compare], factor: FACTORS[factor],
                              "HTN_Rate": "Patients with hypertension (%)"},
                      title=f"Hypertension by {FACTORS[factor].lower()}, within each "
                            f"{FACTORS[compare].lower()} group")
        fig.update_layout(yaxis_range=[0, 100], xaxis_type="category")
        st.plotly_chart(fig, width="stretch")
        st.markdown(f"Each line is a **{FACTORS[factor].lower()}** group. If the lines keep the same "
                    f"order across every **{FACTORS[compare].lower()}** group, the pattern is not "
                    "simply explained by that second factor.")
        small = table[table["Patients"] < MIN_GROUP_SIZE]
        if not small.empty:
            st.warning(f"{len(small)} of the {len(table)} points are based on fewer than "
                       f"{MIN_GROUP_SIZE} patients and are unreliable. Hover to see group sizes.",
                       icon="⚠️")

    with st.expander("Show the numbers"):
        st.dataframe(table, hide_index=True, width="stretch")

    st.markdown("---")
    st.subheader("Clinical measurements")
    measure = st.selectbox("Compare a measurement between patients with and without hypertension",
                           [m for m in MEASUREMENTS if m != "Age"], format_func=MEASUREMENTS.get)
    fig = px.box(fdf, x="Hypertension", y=measure, color="Hypertension",
                 color_discrete_map=HTN_COLOURS,
                 labels={measure: MEASUREMENTS[measure], "Hypertension": "Hypertension"},
                 title=f"{MEASUREMENTS[measure]}: without vs with hypertension")
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, width="stretch")
    med = fdf.groupby("Hypertension", observed=True)[measure].median()
    if {"No", "Yes"}.issubset(med.index):
        st.markdown(f"Median **{med['No']:.1f}** without hypertension vs **{med['Yes']:.1f}** with "
                    "hypertension. The boxes overlap, so this describes groups, not individuals.")


# ---------------------------------------------------------------------------
# Page 3: Key findings (always uses all 5,000 patients)
# ---------------------------------------------------------------------------
elif page == "Key findings":
    st.title("Key findings")
    show_disclaimer()
    st.caption("These findings use all 5,000 patients, so they match the analysis notebook.")

    tabs = st.tabs(["Age & gender", "Salt & activity", "Risks add up",
                    "Family history", "Elevated BP", "Smoking & age"])

    with tabs[0]:
        table = (df.groupby(["Age_Group", "Gender"], observed=True)["HTN_Flag"].mean() * 100
                 ).round(1).reset_index(name="HTN_Rate")
        fig = px.line(table, x="Age_Group", y="HTN_Rate", color="Gender", markers=True,
                      text="HTN_Rate", color_discrete_map=GENDER_COLOURS,
                      labels={"Age_Group": "Age group", "HTN_Rate": "Patients with hypertension (%)"},
                      title="Hypertension rises with age, and men are higher at every age")
        fig.update_traces(textposition="top center")
        fig.update_layout(yaxis_range=[0, 100])
        st.plotly_chart(fig, width="stretch")
        st.markdown("""
- **Age is the strongest factor:** 13.8% at 18–29 rising to 63.2% at 70+.
- **Men are higher at every age**, but the gap narrows from 2.5× (18–29) to 1.2× (70+).

**For practice:** younger men may not see themselves as at risk; women's rates catch up after 60.
""")

    with tabs[1]:
        adjust = st.toggle("Adjust for age",
                           help="Recalculates each group's rate as if it had the same age mix as the "
                                "whole clinic, so differences are not caused by age.")
        left, right = st.columns(2)
        for column, factor in ((left, "Salt_Intake"), (right, "Physical_Activity")):
            rates = age_adjusted_rates(df, factor)
            y = "Age_adjusted_rate" if adjust else "Crude_rate"
            fig = px.bar(rates, x=factor, y=y, text=y,
                         labels={factor: FACTORS[factor], y: "Patients with hypertension (%)"},
                         title=FACTORS[factor] + (" (age-adjusted)" if adjust else ""))
            fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside",
                              marker_color=HTN_COLOURS["Yes"])
            fig.update_layout(yaxis_range=[0, 100])
            column.plotly_chart(fig, width="stretch")
        st.markdown("""
- **Salt** has the strongest lifestyle link (18.3% → 53.9%), and **age adjustment does not change it**.
- **Sedentary** patients are older, so the activity gap shrinks after adjustment, but **about 80% of it
  remains** (about 2.1 times higher than active patients).

**For practice:** salt reduction and increased activity are the most promising lifestyle messages.
""")

    with tabs[2]:
        heat = (df.pivot_table(index="Age_Group", columns="Lifestyle_Risk_Group", values="HTN_Flag",
                               aggfunc="mean", observed=True) * 100).round(1)
        heat.columns = [str(c) for c in heat.columns]
        heat.index = [str(i) for i in heat.index]
        fig = px.imshow(heat, text_auto=".0f", color_continuous_scale="Reds", aspect="auto",
                        labels={"x": "Number of lifestyle risk factors", "y": "Age group",
                                "color": "Hypertension (%)"},
                        title="Hypertension (%) by age and number of lifestyle risk factors")
        fig.update_xaxes(type="category")
        fig.update_yaxes(type="category")
        st.plotly_chart(fig, width="stretch")
        st.markdown("""
Risk factors counted: high salt, sedentary, current smoker, heavy alcohol, high stress.

- Each extra risk factor is linked to a higher rate: **16.9% (none) → 63.4% (4 or more)**.
- Age and lifestyle combine: from **3%** (18–29, no risks) to **88%** (60–69, 3 risks).
- Cells with 4+ risk factors at age 60+ contain only 9 patients each and are unreliable.

**For practice:** counting a patient's risk factors is a simple way to prioritise lifestyle support.
""")

    with tabs[3]:
        fig, _ = rate_bar_chart(df, "Family_History_HTN", "Hypertension by family history")
        st.plotly_chart(fig, width="stretch")
        st.markdown("""
- Patients with a family history: **44.3% vs 29.9%**, and the gap appears **in every age group**
  (even 19.8% vs 10.9% at 18–29).

**For practice:** family history is quick to ask about and supports earlier, more regular BP checks.
""")

    with tabs[4]:
        profile = df.groupby("BP_Category", observed=True).agg(
            two_plus=("Lifestyle_Risk_Score", lambda s: (s >= 2).mean() * 100)).round(1).reset_index()
        fig = px.bar(profile, x="BP_Category", y="two_plus", text="two_plus", color="BP_Category",
                     color_discrete_map=BP_COLOURS,
                     labels={"BP_Category": "", "two_plus": "Patients with 2+ lifestyle risks (%)"},
                     title="Patients with Elevated BP already share the lifestyle of hypertensive patients")
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_layout(showlegend=False, yaxis_range=[0, 100])
        st.plotly_chart(fig, width="stretch")
        st.markdown("""
- **537 patients have Elevated BP**: not yet hypertensive, but **54%** have two or more lifestyle risks,
  similar to Stage 1 patients (56%) and well above patients with normal BP (35.5%).

**For practice:** this is the clearest **prevention** group. Note that this is a snapshot, so it cannot
show whether these patients go on to develop hypertension.
""")

    with tabs[5]:
        rates = age_adjusted_rates(df, "Smoking_Status").melt(
            id_vars="Smoking_Status", var_name="Measure", value_name="Rate")
        rates["Measure"] = rates["Measure"].map({"Crude_rate": "Unadjusted",
                                                 "Age_adjusted_rate": "Age-adjusted"})
        fig = px.bar(rates, x="Smoking_Status", y="Rate", color="Measure", barmode="group",
                     text="Rate", color_discrete_map={"Unadjusted": "#BAB0AC",
                                                      "Age-adjusted": HTN_COLOURS["Yes"]},
                     labels={"Smoking_Status": "Smoking status", "Rate": "Patients with hypertension (%)",
                             "Measure": ""},
                     title="Age changes the smoking picture")
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_layout(yaxis_range=[0, 100])
        st.plotly_chart(fig, width="stretch")
        st.markdown("""
- Unadjusted, **former** smokers look worst, but they are about **10 years older**.
- After adjusting for age, the expected order appears: **never < former < current**.

**For practice:** simple comparisons can mislead; age should always be considered.
""")


# ---------------------------------------------------------------------------
# Page 4: About & limitations
# ---------------------------------------------------------------------------
else:
    st.title("About this app")
    show_disclaimer()
    st.markdown("""
### Purpose
This app helps GPs and practice nurses **understand which factors are linked to hypertension in the
clinic's patient population**, to support education and the planning of screening and lifestyle advice.

### How to use it
- **Population overview:** who the patients are, and how the data was prepared.
- **Explore patterns:** choose a factor, optionally compare it within another factor, and use the
  sidebar to focus on particular patients.
- **Key findings:** the most important patterns from the analysis, with what they mean for practice.

### What this app is not
It is **not a diagnostic or prediction tool**. It shows rates across **groups** of patients; groups
overlap heavily, so no factor can tell whether an individual patient has hypertension. Clinical
decisions should follow NICE guidance (NG136) and repeated blood pressure measurement.

### Limitations of the data
- A **single snapshot** (cross-sectional): patterns are associations, not causes.
- **One blood pressure reading** per patient; diagnosis normally uses repeated or ambulatory readings.
- Lifestyle information (salt, activity, alcohol, stress) is **self-reported**.
- **27% of alcohol answers are missing** and are shown as "Unknown".
- Only **age** is adjusted for in the Key findings; other factors may still overlap.
- Results describe **this clinic's population** and may not apply elsewhere.

### Limitations of the app
- Very small filtered groups give unreliable percentages; the app warns when a group has fewer than
  30 patients.
- Charts show percentages with hypertension, not individual risk.

### References
- NHS England (2023) *High blood pressure (hypertension)*.
- NICE (2019) *Hypertension in adults: diagnosis and management* (NG136).
- NICE (2025) *Overweight and obesity management* (NG246).
- WHO (2006) *Definition and diagnosis of diabetes mellitus and intermediate hyperglycaemia*.
- WHO (2011) *Waist circumference and waist–hip ratio*.

---
Developed by **Bhavani Sankar Chandu (st20373232)** for CMP7005 Programming for Data Analysis.
""")
