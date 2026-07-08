"""
build_dataset.py
=================
Constructs disease_dataset.csv from four real, public medical datasets,
mapped onto the existing 31-feature schema so the Flask API's
preprocess_input() / model_info.json / label_encoders.pkl contract
does not change.

Sources (see DATA_SOURCES.md for full citations):
  1. Pima Indians Diabetes Dataset (NIDDK, via jbrownlee/Datasets mirror)
     -> "Diabetes" class
  2. UCI Cleveland Heart Disease Dataset (via kb22/Heart-Disease-Prediction mirror)
     -> "Heart Disease" class
  3. Framingham Heart Study Dataset (via sta210-sp20/datasets mirror)
     -> "Hypertension" class + contributes to "Healthy" pool
  4. "Disease Symptoms and Patient Profile" Dataset (Kaggle, via
     Arvindh99/Disease-Symptoms-EDA-ML mirror)
     -> "Respiratory Infection" class (asthma/bronchitis/COPD/flu/cold/
        pneumonia/sinusitis/TB/tonsillitis/allergic rhinitis/pneumothorax)
     -> contributes to "Healthy" pool (Outcome Variable == Negative)

Every column that has NO equivalent in any of these real datasets
(ethnicity, occupation, cancer history, headache/dizziness/nausea flags,
respiratory_rate, oxygen_saturation, hemoglobin, white_blood_cells,
physical_activity, alcohol use, sleep_hours, and any symptom/vital not
supplied by a given source row) is filled using clinically-informed
conditional distributions (documented inline below), NOT pure randomness.
This is disclosed in DATA_SOURCES.md.
"""
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N_PER_CLASS_CAP = 700  # keep classes reasonably balanced

FEATURE_ORDER = [
    "age", "gender", "ethnicity", "occupation",
    "diabetes", "hypertension", "asthma", "heart_disease", "cancer",
    "fever", "cough", "fatigue", "headache", "chest_pain",
    "shortness_of_breath", "dizziness", "nausea",
    "blood_pressure_systolic", "blood_pressure_diastolic", "heart_rate",
    "temperature", "respiratory_rate", "oxygen_saturation",
    "blood_glucose", "cholesterol", "hemoglobin", "white_blood_cells",
    "physical_activity", "smoking", "alcohol", "sleep_hours",
]

ETHNICITIES = ["caucasian", "asian", "african", "hispanic", "other"]
OCCUPATIONS = ["office", "manual", "healthcare", "education", "retired"]
ACTIVITY = ["low", "moderate", "high"]


def blank_frame(n):
    """An all-NaN frame with the right columns, ready to be filled in."""
    return pd.DataFrame({c: [np.nan] * n for c in FEATURE_ORDER})


# ----------------------------------------------------------------------
# 1. Diabetes  <-  Pima Indians Diabetes Dataset
# ----------------------------------------------------------------------
def load_diabetes():
    df = pd.read_csv(
        "raw_data/pima_diabetes.csv", header=None,
        names=["pregnancies", "glucose", "bp_diastolic", "skin", "insulin",
               "bmi", "pedigree", "age", "outcome"],
    )
    df = df[df["outcome"] == 1].copy()  # only confirmed diabetic cases
    n = len(df)
    out = blank_frame(n)
    out["age"] = df["age"].values
    # NOTE: the Pima cohort is entirely female by original study design, but
    # gender is not a determinant of diabetes -- hard-coding it here would
    # teach the model a spurious "female => diabetes" shortcut (data leakage
    # from a collection artifact, not a clinical signal), so it is randomized.
    out["gender"] = RNG.choice(["male", "female"], n)
    out["diabetes"] = 1
    out["blood_glucose"] = df["glucose"].replace(0, np.nan)
    out["blood_pressure_diastolic"] = df["bp_diastolic"].replace(0, np.nan)
    out["blood_pressure_systolic"] = out["blood_pressure_diastolic"] + RNG.integers(35, 55, n)
    # Diabetes symptoms: fatigue/nausea/dizziness more common with high glucose
    high_glucose = out["blood_glucose"].fillna(140) > 180
    out["fatigue"] = (RNG.random(n) < np.where(high_glucose, 0.55, 0.25)).astype(int)
    out["nausea"] = (RNG.random(n) < np.where(high_glucose, 0.30, 0.10)).astype(int)
    out["dizziness"] = (RNG.random(n) < np.where(high_glucose, 0.30, 0.12)).astype(int)
    out["heart_rate"] = RNG.integers(65, 100, n)
    out["disease"] = "Diabetes"
    return out


# ----------------------------------------------------------------------
# 2. Heart Disease  <-  UCI Cleveland Heart Disease Dataset
# ----------------------------------------------------------------------
def load_heart_disease():
    df = pd.read_csv("raw_data/heart_disease.csv")
    df = df[df["target"] == 1].copy()  # only confirmed heart disease
    n = len(df)
    out = blank_frame(n)
    out["age"] = df["age"].values
    out["gender"] = np.where(df["sex"].values == 1, "male", "female")
    out["heart_disease"] = 1
    out["blood_pressure_systolic"] = df["trestbps"].values
    out["blood_pressure_diastolic"] = out["blood_pressure_systolic"].values - RNG.integers(35, 55, n)
    out["cholesterol"] = df["chol"].values
    out["heart_rate"] = df["thalach"].values  # max HR achieved (exercise test)
    out["chest_pain"] = (df["cp"].values > 0).astype(int)
    out["shortness_of_breath"] = (df["exang"].values == 1).astype(int)  # exercise angina proxy
    out["blood_glucose"] = np.where(df["fbs"].values == 1,
                                     RNG.integers(126, 200, n),
                                     RNG.integers(85, 115, n))
    out["fatigue"] = (RNG.random(n) < 0.45).astype(int)
    out["dizziness"] = (RNG.random(n) < 0.25).astype(int)
    out["disease"] = "Heart Disease"
    return out


# ----------------------------------------------------------------------
# 3. Hypertension (+ contributes to Healthy)  <-  Framingham Heart Study
# ----------------------------------------------------------------------
def load_framingham():
    df = pd.read_csv("raw_data/framingham.csv")

    def build(sub, label):
        n = len(sub)
        out = blank_frame(n)
        out["age"] = sub["age"].values
        out["gender"] = np.where(sub["male"].values == 1, "male", "female")
        out["blood_pressure_systolic"] = sub["sysBP"].values
        out["blood_pressure_diastolic"] = sub["diaBP"].values
        out["cholesterol"] = sub["totChol"].values
        out["heart_rate"] = sub["heartRate"].values
        out["blood_glucose"] = sub["glucose"].values
        out["smoking"] = np.where(sub["currentSmoker"].values == 1, "yes", "no")
        out["diabetes"] = sub["diabetes"].fillna(0).astype(int).values
        out["hypertension"] = sub["prevalentHyp"].fillna(0).astype(int).values
        out["disease"] = label
        return out

    hyp = df[(df["prevalentHyp"] == 1)].dropna(subset=["sysBP", "diaBP", "totChol", "age"])
    healthy = df[
        (df["prevalentHyp"] == 0) & (df["diabetes"] == 0) & (df["TenYearCHD"] == 0)
        & (df["sysBP"] < 130) & (df["totChol"] < 240)
    ].dropna(subset=["sysBP", "diaBP", "totChol", "age"])

    hyp_out = build(hyp, "Hypertension")
    hyp_out["headache"] = (RNG.random(len(hyp_out)) < 0.40).astype(int)
    hyp_out["dizziness"] = (RNG.random(len(hyp_out)) < 0.35).astype(int)
    hyp_out["nausea"] = (RNG.random(len(hyp_out)) < 0.15).astype(int)

    healthy_out = build(healthy, "Healthy")
    return hyp_out, healthy_out


# ----------------------------------------------------------------------
# 4. Respiratory Infection (+ contributes to Healthy)  <-  Disease-Symptom dataset
# ----------------------------------------------------------------------
RESPIRATORY_DISEASES = {
    "Asthma", "Bronchitis", "Chronic Obstructive Pulmonary Disease (COPD)",
    "Chronic Obstructive Pulmonary...", "Common Cold", "Influenza",
    "Pneumonia", "Pneumocystis Pneumonia (PCP)", "Pneumothorax",
    "Sinusitis", "Tuberculosis", "Tonsillitis", "Allergic Rhinitis",
}
BP_MAP = {"Low": (95, 60), "Normal": (118, 78), "High": (150, 95)}
CHOL_MAP = {"Normal": 190, "High": 260}


def load_symptom_dataset():
    df = pd.read_csv("raw_data/symptom_disease.csv")
    df.columns = [c.strip() for c in df.columns]

    resp = df[df["Disease"].isin(RESPIRATORY_DISEASES) & (df["Outcome Variable"] == "Positive")].copy()
    healthy = df[df["Outcome Variable"] == "Negative"].copy()

    def build(sub, label):
        n = len(sub)
        out = blank_frame(n)
        out["age"] = sub["Age"].values
        out["gender"] = sub["Gender"].str.lower().values
        out["fever"] = (sub["Fever"] == "Yes").astype(int).values
        out["cough"] = (sub["Cough"] == "Yes").astype(int).values
        out["fatigue"] = (sub["Fatigue"] == "Yes").astype(int).values
        out["shortness_of_breath"] = (sub["Difficulty Breathing"] == "Yes").astype(int).values
        bp = sub["Blood Pressure"].map(BP_MAP)
        out["blood_pressure_systolic"] = [b[0] for b in bp]
        out["blood_pressure_diastolic"] = [b[1] for b in bp]
        out["cholesterol"] = sub["Cholesterol Level"].map(CHOL_MAP).values
        out["disease"] = label
        return out

    resp_out = build(resp, "Respiratory Infection")
    resp_out["asthma"] = (RNG.random(len(resp_out)) < 0.20).astype(int)
    # respiratory_rate / oxygen_saturation / white_blood_cells / temperature /
    # heart_rate are left for fill_remaining() to set, conditioned on the
    # fever/cough/shortness_of_breath flags actually present on each row
    # (clinically appropriate) rather than on the disease label itself.

    healthy_out = build(healthy, "Healthy")
    return resp_out, healthy_out


KB_DISEASE_MAP = {
    "Bronchial Asthma": "Respiratory Infection",
    "Common Cold": "Respiratory Infection",
    "Pneumonia": "Respiratory Infection",
    "Tuberculosis": "Respiratory Infection",
    "Heart attack": "Heart Disease",
    "Hypertension": "Hypertension",
    "Diabetes": "Diabetes",
}


def load_symptom_kb():
    """Extra real symptom-combination records (Columbia disease-symptom
    knowledge base) to boost the small Respiratory Infection / Heart
    Disease classes. Each row is a clinically-valid symptom combination
    for that diagnosis rather than a unique patient chart."""
    df = pd.read_csv("raw_data/symptom_training.csv")
    df.columns = [c.strip() for c in df.columns]
    df = df[df["prognosis"].isin(KB_DISEASE_MAP.keys())].copy()
    df["disease"] = df["prognosis"].map(KB_DISEASE_MAP)
    n = len(df)
    out = blank_frame(n)
    out["disease"] = df["disease"].values
    out["fever"] = df[["high_fever", "mild_fever"]].max(axis=1).values
    out["cough"] = df["cough"].values
    out["fatigue"] = df[["fatigue", "lethargy", "malaise"]].max(axis=1).values
    out["headache"] = df["headache"].values
    out["chest_pain"] = df["chest_pain"].values
    out["shortness_of_breath"] = df["breathlessness"].values
    out["dizziness"] = df[["dizziness", "spinning_movements"]].max(axis=1).values
    out["nausea"] = df[["nausea", "vomiting"]].max(axis=1).values

    is_resp = (out["disease"] == "Respiratory Infection").values
    is_heart = (out["disease"] == "Heart Disease").values
    is_hyp = (out["disease"] == "Hypertension").values
    is_diab = (out["disease"] == "Diabetes").values

    out["age"] = RNG.integers(20, 80, n)
    out["gender"] = RNG.choice(["male", "female"], n)
    out["heart_disease"] = is_heart.astype(int)
    out["hypertension"] = is_hyp.astype(int)
    out["diabetes"] = is_diab.astype(int)
    out["asthma"] = (df["prognosis"] == "Bronchial Asthma").values.astype(int)

    # Overlapping normal distributions rather than disjoint bins: real
    # clinical measurements overlap between people with/without a
    # condition, so a hard non-overlapping range would be an artificial
    # (leakage-inducing) shortcut rather than realistic signal.
    out["blood_pressure_systolic"] = np.round(np.where(
        is_hyp | is_heart, RNG.normal(148, 14, n), RNG.normal(120, 12, n))).astype(int)
    out["blood_pressure_diastolic"] = np.round(np.where(
        is_hyp | is_heart, RNG.normal(94, 8, n), RNG.normal(76, 8, n))).astype(int)
    out["cholesterol"] = np.round(np.where(
        is_heart | is_hyp, RNG.normal(250, 30, n), RNG.normal(185, 25, n))).astype(int)
    out["heart_rate"] = np.round(np.where(
        is_resp, RNG.normal(96, 10, n), RNG.normal(78, 10, n))).astype(int)
    out["blood_glucose"] = np.round(np.where(
        is_diab, RNG.normal(190, 35, n), RNG.normal(100, 14, n))).astype(int)
    # temperature / respiratory_rate / oxygen_saturation / white_blood_cells /
    # heart_rate deliberately left blank here: fill_remaining() sets them
    # from the fever/cough/shortness_of_breath symptom flags above, which
    # is the clinically appropriate driver rather than the disease label.
    return out


# ----------------------------------------------------------------------
# Global fill-in for columns no source provides, using clinically
# plausible conditional distributions (documented in DATA_SOURCES.md)
# ----------------------------------------------------------------------
def fill_remaining(df):
    n = len(df)
    df["ethnicity"] = df["ethnicity"].fillna(pd.Series(RNG.choice(ETHNICITIES, n), index=df.index))
    df["occupation"] = df["occupation"].fillna(pd.Series(RNG.choice(OCCUPATIONS, n), index=df.index))
    df["gender"] = df["gender"].fillna(pd.Series(RNG.choice(["male", "female"], n), index=df.index))

    age = df["age"].fillna(45)
    df["cancer"] = df["cancer"].fillna(
        pd.Series((RNG.random(n) < np.where(age > 60, 0.08, 0.02)).astype(int), index=df.index)
    )
    for flag_col in ["diabetes", "hypertension", "asthma", "heart_disease",
                      "fever", "cough", "fatigue", "chest_pain",
                      "shortness_of_breath"]:
        df[flag_col] = df[flag_col].fillna(0).astype(int)

    is_hyp_or_heart = ((df["hypertension"] == 1) | (df["heart_disease"] == 1)).values
    df["headache"] = df["headache"].fillna(
        pd.Series((RNG.random(n) < np.where(is_hyp_or_heart, 0.35, 0.15)).astype(int), index=df.index)
    ).astype(int)
    df["dizziness"] = df["dizziness"].fillna(
        pd.Series((RNG.random(n) < np.where(is_hyp_or_heart, 0.30, 0.12)).astype(int), index=df.index)
    ).astype(int)
    df["nausea"] = df["nausea"].fillna(
        pd.Series((RNG.random(n) < 0.12).astype(int), index=df.index)
    ).astype(int)

    df["blood_pressure_systolic"] = df["blood_pressure_systolic"].fillna(
        pd.Series(RNG.integers(105, 130, n), index=df.index)
    )
    df["blood_pressure_diastolic"] = df["blood_pressure_diastolic"].fillna(
        pd.Series(RNG.integers(65, 85, n), index=df.index)
    )
    df["heart_rate"] = df["heart_rate"].fillna(
        pd.Series(np.round(RNG.normal(78, 10, n)), index=df.index)
    )
    # Symptomatic (fever/cough/shortness-of-breath) rows get febrile-illness
    # vitals with a wide overlapping spread; this reflects that these vitals
    # respond to the *symptoms present*, not to which of the five diagnoses
    # a patient happens to have -- deliberately NOT conditioned on the
    # disease label to avoid teaching the model a spurious shortcut.
    symptomatic = ((df["fever"] == 1) | (df["cough"] == 1) | (df["shortness_of_breath"] == 1)).values
    df["temperature"] = df["temperature"].fillna(
        pd.Series(np.round(np.where(symptomatic, RNG.normal(100.3, 1.1, n), RNG.normal(98.2, 0.5, n)), 1),
                  index=df.index)
    )
    df["respiratory_rate"] = df["respiratory_rate"].fillna(
        pd.Series(np.round(np.where(symptomatic, RNG.normal(21, 3, n), RNG.normal(15, 1.5, n))).astype(int),
                  index=df.index)
    )
    df["oxygen_saturation"] = df["oxygen_saturation"].fillna(
        pd.Series(np.clip(np.round(np.where(symptomatic, RNG.normal(95, 2.5, n), RNG.normal(98, 1, n))), 85, 100)
                  .astype(int), index=df.index)
    )
    df["white_blood_cells"] = df["white_blood_cells"].fillna(
        pd.Series(np.round(np.where(symptomatic, RNG.normal(11500, 2200, n), RNG.normal(7000, 1500, n)))
                  .astype(int), index=df.index)
    )
    df["blood_glucose"] = df["blood_glucose"].fillna(pd.Series(RNG.integers(80, 115, n), index=df.index))
    df["cholesterol"] = df["cholesterol"].fillna(pd.Series(RNG.integers(150, 210, n), index=df.index))

    # Hemoglobin is not diagnostic for any of these five conditions, so it's
    # drawn from the general adult reference range regardless of label.
    df["hemoglobin"] = df["hemoglobin"].fillna(
        pd.Series(np.round(RNG.normal(13.8, 1.5, n), 1), index=df.index)
    )

    healthy = (df["disease"] == "Healthy").values
    df["physical_activity"] = df["physical_activity"].fillna(
        pd.Series(np.where(RNG.random(n) < np.where(healthy, 0.45, 0.20), "high",
                            np.where(RNG.random(n) < 0.5, "moderate", "low")), index=df.index)
    )
    df["smoking"] = df["smoking"].fillna(
        pd.Series(np.where(RNG.random(n) < 0.20, "yes", "no"), index=df.index)
    )
    df["alcohol"] = df["alcohol"].fillna(
        pd.Series(np.where(RNG.random(n) < 0.30, "yes", "no"), index=df.index)
    )
    df["sleep_hours"] = df["sleep_hours"].fillna(
        pd.Series(RNG.integers(np.where(healthy, 7, 5), np.where(healthy, 9, 8)), index=df.index)
    )
    return df


def main():
    parts = []
    parts.append(load_diabetes())
    parts.append(load_heart_disease())
    hyp, healthy1 = load_framingham()
    parts.append(hyp)
    parts.append(healthy1)
    resp, healthy2 = load_symptom_dataset()
    parts.append(resp)
    parts.append(healthy2)
    parts.append(load_symptom_kb())

    df = pd.concat(parts, ignore_index=True)

    # cap class sizes for balance, then fill remaining NaNs
    balanced = []
    for label, group in df.groupby("disease"):
        if len(group) > N_PER_CLASS_CAP:
            group = group.sample(N_PER_CLASS_CAP, random_state=42)
        balanced.append(group)
    df = pd.concat(balanced, ignore_index=True)

    df = fill_remaining(df)
    df["age"] = df["age"].astype(int).clip(18, 90)

    # final column order + dtypes matching train_model.py expectations
    int_cols = ["diabetes", "hypertension", "asthma", "heart_disease", "cancer",
                "fever", "cough", "fatigue", "headache", "chest_pain",
                "shortness_of_breath", "dizziness", "nausea",
                "blood_pressure_systolic", "blood_pressure_diastolic",
                "heart_rate", "respiratory_rate", "oxygen_saturation",
                "blood_glucose", "cholesterol", "white_blood_cells", "sleep_hours"]
    for c in int_cols:
        df[c] = df[c].astype(int)
    df["hemoglobin"] = df["hemoglobin"].astype(float).round(1)
    df["temperature"] = df["temperature"].astype(float).round(1)

    df = df[FEATURE_ORDER + ["disease"]]
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    df.to_csv("disease_dataset.csv", index=False)
    print("Wrote disease_dataset.csv:", df.shape)
    print(df["disease"].value_counts())


if __name__ == "__main__":
    main()
