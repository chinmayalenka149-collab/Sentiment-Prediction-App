from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


DATA_FILE = Path(__file__).with_name("sentiment_dataset_dump.pkl")


@st.cache_data
def load_data() -> pd.DataFrame:
    df = joblib.load(DATA_FILE)

    if not isinstance(df, pd.DataFrame):
        raise TypeError("The saved file must contain a pandas DataFrame.")

    required_columns = {"Text", "Sentiment"}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Missing required column(s): {missing}")

    clean_df = df.loc[:, ["Text", "Sentiment"]].dropna()
    clean_df["Text"] = clean_df["Text"].astype(str).str.strip()
    clean_df["Sentiment"] = clean_df["Sentiment"].astype(str).str.strip()
    clean_df = clean_df[(clean_df["Text"] != "") & (clean_df["Sentiment"] != "")]

    return clean_df


@st.cache_resource
def train_model(df: pd.DataFrame) -> Pipeline:
    model = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
            (
                "classifier",
                LogisticRegression(max_iter=1000, class_weight="balanced"),
            ),
        ]
    )
    model.fit(df["Text"], df["Sentiment"])
    return model


st.set_page_config(page_title="Sentiment Prediction App", page_icon=":bar_chart:")
st.title("Sentiment Prediction App")
st.caption("Type a sentence or social post and predict its sentiment label.")

try:
    data = load_data()
    model = train_model(data)
except Exception as exc:
    st.error(f"Could not prepare the app: {exc}")
    st.stop()

text = st.text_area(
    "Text",
    placeholder="Example: I am excited about the weekend trip!",
    height=140,
)

if st.button("Predict", type="primary"):
    cleaned_text = text.strip()

    if not cleaned_text:
        st.warning("Please enter some text before predicting.")
    else:
        prediction = model.predict([cleaned_text])[0]
        st.success(f"Prediction Result: {prediction}")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba([cleaned_text])[0]
            labels = model.classes_
            top_results = (
                pd.DataFrame(
                    {"Sentiment": labels, "Confidence": probabilities * 100},
                )
                .sort_values("Confidence", ascending=False)
                .head(5)
            )
            st.dataframe(
                top_results,
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Confidence": st.column_config.ProgressColumn(
                        "Confidence",
                        format="%.1f%%",
                        min_value=0,
                        max_value=100,
                    )
                },
            )

with st.expander("Dataset summary"):
    st.write(f"Training examples: {len(data)}")
    st.write(f"Sentiment labels: {data['Sentiment'].nunique()}")
    st.dataframe(data.head(20), use_container_width=True, hide_index=True)
