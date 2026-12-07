import streamlit as st
import pandas as pd
import spacy
import re

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)   

from transformers import (
    pipeline,
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)

from langchain_core.runnables import RunnableLambda

from database.save_reviews import save_review
from database.view_reviews import get_saved_reviews



# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="AI-Powered Customer Feedback Analysis",

    layout="wide"
)


st.markdown("""
<style>

/* Main Background */
.stApp {
    background-color: #0B1020;
    color: #E5E7EB;
}

/* Headings */
h1, h2, h3 {
    color: #C4B5FD !important;
}

/* Paragraphs */
p, label, span {
    color: #E5E7EB;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #151B32;
}

/* Metric Cards */
[data-testid="stMetric"] {
    background-color: #1C2541;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #6D5DFB;
}

/* Buttons */
.stButton > button {
    background-color: #7C3AED;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
    font-weight: bold;
}

.stButton > button:hover {
    background-color: #6D28D9;
    color: white;
    border: 1px solid #A78BFA;
}

/* Input Fields */
.stTextInput input,
.stNumberInput input {
    background-color: #1C2541;
    color: white;
    border-radius: 8px;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid #6D5DFB;
    border-radius: 10px;
}

/* Dividers */
hr {
    border-color: #374151;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# SIDEBAR NAVIGATION
# ==================================================

page = st.sidebar.radio(
    "Navigate to",
    [
        "Dashboard",
        "Review Analysis",
        "Aspect Detection",
        "PostgreSQL Database",
        "Model Evaluation",
        "AI Feedback Summary"
    ]
)









# ==================================================
# 2. LOAD ROBERTA SENTIMENT MODEL
# ==================================================

@st.cache_resource
def load_sentiment_model():

    return pipeline(
        "sentiment-analysis",
        model="cardiffnlp/twitter-roberta-base-sentiment-latest"
    )


try:
    sentiment_model = load_sentiment_model()

except Exception as e:
    st.error(f"RoBERTa model loading failed: {e}")
    st.stop()


# ==================================================
# 3. LOAD SPACY
# ==================================================

try:

    nlp = spacy.load("en_core_web_sm")

except OSError:

    st.error(
        "SpaCy English model is not installed.\n\n"
        "Run this command in the terminal:\n"
        "python -m spacy download en_core_web_sm"
    )

    st.stop()


# ==================================================
# 4. LOAD LANGCHAIN SUMMARIZATION MODEL
# ==================================================

@st.cache_resource
def load_summarization_model():

    model_name = "sshleifer/distilbart-cnn-12-6"

    tokenizer = AutoTokenizer.from_pretrained(
        model_name
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name
    )

    def generate_summary(text):

        inputs = tokenizer(
            text,
            return_tensors="pt",
            max_length=1024,
            truncation=True
        )

        summary_ids = model.generate(
            **inputs,
            max_new_tokens=100,
            num_beams=4,
            do_sample=False
        )

        summary = tokenizer.decode(
            summary_ids[0],
            skip_special_tokens=True
        )

        return summary

    summary_chain = RunnableLambda(
        generate_summary
    )

    return summary_chain


# ==================================================
# 5. PROJECT TITLE
# ==================================================

st.title(
    "AI-Powered Aspect-Based Customer Feedback Analysis"
)

st.write(
    "This system analyzes e-commerce customer reviews "
    "using Natural Language Processing (NLP), "
    "RoBERTa and LangChain."
)

st.divider()


# ==================================================
# 6. LOAD DATASET
# ==================================================

try:

    data = pd.read_csv(
        "dataset/reviews.csv"
    )

except FileNotFoundError:

    st.error("reviews.csv was not found.")

    st.code("dataset/reviews.csv")

    st.stop()


# ==================================================
# 7. FIND REVIEW COLUMN
# ==================================================

possible_review_columns = [
    "Review Text",
    "ReviewText",
    "review_text",
    "review",
    "Review",
    "text",
    "Text"
]

review_column = None

for column in possible_review_columns:

    if column in data.columns:

        review_column = column

        break


if review_column is None:

    st.error("Review text column not found.")

    st.write(data.columns.tolist())

    st.stop()


# ==================================================
# 8. DATA PREPROCESSING
# ==================================================

data[review_column] = (
    data[review_column]
    .fillna("")
    .astype(str)
)

data = data[
    data[review_column].str.strip() != ""
]

data = data.drop_duplicates(
    subset=[review_column]
)

data["Cleaned Review"] = (
    data[review_column]
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

data = data.reset_index(drop=True)


# ==================================================

# ==================================================
# 11. ASPECT DEFINITIONS
# ==================================================

aspect_keywords = {

    "Fabric / Material": [
        "fabric", "material", "cloth", "cotton",
        "silk", "silky", "wool", "polyester",
        "texture", "smooth", "rough", "linen",
        "knit", "stretchy"
    ],

    "Size / Fit": [
        "size", "fit", "fitting", "tight",
        "loose", "small", "large", "length",
        "short", "long", "oversized", "slim",
        "baggy", "true to size"
    ],

    "Design / Style": [
        "design", "style", "color", "colour",
        "pattern", "look", "beautiful", "fashion",
        "print", "sleeve", "neckline", "stylish"
    ],

    "Quality": [
        "quality", "durable", "durability",
        "poor", "excellent", "stitching",
        "seam", "damage", "defect", "fade",
        "well made"
    ],

    "Comfort": [
        "comfortable", "comfort", "soft",
        "scratchy", "uncomfortable", "cozy",
        "breathable", "itchy", "easy to wear"
    ],

    "Price / Value": [
        "price", "cost", "expensive",
        "cheap", "value", "money", "worth",
        "affordable", "overpriced"
    ]
}


# ==================================================
# 12. ASPECT EXTRACTION
# ==================================================

def extract_aspects(text):

    text_lower = text.lower()

    detected_aspects = []

    for aspect, keywords in aspect_keywords.items():

        for keyword in keywords:

            pattern = r"\b" + re.escape(keyword) + r"\b"

            if re.search(pattern, text_lower):

                detected_aspects.append(aspect)

                break

    return detected_aspects


# ==================================================
# 13. EXTRACT ASPECT-RELATED TEXT
# ==================================================

def get_aspect_text(text, aspect):

    keywords = aspect_keywords[aspect]

    sentences = re.split(
        r"(?<=[.!?])\s+",
        text.strip()
    )

    relevant_sentences = []

    for sentence in sentences:

        sentence_lower = sentence.lower()

        for keyword in keywords:

            pattern = r"\b" + re.escape(keyword) + r"\b"

            if re.search(pattern, sentence_lower):

                relevant_sentences.append(sentence)

                break

    if relevant_sentences:

        return " ".join(relevant_sentences)

    return text


# ==================================================
# 14. ROBERTA SENTIMENT ANALYSIS
# ==================================================

def get_aspect_sentiment(text, aspect):

    aspect_text = get_aspect_text(
        text,
        aspect
    )

    result = sentiment_model(
        aspect_text[:512]
    )[0]

    sentiment = result["label"].capitalize()

    confidence = round(
        result["score"] * 100,
        2
    )

    return sentiment, confidence, aspect_text


# ==================================================


# ==================================================
# PAGE CONTENT
# ==================================================


if page == "Dashboard":
    # 9. DATASET OVERVIEW
    # ==================================================

    st.subheader("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Total Reviews",
            len(data)
        )

    with col2:

        if "Rating" in data.columns:

            average_rating = data["Rating"].mean()

            st.metric(
                "Average Rating",
                f"{average_rating:.2f}"
            )

        else:

            st.metric(
                "Average Rating",
                "N/A"
            )

    with col3:

        st.metric(
            "Columns",
            len(data.columns)
        )


        # ==================================================
    # DASHBOARD OVERVIEW
    # ==================================================

    # ==================================================
    # DASHBOARD OVERVIEW
    # ==================================================

    if page == "Dashboard":

        st.title("Dashboard Overview")

        st.write(
            "Overview of customer reviews and product ratings."
        )

        total_reviews = len(data)

        average_rating = (
            data["Rating"].mean()
            if "Rating" in data.columns else 0
        )

        if "Rating" in data.columns:

            positive_reviews = (data["Rating"] >= 4).sum()
            negative_reviews = (data["Rating"] <= 2).sum()
            neutral_reviews = (data["Rating"] == 3).sum()

        else:
            positive_reviews = 0
            negative_reviews = 0
            neutral_reviews = 0

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Reviews", total_reviews)
        col2.metric("Positive Reviews", positive_reviews)
        col3.metric("Negative Reviews", negative_reviews)
        col4.metric("Neutral Reviews", neutral_reviews)

        st.metric(
            "Average Customer Rating",
            f"{average_rating:.2f}/5"
        )

    # ==================================================
    # CUSTOMER REVIEW ANALYTICS
    # ==================================================

    st.divider()

    st.header("Customer Review Analytics")

    if "Rating" in data.columns:

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Customer Rating Distribution")

            rating_counts = (
                data["Rating"]
                .value_counts()
                .sort_index()
            )

            st.bar_chart(rating_counts)

        with col2:
            st.subheader("Customer Sentiment Distribution")

            sentiment_counts = pd.Series({
                "Positive": positive_reviews,
                "Neutral": neutral_reviews,
                "Negative": negative_reviews
            })

            st.bar_chart(sentiment_counts)

    else:
        st.warning("Rating information is unavailable.")


    # ==================================================
    # 10. DISPLAY CUSTOMER DATASET
    # ==================================================

    with st.expander("View Customer Reviews Dataset"):

        st.dataframe(
            data.head(100),
            use_container_width=True
        )

    # 26. PROJECT PIPELINE
    # ==================================================

    st.divider()

    st.subheader("Project Pipeline")

    st.write(
        "Public Dataset → Data Preprocessing → "
        "SpaCy NLP Processing → Aspect Extraction → "
        "RoBERTa Sentiment Analysis → "
        "PostgreSQL Database Storage → "
        "LangChain Summarization → "
        "Streamlit Dashboard"
    )


    # ==================================================


elif page == "Review Analysis":
    # 15. NLP REVIEW ANALYSIS
    # ==================================================

    st.subheader("NLP Review Analysis")

    if data.empty:

        st.warning("No customer reviews available.")

        st.stop()


    review_number = st.number_input(
        "Select Review Number",
        min_value=0,
        max_value=len(data) - 1,
        value=0,
        step=1
    )

    selected_review = data.iloc[
        int(review_number)
    ]["Cleaned Review"]


    st.write("### Customer Review")

    st.info(selected_review)


    # ==================================================
    # 16. SPACY NLP PROCESSING
    # ==================================================

    doc = nlp(selected_review)

    important_words = []

    for token in doc:

        if token.pos_ in ["NOUN", "PROPN", "ADJ"]:

            if not token.is_stop and not token.is_punct:

                important_words.append(token.text)


    important_words = list(
        dict.fromkeys(important_words)
    )

    # 19. NLP EXTRACTED WORDS
    # ==================================================

    with st.expander("View NLP Extracted Words"):

        if important_words:

            st.write(important_words)

        else:

            st.write("No important words detected.")

    # 20. CUSTOMER RATING
    # ==================================================

    if "Rating" in data.columns:

        st.subheader("Customer Rating")

        rating = data.iloc[
            int(review_number)
        ]["Rating"]

        st.metric(
            "Rating",
            rating
        )


elif page == "Aspect Detection":
    if data.empty:
        st.warning("No customer reviews available.")
    else:
        st.subheader("Aspect Detection and Sentiment Analysis")
        review_number = st.number_input(
            "Select Review Number",
            min_value=0,
            max_value=len(data) - 1,
            value=0,
            step=1,
            key="aspect_review_number"
        )
        selected_review = data.iloc[int(review_number)]["Cleaned Review"]
        st.write("### Customer Review")
        st.info(selected_review)

        # 17. ASPECT DETECTION AND SENTIMENT
        # ==================================================

        detected_aspects = extract_aspects(
            selected_review
        )

        st.write("### Detected Product Aspects")


        if detected_aspects:

            results = []

            for aspect in detected_aspects:

                sentiment, confidence, aspect_text = (
                    get_aspect_sentiment(
                        selected_review,
                        aspect
                    )
                )

                results.append({

                    "Aspect": aspect,

                    "Relevant Review Text": aspect_text,

                    "Sentiment": sentiment,

                    "Confidence (%)": confidence

                })


            result_df = pd.DataFrame(results)

            st.dataframe(
                result_df,
                use_container_width=True,
                hide_index=True
            )


            # ==================================================
            # 18. SAVE ANALYSIS TO POSTGRESQL
            # ==================================================

            st.divider()

            st.subheader("Save Analysis to PostgreSQL")

            st.write(
                "Save detected aspects and their sentiment "
                "results into the PostgreSQL database."
            )

            if st.button("Save Analysis to PostgreSQL"):

                saved_count = 0
                duplicate_count = 0

                for _, row in result_df.iterrows():

                    success = save_review(
                        review_text=selected_review,
                        aspect=row["Aspect"],
                        sentiment=row["Sentiment"],
                        confidence=row["Confidence (%)"]
                    )

                    if success:
                        saved_count += 1
                    else:
                        duplicate_count += 1

                if saved_count > 0:

                    st.success(
                        f"Successfully saved {saved_count} "
                        "aspect results to PostgreSQL!"
                    )

                if duplicate_count > 0:

                    st.info(
                        f"{duplicate_count} records were not inserted. "
                        "They may already exist or a database error occurred. "
                        "Check the terminal if necessary."
                    )


        else:

            st.warning(
                "No predefined product aspect was detected."
            )


elif page == "PostgreSQL Database":
    # 21. POSTGRESQL DATABASE DASHBOARD
    # ==================================================

    st.divider()

    st.title("PostgreSQL Database Dashboard")

    st.write(
        "View and analyze saved customer feedback records."
    )

    if st.button("Refresh Database Records"):
        st.rerun()


    try:

        saved_data = get_saved_reviews()

    except Exception as e:

        saved_data = pd.DataFrame()

        st.error(f"Database retrieval failed: {e}")


    if not saved_data.empty:

        total_records = len(saved_data)

        positive_count = (
            saved_data["sentiment"] == "Positive"
        ).sum()

        negative_count = (
            saved_data["sentiment"] == "Negative"
        ).sum()

        neutral_count = (
            saved_data["sentiment"] == "Neutral"
        ).sum()


        # DATABASE METRICS

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Records", total_records)

        col2.metric("Positive", positive_count)

        col3.metric("Negative", negative_count)

        col4.metric("Neutral", neutral_count)


        # ==================================================
        # 22. SEARCH AND FILTER
        # ==================================================

        st.divider()

        st.subheader("Search and Filter Customer Feedback")


        search_text = st.text_input(
            "Search Customer Reviews",
            placeholder="Enter a keyword..."
        )


        aspect_options = ["All"] + sorted(
            saved_data["aspect"]
            .dropna()
            .unique()
            .tolist()
        )


        selected_aspect = st.selectbox(
            "Filter by Product Aspect",
            aspect_options
        )


        sentiment_options = [
            "All",
            "Positive",
            "Negative",
            "Neutral"
        ]


        selected_sentiment = st.selectbox(
            "Filter by Sentiment",
            sentiment_options
        )


        # APPLY FILTERS

        filtered_data = saved_data.copy()


        if search_text:

            filtered_data = filtered_data[
                filtered_data["review_text"].str.contains(
                    search_text,
                    case=False,
                    na=False
                )
            ]


        if selected_aspect != "All":

            filtered_data = filtered_data[
                filtered_data["aspect"] == selected_aspect
            ]


        if selected_sentiment != "All":

            filtered_data = filtered_data[
                filtered_data["sentiment"] == selected_sentiment
            ]


        st.write(
            f"Matching records: {len(filtered_data)}"
        )


        st.dataframe(
            filtered_data,
            use_container_width=True,
            hide_index=True
        )


        # ==================================================
        # 23. SENTIMENT DISTRIBUTION
        # ==================================================

        st.divider()

        st.subheader("Sentiment Distribution")

        sentiment_chart = (
            saved_data["sentiment"]
            .value_counts()
        )

        st.bar_chart(sentiment_chart)


        # ==================================================
        # 24. ASPECT-WISE SENTIMENT
        # ==================================================

        st.subheader("Aspect-wise Sentiment Analysis")

        aspect_chart = pd.crosstab(
            saved_data["aspect"],
            saved_data["sentiment"]
        )

        st.bar_chart(aspect_chart)


    else:

        st.info(
            "No customer analysis records found in PostgreSQL yet."
        )


    # ==================================================


elif page == "Model Evaluation":
    # MODEL EVALUATION
    # ==================================================

    st.divider()

    st.header("RoBERTa Model Evaluation")

    st.write(
        "Evaluate the RoBERTa sentiment model "
        "using customer ratings as reference labels."
    )

    if "Rating" in data.columns:

        evaluation_data = data[
            data["Rating"].notna()
            & (data["Cleaned Review"].str.strip() != "")
        ].copy()

        evaluation_data["Actual Sentiment"] = evaluation_data[
            "Rating"
        ].apply(
            lambda x: (
                "Negative" if x <= 2
                else "Neutral" if x == 3
                else "Positive"
            )
        )

        if not evaluation_data.empty:

            evaluation_size = st.slider(
                "Select number of reviews for evaluation",
                min_value=1,
                max_value=min(100, len(evaluation_data)),
                value=min(20, len(evaluation_data))
            )

            if st.button("Evaluate RoBERTa Model"):

                sample_data = evaluation_data.sample(
                    n=evaluation_size,
                    random_state=42
                )

                actual_labels = []
                predicted_labels = []

                progress = st.progress(0)

                for i, (_, row) in enumerate(sample_data.iterrows()):

                    result = sentiment_model(
                        row["Cleaned Review"][:512]
                    )[0]

                    predicted = result["label"].lower()

                    if "negative" in predicted:
                        predicted = "Negative"
                    elif "neutral" in predicted:
                        predicted = "Neutral"
                    elif "positive" in predicted:
                        predicted = "Positive"
                    else:
                        continue

                    actual_labels.append(row["Actual Sentiment"])
                    predicted_labels.append(predicted)

                    progress.progress((i + 1) / evaluation_size)

                if actual_labels:

                    labels = ["Negative", "Neutral", "Positive"]

                    accuracy = accuracy_score(
                        actual_labels, predicted_labels
                    )

                    precision = precision_score(
                        actual_labels,
                        predicted_labels,
                        labels=labels,
                        average="macro",
                        zero_division=0
                    )

                    recall = recall_score(
                        actual_labels,
                        predicted_labels,
                        labels=labels,
                        average="macro",
                        zero_division=0
                    )

                    f1 = f1_score(
                        actual_labels,
                        predicted_labels,
                        labels=labels,
                        average="macro",
                        zero_division=0
                    )

                    col1, col2, col3, col4 = st.columns(4)

                    col1.metric("Accuracy", f"{accuracy * 100:.2f}%")
                    col2.metric("Precision", f"{precision * 100:.2f}%")
                    col3.metric("Recall", f"{recall * 100:.2f}%")
                    col4.metric("F1-Score", f"{f1 * 100:.2f}%")

                    st.subheader("Confusion Matrix")

                    cm = confusion_matrix(
                        actual_labels,
                        predicted_labels,
                        labels=labels
                    )

                    cm_df = pd.DataFrame(
                        cm,
                        index=labels,
                        columns=labels
                    )

                    st.dataframe(cm_df)

                    st.subheader("Classification Report")

                    report = classification_report(
                        actual_labels,
                        predicted_labels,
                        labels=labels,
                        zero_division=0
                    )

                    st.text(report)

                    st.info(
                        "Note: Customer ratings are used as proxy "
                        "sentiment labels. These metrics are approximate "
                        "and are not based on manually verified labels."
                    )

        else:
            st.warning("No valid reviews available for evaluation.")

    else:
        st.warning("Rating column is missing from the dataset.")            


    # ==================================================


elif page == "AI Feedback Summary":
    # 25. LANGCHAIN CUSTOMER FEEDBACK SUMMARY
    # ==================================================

    st.divider()

    st.subheader(
        "AI-Powered Customer Feedback Summary"
    )

    st.write(
        "Generate a short summary of customer opinions "
        "using LangChain and the DistilBART model."
    )


    number_of_reviews = st.slider(
        "Select number of reviews to summarize",
        min_value=5,
        max_value=50,
        value=10
    )


    if st.button("Generate Customer Feedback Summary"):

        selected_reviews = (
            data["Cleaned Review"]
            .head(number_of_reviews)
            .tolist()
        )

        review_text = " ".join(
            selected_reviews
        )

        if not review_text.strip():

            st.warning(
                "No reviews available for summarization."
            )

        else:

            try:

                with st.spinner(
                    "Analyzing customer feedback..."
                ):

                    summary_chain = load_summarization_model()

                    summary = summary_chain.invoke(
                        review_text
                    )


                st.success(
                    "Customer Feedback Summary Generated!"
                )

                st.write(
                    "### Customer Feedback Summary"
                )

                st.info(summary)


            except Exception as e:

                st.error(
                    f"Summary generation failed: {e}"
                )


    # ==================================================



# 27. FOOTER
# ==================================================

st.caption(
    "AI-Powered Aspect-Based Customer Feedback Analysis | "
    "Python | Pandas | SpaCy | RoBERTa | "
    "LangChain | PostgreSQL | Streamlit"
)