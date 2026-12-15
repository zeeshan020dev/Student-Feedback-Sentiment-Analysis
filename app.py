import json
import re
from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="Student Feedback Sentiment Analysis",
    page_icon="🎓",
    layout="centered",
)

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
ARTIFACT_DIR = BASE_DIR / "Artifacts"
DEVICE = torch.device("cpu")


class BasicRNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, padding_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=padding_idx
        )
        self.rnn = nn.RNN(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            nonlinearity="tanh",
        )
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x, lengths):
        embedded = self.embedding(x)
        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, hidden = self.rnn(packed)
        return self.fc(hidden[-1]).squeeze(1)


class LSTMModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, padding_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=padding_idx
        )
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x, lengths):
        embedded = self.embedding(x)
        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, (hidden, _) = self.lstm(packed)
        return self.fc(hidden[-1]).squeeze(1)


def tokenize(text):
    # Keep preprocessing identical to the training notebook.
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?|[^\w\s]", str(text).lower())


def encode_text(text, vocabulary, max_length, unknown_index, padding_index):
    tokens = tokenize(text)
    token_ids = [vocabulary.get(token, unknown_index) for token in tokens]
    token_ids = token_ids[:max_length]
    sequence_length = len(token_ids)

    # The packed RNN/LSTM requires a sequence length of at least one.
    if sequence_length == 0:
        token_ids = [unknown_index]
        sequence_length = 1

    token_ids += [padding_index] * (max_length - len(token_ids))
    return (
        torch.tensor([token_ids], dtype=torch.long, device=DEVICE),
        torch.tensor([sequence_length], dtype=torch.long),
    )


@st.cache_resource
def load_models_and_assets():
    config_path = ARTIFACT_DIR / "config.json"
    vocabulary_path = ARTIFACT_DIR / "vocabulary.json"

    required_files = [
        config_path,
        vocabulary_path,
        MODEL_DIR / "rnn_model.pth",
        MODEL_DIR / "lstm_model.pth",
    ]
    missing = [str(path.relative_to(BASE_DIR)) for path in required_files if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required project files: " + ", ".join(missing))

    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)
    with vocabulary_path.open("r", encoding="utf-8") as file:
        vocabulary = json.load(file)

    vocab_size = int(config["vocab_size"])
    embedding_dim = int(config["embedding_dim"])
    hidden_dim = int(config["hidden_dim"])
    padding_index = int(config["padding_index"])

    rnn_model = BasicRNN(vocab_size, embedding_dim, hidden_dim, padding_index)
    lstm_model = LSTMModel(vocab_size, embedding_dim, hidden_dim, padding_index)

    # These are state_dict files produced by the training notebook.
    rnn_state = torch.load(MODEL_DIR / "rnn_model.pth", map_location=DEVICE, weights_only=True)
    lstm_state = torch.load(MODEL_DIR / "lstm_model.pth", map_location=DEVICE, weights_only=True)

    rnn_model.load_state_dict(rnn_state)
    lstm_model.load_state_dict(lstm_state)
    rnn_model.eval()
    lstm_model.eval()

    return rnn_model, lstm_model, vocabulary, config


def predict_sentiment(text, model, vocabulary, config):
    input_ids, lengths = encode_text(
        text,
        vocabulary,
        int(config["max_length"]),
        int(config["unknown_index"]),
        int(config["padding_index"]),
    )

    with torch.inference_mode():
        logit = model(input_ids, lengths)
        positive_score = torch.sigmoid(logit).item()

    label = "Positive" if positive_score >= 0.5 else "Negative"
    score = positive_score if label == "Positive" else 1.0 - positive_score
    return label, score, positive_score


st.title("🎓 Student Feedback Sentiment Analysis")
st.caption("Compare Basic RNN and LSTM models trained with PyTorch.")

st.write(
    "Enter a student feedback comment to estimate its sentiment using the "
    "trained deep learning models."
)

try:
    rnn_model, lstm_model, vocabulary, config = load_models_and_assets()
except Exception as error:
    st.error(f"The application could not load its model files: {error}")
    st.stop()

model_choice = st.selectbox(
    "Select a model",
    ["Compare both models", "Basic RNN", "LSTM"],
)

feedback = st.text_area(
    "Student feedback",
    placeholder="Example: The teachers explain concepts clearly and support students.",
    height=140,
    max_chars=2000,
)

if st.button("Analyze sentiment", type="primary", use_container_width=True):
    if not feedback.strip():
        st.warning("Enter some feedback before running the analysis.")
    else:
        selected_models = []
        if model_choice in ("Compare both models", "Basic RNN"):
            selected_models.append(("Basic RNN", rnn_model))
        if model_choice in ("Compare both models", "LSTM"):
            selected_models.append(("LSTM", lstm_model))

        columns = st.columns(len(selected_models))
        for column, (name, model) in zip(columns, selected_models):
            label, score, positive_score = predict_sentiment(
                feedback, model, vocabulary, config
            )
            with column:
                st.subheader(name)
                if label == "Positive":
                    st.success(f"Predicted sentiment: {label}")
                else:
                    st.error(f"Predicted sentiment: {label}")
                st.metric("Model score", f"{score * 100:.1f}%")
                st.progress(max(0.0, min(1.0, score)))
                st.caption(f"Positive-class score: {positive_score * 100:.1f}%")

        st.caption(
            "Scores are sigmoid outputs, not calibrated probabilities. "
            "This is an academic prototype and should not be used for "
            "high-stakes decisions."
        )

with st.expander("About this project"):
    st.markdown(
        """
        - **Task:** Binary sentiment classification of student feedback.
        - **Models:** Basic Recurrent Neural Network (RNN) and Long Short-Term Memory (LSTM).
        - **Framework:** PyTorch.
        - **Preprocessing:** Lowercase regex tokenization, training vocabulary,
          unknown-token handling, truncation and padding.
        - **Model files:** The trained state dictionaries and vocabulary/configuration
          artifacts from the project repository.

        The models were trained and evaluated on a relatively small,
        third-party student-feedback dataset. Predictions may be inaccurate,
        especially for ambiguous or out-of-domain comments.
        """
    )

st.divider()
st.header("📚 Project Resources")
st.write("Use the links below to review the dataset, implementation, report, slides, and presentation.")

st.markdown(
    """
    **Dataset**
    - [Cleaned dataset – Hugging Face](https://huggingface.co/datasets/Hannes111/student_feedback_sentiment)
    - [Original dataset – Kaggle](https://www.kaggle.com/datasets/brarajit18/student-feedback-dataset)

    **Project documentation**
    - [GitHub repository and source code](https://github.com/zeeshan020dev/Student-Feedback-Sentiment-Analysis)
    - [Project report (Google Docs)](https://docs.google.com/document/d/1uOZLt-zUA0BO6PqeOgyBRK_NrZeBK5ER/edit)
    - [Presentation slides (Google Slides)](https://docs.google.com/presentation/d/1JK7QG_PFaplS1WlS2VgxWAHRrOncKccz/edit)
    - [Narrated project presentation (YouTube)](https://youtu.be/jtD0_CvUVTA)
    """
)

st.caption(
    "Dataset disclosure: this project uses a public third-party dataset; "
    "the feedback was not personally collected by the author."
)
st.caption("Student Feedback Sentiment Analysis | Academic Deep Learning Project")
