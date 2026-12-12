# Student Feedback Sentiment Analysis: Basic RNN vs LSTM

A deep-learning assignment comparing a Basic Recurrent Neural Network (RNN) and a Long Short-Term Memory (LSTM) model for binary sentiment classification of student feedback.

## Dataset and attribution

- Cleaned dataset: https://huggingface.co/datasets/Hannes111/student_feedback_sentiment
- Original Kaggle dataset: https://www.kaggle.com/datasets/brarajit18/student-feedback-dataset

The notebook expects `student_feedback_sentiment.csv`. It filters to positive and negative sentiment; neutral, empty, and duplicate records are excluded during preprocessing. This is a third-party dataset, not personally collected data. Check the dataset licence and terms before redistributing the CSV.

## Methodology

- Binary labels: negative = 0, positive = 1.
- Stratified split: 70% training, 15% validation, 15% test.
- Same splits and vocabulary for both models; vocabulary built from training text only.
- Randomly initialized embeddings and recurrent layers; no pretrained model.
- Packed sequences prevent padding from affecting the final recurrent state.
- PyTorch `BCEWithLogitsLoss` with positive-class weighting.
- Best checkpoint selected using validation macro F1.
- Final evaluation performed on the held-out test set.

## Test results

Reported notebook run: 77 test examples (20 negative, 57 positive).

| Metric | Basic RNN | LSTM |
|---|---:|---:|
| Accuracy | 76.62% | 77.92% |
| Positive precision | 86.79% | 84.48% |
| Positive recall | 80.70% | 85.96% |
| Positive F1 | 83.64% | 85.22% |
| Macro F1 | 71.36% | 70.81% |
| Weighted F1 | 77.26% | 77.74% |
| Observed training time | 2.83 s | 1.72 s |

### Confusion matrices

Rows are actual labels (negative, positive); columns are predicted labels (negative, positive).

Basic RNN:
```text
[[13  7]
 [11 46]]
```

LSTM:
```text
[[11  9]
 [ 8 49]]
```

## Interpretation and limitations

LSTM achieved slightly higher accuracy, positive recall, positive F1, and weighted F1. Basic RNN achieved slightly higher positive precision and macro F1. The difference is small; neither model is an unqualified winner.

Both models struggle to identify negative feedback. The test set is small and imbalanced (20 negative versus 57 positive examples), so results are an academic proof of concept, not evidence of production readiness. Training times are single-run observations and should not be generalized.

## Reproduce

1. Open the notebook in Google Colab.
2. Download the CSV from the cleaned dataset source above and upload `student_feedback_sentiment.csv` when prompted.
3. Run all cells from top to bottom.
4. The notebook saves weights, vocabulary, configuration, metrics, plots, and test predictions into an output folder and packages them for download.

## Current repository contents

The notebook and generated model artifacts still need to be committed from the completed Colab run. Do not present this repository as a complete reproducible release until those files are added.
