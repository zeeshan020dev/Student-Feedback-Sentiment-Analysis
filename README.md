# Student Feedback Sentiment Analysis: Basic RNN vs LSTM

A deep learning-based Natural Language Processing (NLP) project comparing **Basic Recurrent Neural Network (RNN)** and **Long Short-Term Memory (LSTM)** architectures for binary sentiment classification of student feedback.

The models classify student feedback into two sentiment categories:

- Positive
- Negative

## 1. Project Overview and Objectives

This project explores the application of deep learning and recurrent neural networks to sentiment analysis of student feedback.

The primary objective is to develop and compare two recurrent neural network architectures, Basic RNN and LSTM, to identify sentiment patterns in textual feedback.

### Objectives

- Understand the application of Recurrent Neural Networks in NLP.
- Implement a Basic RNN for sentiment classification.
- Implement an LSTM model and compare its performance with Basic RNN.
- Preprocess and tokenize textual student feedback.
- Evaluate both models using standard classification metrics.
- Understand the differences between simple recurrent architectures and LSTM networks.

## 2. Problem Statement

Student feedback provides valuable information about educational experiences, teaching quality, and institutional performance.

However, manually analyzing large amounts of textual feedback can be time-consuming.

This project investigates how deep learning models can automatically classify student feedback into positive and negative sentiment categories.

The goal is to build an educational sentiment-classification prototype and compare the performance of Basic RNN and LSTM models on an unseen test dataset.

## 3. Dataset Information

The project uses a publicly available student feedback dataset.

**Cleaned dataset source:**  
[Student Feedback Sentiment Dataset – Hugging Face](https://huggingface.co/datasets/Hannes111/student_feedback_sentiment)

**Original dataset source:**  
[Student Feedback Dataset – Kaggle](https://www.kaggle.com/datasets/brarajit18/student-feedback-dataset)

### Dataset Preprocessing

The notebook expects the following CSV file:

`student_feedback_sentiment.csv`

The dataset contains textual feedback and sentiment labels. During preprocessing:

- Positive and negative sentiment records are retained.
- Neutral sentiment records are excluded.
- Empty and invalid records are removed.
- Duplicate records are excluded.
- Sentiment labels are converted into binary numerical values.

### Sentiment Classes

| Sentiment | Numerical Label |
|---|---:|
| Negative | 0 |
| Positive | 1 |

**Note:** This is a third-party dataset, not personally collected student feedback. The dataset is not included in this repository. Download it from the original source and follow its licensing and attribution requirements before redistribution.

## 4. Deep Learning Architectures

This project implements two recurrent neural network architectures using **PyTorch**.

### 4.1 Basic Recurrent Neural Network (RNN)

A Basic RNN processes sequential text data by maintaining a hidden state that carries information from previous time steps.

It is used as the baseline architecture for the sentiment-classification task.

### 4.2 Long Short-Term Memory (LSTM)

LSTM is a recurrent neural network architecture designed to capture longer-term dependencies in sequential data.

It uses specialized gates to control the flow of information and help address the vanishing gradient problem associated with traditional RNNs.

### Model Workflow

1. Load and preprocess the student feedback dataset.
2. Convert text into tokens.
3. Build a vocabulary using training data only.
4. Convert textual feedback into numerical sequences.
5. Pad sequences and prepare PyTorch datasets.
6. Split the dataset into training, validation, and testing sets.
7. Train the Basic RNN and LSTM models.
8. Select the best model checkpoints using validation macro F1-score.
9. Evaluate both models on the same held-out test set.
10. Compare their classification performance.

### Experimental Configuration

- Binary sentiment classification.
- Stratified dataset split: 70% training, 15% validation, and 15% testing.
- Same data splits and vocabulary for both models.
- Randomly initialized embeddings and recurrent layers.
- No pretrained language model.
- `BCEWithLogitsLoss` with positive-class weighting.
- Packed sequences to prevent padding from affecting the final recurrent state.
- Best checkpoint selected using validation macro F1-score.

### Technologies Used

- Python
- PyTorch
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Google Colab
- Jupyter Notebook

## 5. Model Evaluation Results

Both models were evaluated using the same held-out test dataset containing **77 examples**:

- Negative: 20
- Positive: 57

### 5.1 Overall Performance

| Metric | Basic RNN | LSTM |
|---|---:|---:|
| Accuracy | 76.62% | 77.92% |
| Positive Precision | 86.79% | 84.48% |
| Positive Recall | 80.70% | 85.96% |
| Positive F1-Score | 83.64% | 85.22% |
| Macro F1-Score | 71.36% | 70.81% |
| Weighted F1-Score | 77.26% | 77.74% |
| Observed Training Time | 2.83 s | 1.72 s |

### 5.2 Classification Report

**Basic RNN**

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Negative | 0.54 | 0.65 | 0.59 |
| Positive | 0.87 | 0.81 | 0.84 |

**LSTM**

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Negative | 0.58 | 0.55 | 0.56 |
| Positive | 0.84 | 0.86 | 0.85 |

### 5.3 Confusion Matrices

Rows represent actual labels (negative, positive), while columns represent predicted labels (negative, positive).

**Basic RNN**

```text
[[13  7]
 [11 46]]
```

**LSTM**

```text
[[11  9]
 [ 8 49]]
```

### 5.4 Performance Analysis

The LSTM achieved slightly higher test accuracy (77.92%) compared with Basic RNN (76.62%).

It also achieved higher positive-class recall and F1-score. However, Basic RNN achieved slightly higher positive precision and macro F1-score.

Both models struggled to identify negative feedback accurately. Basic RNN correctly classified 13 out of 20 negative examples, while LSTM correctly classified 11.

Overall, LSTM performed slightly better on some evaluation metrics, but the difference between the two models was small. Neither model can be considered an unqualified winner.

## 6. Installation and Execution Instructions

### Prerequisites

- Python 3.10 or later
- pip
- Google Colab or Jupyter Notebook
- Internet connection to download the dataset

### Step 1: Clone the Repository

```bash
git clone https://github.com/zeeshan020dev/Student-Feedback-Sentiment-Analysis.git

cd Student-Feedback-Sentiment-Analysis
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Download the Dataset

Download the cleaned dataset from:

[Student Feedback Sentiment Dataset – Hugging Face](https://huggingface.co/datasets/Hannes111/student_feedback_sentiment)

Upload the CSV file named:

`student_feedback_sentiment.csv`

The notebook will prompt you to upload the dataset when running in Google Colab.

### Step 4: Run the Notebook

Open the notebook located in the `notebook` directory:

`notebook/Student_Feedback_Sentiment_RNN_LSTM.ipynb`

You can execute it using Google Colab or Jupyter Notebook.

Run all cells sequentially to preprocess the dataset, train both models, evaluate their performance, and generate the output artifacts.

### Step 5: Access the Trained Models and Artifacts

The project uses the following files:

**Trained Models**

- `models/basic_rnn.pth`
- `models/lstm.pth`

**Supporting Artifacts**

- `artifacts/vocabulary.json`
- `artifacts/config.json`

**Evaluation Results**

- `results/confusion_matrices.png`
- `results/training_curves.png`

These files are generated or saved through the completed notebook workflow. Their availability in the repository depends on committing the generated outputs.

## 7. Deployment Link

**Live Demo:** Coming soon.

The deployment will provide an interface for entering student feedback and viewing the predicted sentiment.

The trained model, vocabulary, and preprocessing configuration must be integrated into the inference application to ensure predictions use the same pipeline as the notebook.

## 8. Limitations and Disclaimer

This project is developed for educational and academic purposes only.

The dataset is relatively small and imbalanced, with fewer negative examples than positive examples in the test set.

The evaluation results should therefore be interpreted cautiously. The models have not been validated for production use or real-world institutional decision-making.

The observed training times are from individual runs and should not be treated as general performance benchmarks.

The models should be considered experimental prototypes rather than reliable automated evaluators of student feedback.

## Repository Structure

```text
Student-Feedback-Sentiment-Analysis/
│
├── notebook/
│   └── Student_Feedback_Sentiment_RNN_LSTM.ipynb
│
├── models/
│   ├── basic_rnn.pth
│   └── lstm.pth
│
├── artifacts/
│   ├── vocabulary.json
│   └── config.json
│
├── results/
│   ├── confusion_matrices.png
│   └── training_curves.png
│
├── README.md
├── requirements.txt
└── .gitignore
```

## Author

**Muhammad Zeeshan Islam**

- GitHub: [@zeeshan020dev](https://github.com/zeeshan020dev)
- Project Repository: [Student-Feedback-Sentiment-Analysis](https://github.com/zeeshan020dev/Student-Feedback-Sentiment-Analysis)

If you find this project useful, consider giving the repository a star.
