# Student Feedback Sentiment Analysis: Basic RNN vs LSTM

A deep learning project comparing a **Basic Recurrent Neural Network (RNN)** and a **Long Short-Term Memory (LSTM)** model for binary sentiment classification of student feedback.

The models classify feedback as:
- **Negative** (label: 0)
- **Positive** (label: 1)

Both models are implemented in PyTorch and trained from random initialization.

## 1. Project Objectives

- Apply recurrent neural networks to a natural language processing task.
- Implement and train a Basic RNN and an LSTM.
- Preprocess and tokenize student feedback.
- Compare both models using the same training, validation, and test splits.
- Evaluate performance using accuracy, precision, recall, F1-scores, and confusion matrices.

## 2. Problem Statement

Student feedback can provide useful insight into teaching, facilities, and learning experiences. Manually reviewing large volumes of comments can be time-consuming.

This project explores an educational prototype that automatically classifies textual student feedback as positive or negative and compares two recurrent neural network architectures.

## 3. Dataset

The project uses a third-party student feedback dataset:

- **Cleaned dataset:** [Hannes111/student_feedback_sentiment – Hugging Face](https://huggingface.co/datasets/Hannes111/student_feedback_sentiment)
- **Original dataset:** [Student Feedback Dataset – Kaggle](https://www.kaggle.com/datasets/brarajit18/student-feedback-dataset)

The notebook expects a CSV file named `student_feedback_sentiment.csv` with the required text and sentiment fields. The CSV is **not included** in this repository; download it from the dataset source and upload it when prompted by the notebook.

### Preprocessing

The notebook:
- Retains positive and negative records and excludes neutral records.
- Removes empty, invalid, and duplicate records.
- Converts sentiment labels to binary values.
- Builds the vocabulary using training data only.
- Tokenizes and pads text sequences.

The dataset is public/third-party data, not feedback personally collected by the author. Check the dataset's licence and terms, and provide appropriate attribution before redistributing it.

## 4. Models and Methodology

### Basic RNN

The Basic RNN processes tokens sequentially and uses a recurrent hidden state to represent information from the sequence.

### LSTM

The LSTM uses input, forget, and output gates to manage information over a sequence and learn longer-term dependencies.

### Shared experimental setup

Both models use:
- The same cleaned dataset and stratified **70% training / 15% validation / 15% test** split.
- The same vocabulary and sequence preprocessing.
- Randomly initialized embeddings and recurrent layers; no pretrained language model.
- Embedding dimension: 64.
- Hidden dimension: 64.
- Maximum sequence length: 80.
- Batch size: 32.
- Adam optimizer with learning rate 0.001.
- `BCEWithLogitsLoss` with positive-class weighting.
- Early stopping/checkpoint selection based on validation macro F1.
- Packed sequences to avoid processing padded positions as real tokens.

The random seed is 42. See [Artifacts/config.json](Artifacts/config.json) for the saved configuration.

## 5. Results

The reported evaluation uses a held-out test set of **77 examples**: 20 negative and 57 positive.

### Model comparison

| Metric | Basic RNN | LSTM |
|---|---:|---:|
| Accuracy | 76.62% | 77.92% |
| Positive precision | 86.79% | 84.48% |
| Positive recall | 80.70% | 85.96% |
| Positive F1-score | 83.64% | 85.22% |
| Macro F1-score | 71.36% | 70.81% |
| Weighted F1-score | 77.26% | 77.74% |
| Observed training time | 2.83 s | 1.72 s |

Training times are observations from the recorded run, not general performance benchmarks.

### Confusion matrices

Rows represent actual labels and columns represent predicted labels. The label order is negative, positive.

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

### Interpretation

The LSTM achieved slightly higher accuracy and positive-class recall/F1. The Basic RNN achieved higher positive precision and macro F1. Both models had difficulty identifying negative feedback, and the difference in overall performance is small. These results do not establish that LSTM will outperform Basic RNN on other datasets.

The metrics are also based on a relatively small test set, so they should be interpreted cautiously. The full recorded metrics are available in [Artifacts/metrics.json](Artifacts/metrics.json), and the confusion matrices and training curves are in the [Results](Results/) directory.

## 6. Repository Structure

The following reflects the files currently committed to this repository. Folder capitalization matters on case-sensitive systems.

```text
Student-Feedback-Sentiment-Analysis/
│
├── app.py
├── notebook/
│   └── Student_Feedback_Sentiment_RNN_LSTM.ipynb
│
├── models/
│   ├── rnn_model.pth
│   └── lstm_model.pth
│
├── Artifacts/
│   ├── vocabulary.json
│   ├── config.json
│   └── metrics.json
│
├── Results/
│   ├── confusion_matrices.png
│   ├── rnn_training_curves.png
│   └── lstm_training_curves.png
│
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
└── .gitattributes
```

### Key files

- **app.py:** Streamlit inference interface for testing either trained model or comparing both models.
- **Notebook:** preprocessing, model definitions, training, evaluation, prediction examples, and artifact generation.
- **models/:** saved PyTorch state-dictionary weights for the RNN and LSTM.
- **Artifacts/vocabulary.json:** token-to-index vocabulary used by the trained models.
- **Artifacts/config.json:** model and preprocessing configuration.
- **Artifacts/metrics.json:** recorded test metrics.
- **Results/:** confusion matrix and separate training-curve plots.

The committed model weights, vocabulary, configuration, metrics, and plots are the saved outputs from the recorded experiment. When rerunning the notebook, it creates a `student_feedback_project/` working directory and packages its generated outputs into `student_feedback_project_artifacts.zip`; those generated files are not automatically written into the repository's root-level folders.

## 7. Run and Deploy the Web Application

The repository includes a Streamlit application that loads the committed RNN/LSTM weights, vocabulary, and model configuration. It uses the same tokenizer and sequence encoding as the training notebook.

### Run locally

```bash\npip install -r requirements.txt\nstreamlit run app.py\n```

### Deploy with Streamlit Community Cloud

Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) using the GitHub account that can access this repository.
Select **Create app** and choose `zeeshan020dev/Student-Feedback-Sentiment-Analysis`.
Set the branch to `main` (or the repository's default branch) and the main file path to `app.py`. 
Select **Deploy** and wait for the dependencies and model files to load.
The deployed application is available at [Student Feedback Sentiment Analysis – Streamlit](https://student-feedback-sentiment-analysis.streamlit.app/).
The app runs inference on CPU and does not require the training CSV. The model weights and preprocessing artifacts must remain in the repository at their documented paths.

## 10. Project Verification Resources

The following public links provide the dataset sources, implementation, written report, presentation slides, and narrated walkthrough.

### Dataset
- [Cleaned student feedback sentiment dataset – Hugging Face](https://huggingface.co/datasets/Hannes111/student_feedback_sentiment)
- [Original Student Feedback Dataset – Kaggle](https://www.kaggle.com/datasets/brarajit18/student-feedback-dataset)

### Project deliverables
- [GitHub repository and source code](https://github.com/zeeshan020dev/Student-Feedback-Sentiment-Analysis)
- [Project report – Google Docs](https://docs.google.com/document/d/1uOZLt-zUA0BO6PqeOgyBRK_NrZeBK5ER/edit)
- [Presentation slides – Google Slides](https://docs.google.com/presentation/d/1JK7QG_PFaplS1WlS2VgxWAHRrOncKccz/edit)
- [Narrated project presentation – YouTube](https://youtu.be/jtD0_CvUVTA)
- [Live Streamlit application](https://student-feedback-sentiment-analysis.streamlit.app/)

**Dataset disclosure:** The project uses a public third-party dataset. The feedback was not personally collected by the author. Access to the Google Docs and Slides deliverables depends on their Google Drive sharing permissions.

## 8. Installation and Notebook Execution

### Requirements

- Python 3.10 or later
- pip
- Google Colab or Jupyter Notebook
- The dataset CSV file

### Clone the repository

```bash
git clone https://github.com/zeeshan020dev/Student-Feedback-Sentiment-Analysis.git
cd Student-Feedback-Sentiment-Analysis
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the notebook

Open `notebook/Student_Feedback_Sentiment_RNN_LSTM.ipynb` in Google Colab or Jupyter Notebook. Run the cells in order and upload `student_feedback_sentiment.csv` when prompted.

The notebook trains both models, evaluates them on the held-out test set, displays predictions, saves model weights and supporting outputs in its working directory, and creates a ZIP archive of the generated artifacts.

## 9. Limitations

- The dataset is relatively small and imbalanced.
- Sentiment labels may be subjective or ambiguous.
- Performance on this test set may not generalize to other institutions or feedback sources.
- The models are educational prototypes and have not been validated for production use or high-stakes institutional decisions.
- The repository does not include the source CSV; users must obtain it from the linked dataset source and comply with its terms.

## 11. Technologies

- Python
- PyTorch
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Google Colab / Jupyter Notebook

## 12. Author

Click the box below to visit the author's GitHub profile and explore more projects, open-source work, and contributions.

<table>
  <tbody>
    <tr>
      <td align="center" valign="top" width="220px">
        <a href="https://github.com/zeeshan020dev">
          <img src="https://github.com/zeeshan020dev.png?size=100" width="100px;" alt="Muhammad Zeeshan Islam"/>
          <br />
          <sub><b>Muhammad&nbsp;Zeeshan&nbsp;Islam</b></sub>
        </a>
        <br />
        <a href="https://github.com/zeeshan020dev" title="GitHub Profile">💻</a>
        <a href="https://github.com/zeeshan020dev" title="Documentation">📖</a>
      </td>
    </tr>
  </tbody>
</table>

