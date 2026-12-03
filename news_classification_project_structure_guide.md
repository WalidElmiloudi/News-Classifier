# News Classification NLP Project --- Structure Guide

## 1. Project overview

This project builds a supervised text-classification system that assigns
a news article to one of four categories:

-   **World** --- international news
-   **Sports** --- sports news
-   **Business** --- business and financial news
-   **Sci/Tech** --- science and technology news

The project compares neural-network models using two embedding
approaches:

1.  **Keras Embedding** --- word vectors start with random values and
    are learned during supervised training.
2.  **Word2Vec** --- word vectors are first learned from the training
    text using CBOW or Skip-Gram, then used to initialize the
    classifier's embedding layer.

The final selected model is exposed through a Streamlit application.

This document explains the purpose of each directory and important file
in the proposed project structure. It is a guide to where code, data,
models, and results belong; it does not mean that every file already
contains implementation code.

------------------------------------------------------------------------

## 2. Complete project structure

``` text
news-classification-nlp/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_data_loading_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_keras_embedding.ipynb
│   ├── 04_word2vec.ipynb
│   └── 05_evaluation_comparison.ipynb
│
├── src/
│   ├── data/
│   │   ├── __init__.py
│   │   ├── load_data.py
│   │   └── split_data.py
│   │
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── cleaning.py
│   │   ├── tokenization.py
│   │   └── sequences.py
│   │
│   ├── embeddings/
│   │   ├── __init__.py
│   │   ├── keras_embedding.py
│   │   ├── word2vec.py
│   │   └── embedding_matrix.py
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── rnn.py
│   │   └── lstm.py
│   │
│   ├── training/
│   │   ├── __init__.py
│   │   └── train.py
│   │
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py
│   │   └── visualization.py
│   │
│   └── utils/
│       ├── __init__.py
│       ├── reproducibility.py
│       └── config.py
│
├── models/
│   ├── keras_embedding/
│   ├── word2vec/
│   └── best_model/
│
├── artifacts/
│   ├── tokenizer/
│   ├── label_encoder/
│   ├── embedding/
│   ├── config/
│   └── results/
│
├── app/
│   ├── app.py
│   └── components/
│
├── tests/
│   ├── test_preprocessing.py
│   ├── test_tokenization.py
│   └── test_inference.py
│
├── docs/
├── .gitignore
├── .env.example
├── README.md
├── requirements.txt
├── config.yaml
└── main.py
```

------------------------------------------------------------------------

## 3. Understanding the main directories

### `data/` --- datasets

This directory stores the data used by the project.

#### `data/raw/`

Contains the original dataset as downloaded from Hugging Face.

-   Keep the original data unchanged.
-   Do not manually clean or overwrite the original dataset.
-   This makes it possible to reproduce the preprocessing steps later.

#### `data/processed/`

Contains data produced after preparation, such as:

-   Cleaned text.
-   Training, validation, and test splits.
-   Processed labels.
-   Other intermediate datasets, if saving them is useful.

**Important:** Split the data carefully and fit preprocessing components
only on the training data where applicable. Do not use validation or
test data to train Word2Vec or fit the tokenizer. This helps prevent
data leakage.

### `notebooks/` --- experiments and exploration

Jupyter notebooks are used to explore the dataset, test ideas, visualize
results, and document experiments.

  -----------------------------------------------------------------------
  Notebook                            Responsibility
  ----------------------------------- -----------------------------------
  `01_data_loading_eda.ipynb`         Load AG News, inspect its
                                      structure, check missing values and
                                      duplicates, examine class balance,
                                      document lengths, frequent words,
                                      and word clouds.

  `02_preprocessing.ipynb`            Clean text, create stratified
                                      splits, fit the tokenizer, convert
                                      text into integer sequences, and
                                      apply padding.

  `03_keras_embedding_simpleRnn.ipynb`          Build and train SimpleRNN and LSTM
                                      classifiers using a randomly
                                      initialized Keras Embedding layer.

  `05_word2vec_SimpleRnn.ipynb`                 Train CBOW and Skip-Gram Word2Vec
                                      models, build embedding matrices,
                                      and experiment with frozen and
                                      trainable embeddings.

  `07_evaluation_comparison.ipynb`    Compare model configurations using
                                      evaluation metrics and
                                      visualizations, then identify the
                                      best candidate.
  -----------------------------------------------------------------------

Keep notebooks focused on experimentation and explanation. When a piece
of code becomes reusable, move it into the appropriate module under
`src/`.

> The notebook list is a suggested organization. You can add or combine
> notebooks if your team needs to, while keeping the experiments clearly
> separated.

### `src/` --- reusable Python code

This is the main source-code directory. It contains functions and
classes that can be reused by notebooks, training scripts, tests, and
the Streamlit application.

#### `src/data/`

Responsible for obtaining and splitting the dataset.

-   `load_data.py`: load the dataset from Hugging Face and convert it
    into a convenient format such as a Pandas DataFrame.
-   `split_data.py`: create reproducible, stratified training,
    validation, and test sets.

#### `src/preprocessing/`

Responsible for converting raw text into model-ready input.

-   `cleaning.py`: lowercase text, remove or normalize unwanted
    characters with regular expressions, and normalize whitespace.
-   `tokenization.py`: configure and fit the Keras tokenizer, including
    the out-of-vocabulary token.
-   `sequences.py`: convert text into integer sequences and pad or
    truncate them to a consistent length.

The same preprocessing logic must be used during training and
prediction. Otherwise, the application may prepare text differently from
the model's training pipeline.

#### `src/embeddings/`

Responsible for word representations.

-   `keras_embedding.py`: configure the randomly initialized Keras
    Embedding layer.
-   `word2vec.py`: train CBOW and Skip-Gram models with Gensim.
-   `embedding_matrix.py`: map Word2Vec vectors to the word IDs
    generated by the Keras tokenizer.

The embedding matrix must use the same word-to-index mapping as the
tokenizer. Words absent from the Word2Vec vocabulary need a defined
fallback, such as leaving their rows initialized to zeros or small
random values.

#### `src/models/`

Contains neural-network architectures.

-   `rnn.py`: define the SimpleRNN text-classification model.
-   `lstm.py`: define the LSTM text-classification model.

Keep architecture definitions separate from training code. This makes it
easier to compare models while keeping the rest of the pipeline
consistent.

#### `src/training/`

-   `train.py`: contain reusable training logic, such as model fitting,
    callbacks, and saving trained models.

Training parameters should be read from the configuration where
practical rather than being scattered across notebooks.

#### `src/evaluation/`

-   `metrics.py`: calculate accuracy, precision, recall, and F1-score.
-   `visualization.py`: create confusion matrices and plots that help
    compare experiments.

Use macro F1 as an important comparison metric because it gives each
class equal weight. Also report accuracy and, where useful, weighted F1.

#### `src/utils/`

-   `reproducibility.py`: set random seeds for Python, NumPy, and
    TensorFlow where possible.
-   `config.py`: load and expose settings from `config.yaml`.

The `__init__.py` files make these directories Python packages and can
remain empty initially.

### `models/` --- trained model files

Stores model files produced during experiments.

-   `keras_embedding/`: models trained with randomly initialized Keras
    embeddings.
-   `word2vec/`: classifiers that use CBOW or Skip-Gram vectors.
-   `best_model/`: the selected final model intended for deployment.

Possible saved files include Keras model files (`.keras`) and Gensim
Word2Vec files. Use descriptive names that identify the architecture and
experiment, for example:

``` text
simple_rnn_keras_embedding.keras
lstm_cbow_frozen.keras
lstm_skipgram_finetuned.keras
best_news_classifier.keras
```

Avoid overwriting a useful experiment with a new run. Save enough
information to identify the configuration that produced each model.

### `artifacts/` --- supporting files needed by the pipeline

A model file alone is not sufficient to reproduce predictions. The
application also needs the preprocessing objects and metadata used
during training.

-   `tokenizer/`: the fitted tokenizer.
-   `label_encoder/`: label mapping or label encoder, if one is used.
-   `embedding/`: embedding-related metadata or saved supporting files.
-   `config/`: configuration used for the selected model.
-   `results/`: metrics, experiment summaries, and evaluation outputs.

For example, the application needs to know the exact tokenizer
vocabulary and sequence length used during training. Do not create a new
tokenizer from the user's input at prediction time.

### `app/` --- Streamlit application

-   `app.py`: the main Streamlit interface.
-   `components/`: optional reusable interface elements, such as
    prediction displays or charts.

The application should:

1.  Accept a news article through a text area or supported file upload.
2.  Apply the same text-cleaning procedure used during training.
3.  Convert the text with the saved tokenizer.
4.  Apply the same padding and truncation settings.
5.  Load the selected model and make a prediction.
6.  Display the predicted category and the four class scores or
    probabilities.

The app should load saved artifacts and the final model. It should not
retrain the model every time a user opens the page.

Run it from the project root:

``` bash
streamlit run app/app.py
```

### `tests/` --- automated checks

Tests help detect problems when code changes.

-   `test_preprocessing.py`: check that text cleaning handles empty
    strings, punctuation, whitespace, and ordinary articles.
-   `test_tokenization.py`: check that text becomes valid integer
    sequences and that padding has the expected length.
-   `test_inference.py`: check that the saved model and preprocessing
    artifacts can produce a prediction in the expected format.

Tests can be expanded as the project develops.

### `docs/` --- project documentation

Store additional project documentation here, such as:

-   Dataset description and source.
-   Experiment methodology.
-   Model comparison and decisions.
-   Application usage instructions.
-   Presentation notes or diagrams.

------------------------------------------------------------------------

## 4. Important root-level files

### `README.md`

The entry point for anyone opening the repository. It should explain:

-   The project objective.
-   The dataset and its source.
-   The four news categories.
-   The technologies used.
-   How to install dependencies.
-   How to run experiments and the application.
-   The main results and the selected model.

### `requirements.txt`

Lists the Python packages required by the project. Install them in the
project's virtual environment with:

``` bash
python -m pip install -r requirements.txt
```

Keep dependencies appropriate for your Python version and operating
system. TensorFlow and Gensim compatibility can depend on the Python and
package versions, so verify installation early.

### `config.yaml`

Central place for project settings, such as:

-   Random seed.
-   Dataset name and column names.
-   Maximum vocabulary size.
-   Maximum sequence length.
-   Embedding dimensions.
-   Word2Vec parameters.
-   Training parameters.
-   Evaluation settings.

Example initial configuration:

``` yaml
project:
  name: news-classification-nlp
  random_seed: 42
  num_classes: 4

dataset:
  name: SetFit/ag_news
  text_column: text
  label_column: label

preprocessing:
  max_vocabulary_size: 20000
  max_sequence_length: 200
  oov_token: "<OOV>"
  padding: post
  truncating: post

embedding:
  embedding_dim: 100

word2vec:
  vector_size: 100
  window: 5
  min_count: 2
  epochs: 10
  workers: 4

training:
  batch_size: 64
  epochs: 15
  learning_rate: 0.001
  early_stopping_patience: 3
```

These values are starting points, not guaranteed optimal
hyperparameters. Tune them using the validation set.

### `.gitignore`

Specifies files Git should not track. Usually exclude:

-   Virtual environments.
-   Python cache files.
-   Jupyter checkpoints.
-   Local environment variables.
-   Large downloaded datasets.
-   Large model files and generated artifacts, unless the team
    deliberately chooses to version them.

If a directory must remain visible in Git while its contents are
ignored, add a `.gitkeep` file and configure the ignore rules to keep
it.

### `.env.example`

Documents environment variables that may be needed later. It should
contain placeholder values only, never real passwords, API keys, or
secrets.

### `main.py`

An optional command-line entry point for running project workflows, such
as data preparation or model training. It is not required for Streamlit
to run. Keep it small and use it to call reusable functions from `src/`.

------------------------------------------------------------------------

## 5. How the directories work together

The project follows this general flow:

``` text
Hugging Face AG News
        |
        v
     data/raw
        |
        v
  Loading and EDA
     notebooks/
        |
        v
 Text preprocessing
     src/preprocessing/
        |
        v
 Train / Validation / Test
        |
        +------------------------------+
        |                              |
        v                              v
 Keras Embedding                  Word2Vec
 Random initialization         CBOW / Skip-Gram
        |                              |
        +---------------+--------------+
                        |
                        v
                SimpleRNN / LSTM
                        |
                        v
                 Model evaluation
                  src/evaluation/
                        |
                        v
                  Select best model
                        |
             +----------+----------+
             |                     |
             v                     v
          models/              artifacts/
       final model       tokenizer, labels,
                         configuration, etc.
             |                     |
             +----------+----------+
                        |
                        v
                 Streamlit app
                   app/app.py
                        |
                        v
              Predicted news category
```

------------------------------------------------------------------------

## 6. Recommended experiment organization

For a fair comparison, keep the data splits, tokenizer, sequence length,
and evaluation procedure consistent across experiments.

The basic experiment matrix contains **10 configurations**:

  Embedding approach   Architecture   Embedding setting
  -------------------- -------------- -------------------
  Keras random         SimpleRNN      Trainable
  Keras random         LSTM           Trainable
  Word2Vec CBOW        SimpleRNN      Frozen
  Word2Vec CBOW        SimpleRNN      Fine-tuned
  Word2Vec CBOW        LSTM           Frozen
  Word2Vec CBOW        LSTM           Fine-tuned
  Word2Vec Skip-Gram   SimpleRNN      Frozen
  Word2Vec Skip-Gram   SimpleRNN      Fine-tuned
  Word2Vec Skip-Gram   LSTM           Frozen
  Word2Vec Skip-Gram   LSTM           Fine-tuned

Record each experiment's configuration and validation results. Use
validation results to select the candidate model. Evaluate the selected
model on the test set for the final report; do not repeatedly tune
against the test set.

------------------------------------------------------------------------

## 7. Practical rules for keeping the project organized

1.  **Keep raw data unchanged.** Perform cleaning and transformation in
    code.
2.  **Avoid data leakage.** Fit the tokenizer and train Word2Vec using
    training text only.
3.  **Reuse preprocessing.** Training and Streamlit inference must use
    the same cleaning, tokenization, and padding rules.
4.  **Save the tokenizer.** The model's input word IDs depend on the
    tokenizer used during training.
5.  **Name experiments clearly.** Include the embedding approach,
    architecture, and frozen/fine-tuned setting in experiment names.
6.  **Separate experimentation from reusable code.** Prototype in
    notebooks, then move stable functions into `src/`.
7.  **Use validation for model selection.** Keep the test set for final
    evaluation.
8.  **Do not commit secrets or unnecessarily large files.** Coordinate
    with your teammate on how datasets and trained models will be
    shared.
9.  **Document decisions.** Record why a model was selected, not only
    its final score.

------------------------------------------------------------------------

## 8. Suggested order for starting the project

Follow this order rather than trying to implement every directory at
once:

-   [ ] Create the directories and files.
-   [ ] Create and activate a Python virtual environment.
-   [ ] Install and verify the required packages.
-   [ ] Load the AG News dataset and inspect its actual columns and
    splits.
-   [ ] Complete the first EDA notebook.
-   [ ] Decide and document the train/validation/test split strategy.
-   [ ] Implement and test text cleaning and tokenization.
-   [ ] Train the baseline Keras Embedding + SimpleRNN and LSTM models.
-   [ ] Train CBOW and Skip-Gram Word2Vec models.
-   [ ] Build and verify the embedding matrices.
-   [ ] Train frozen and fine-tuned Word2Vec-based classifiers.
-   [ ] Compare all experiments and select the best model.
-   [ ] Save the model and all required preprocessing artifacts.
-   [ ] Build and test the Streamlit application.
-   [ ] Complete the README and prepare the demonstration.

**First milestone:** finish dataset inspection and agree on the
data-splitting strategy before training any model. This establishes a
reliable foundation for all later comparisons.
