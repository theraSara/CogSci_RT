# NLP8504 - Mini-Project: Reading Time Modeling

This project investigates how different language-model-based signals relate to human reading time in the OneStop eye-tracking dataset.

The main goal is to compare several predictors of reading difficulty, starting from standard surprisal and moving toward uncertainty-based and internal language model signals.

## Project Structure

```text
NLP8504-RT/
│
├── data/
│   ├── onestop/
│   └── processed/
│
├── notebooks/
│   ├── data_preparation.ipynb
│   ├── task1_surprisal.ipynb
│   ├── task2_uncertainty.ipynb
│   ├── task3_fixed_surprisal.ipynb
│   ├── task4_internal_signals.ipynb
│   └── visualization_and_analysis.ipynb
│
├── src/
│   ├── __init__.py
│   ├── evaluation.py
│   ├── lm_features.py
│   ├── style.py
│   └── utils.py
│
└── README.md
````

## Tasks

The project is organized into four main tasks:

### Task 1 — Surprisal

Compute word-level surprisal from a causal language model and evaluate whether it predicts human reading time beyond lexical baseline features.

### Task 2 — Beyond Surprisal

Compute contextual uncertainty measures, including Shannon entropy and Rényi entropy, and compare them with surprisal.

### Task 3 — Fix Surprisal

Implement a corrected word-level surprisal formulation for subword language models and compare it with the standard surprisal approximation.

### Task 4 — LM-Internal Signals

Extract internal model-based features such as attention entropy, attention distance, hidden-state norm, and layer-change norm, and evaluate whether they correlate with reading time.

## Data Preparation

The project uses the OneStop eye-tracking dataset.

The preprocessing notebook:

* downloads or loads the dataset
* filters to the required reading condition
* reconstructs the reading-time measure
* aggregates participant-level rows into token-level rows
* saves the cleaned processed dataset for later tasks

Output:

* `data/processed/onestop_token_rt_n1_ordinary.csv`


## Main Inputs and Outputs

### Input

* OneStop eye-tracking data
* pretrained causal language models

### Intermediate / Output Files

Typical outputs saved in `data/processed/` include:

* `onestop_token_rt_n1_ordinary.csv`
* `task1_babyllama_surprisal_clean.csv`
* `task2_babyllama_entropy_renyi.csv`
* `task3_babyllama_fixed_surprisal.csv`
* `task4_lm_signals.csv`

If GPT-2 versions are also run, additional files are created with matching names using the `gpt2` prefix.
```
