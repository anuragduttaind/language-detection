# Language Detection

A Multinomial Naive Bayes model that predicts the language of a text from 22 languages, with 95.3% accuracy on a held-out test set.

<p align="center">
  <img src="images/confusion-matrix.png" alt="Confusion matrix on the test set" width="600">
</p>
## Overview
The goal is to detect the language of a short piece of text. The dataset has 22,000 text samples and 2 columns (`Text`, `language`), with 1,000 samples for each of 22 languages. Each text is converted to word counts (bag of words), and a Multinomial Naive Bayes classifier is trained on them.

## Results
| Model | Test accuracy | Test rows |
|---|---|---|
| Multinomial Naive Bayes | 95.3% | 7,260 (33% split) |

Most languages score above 0.95 F1. The weakest are Chinese (recall 0.50) and Japanese (precision 0.69): many Chinese texts are predicted as Japanese. These languages do not use spaces between words, so the word-based `CountVectorizer` produces few, very long tokens for them. Character n-grams would likely help.

Limitation: the model only knows the 22 languages in the dataset. Text in any other language (for example Odia) still gets one of those 22 labels.

## Approach
- Load the dataset and check for missing values and class balance (no missing values, 1,000 rows per language).
- Convert text to word-count vectors with `CountVectorizer`.
- Split the data into 67% training and 33% testing (`random_state=42`).
- Train `MultinomialNB` and evaluate with accuracy, a classification report and a confusion matrix.
- Use a small `detect_language(text)` function to predict new sentences.

## Project structure
```
.
├── data/
│   └── language-detection.csv
├── images/
│   └── confusion-matrix.png
├── notebooks/
│   └── language-detection.ipynb
├── LICENSE
├── README.md
└── requirements.txt
```

## Run locally
```bash
git clone https://github.com/anuragduttaind/language-detection.git
cd language-detection
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/language-detection.ipynb
```

## Tech stack
Python, pandas, NumPy, scikit-learn, Matplotlib, Jupyter
