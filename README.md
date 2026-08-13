# Multilingual Sentiment Analysis API

A multilingual sentiment analysis system for **English and Nepali customer reviews**, built using **Multinomial Naive Bayes (MNB)** and **TF-IDF**. The trained models are exposed through a **Flask REST API** for integration with applications such as an e-commerce review system.

## Tech Stack

- **Python**
- **Scikit-learn** — TF-IDF & Multinomial Naive Bayes
- **NLTK** — tokenization, stopwords & stemming
- **Flask** — REST API
- **Joblib** — model serialization
- **Regex & Unicode** — text normalization

## Architecture

```
Review
  ↓
Language Detection
  ↓
Language-specific Preprocessing
  ↓
TF-IDF Vectorization
  ↓
Multinomial Naive Bayes
  ↓
Sentiment + Probabilities
```

Two independent models and TF-IDF vectorizers are used:

```
English → English TF-IDF → English MNB
Nepali  → Nepali TF-IDF  → Nepali MNB
```

## Preprocessing

### English

1. Lowercasing
2. Special character & punctuation removal
3. Tokenization using NLTK
4. Stopword removal
5. Porter stemming
6. Short-word removal
7. Text reconstruction

Negation words such as `not`, `no`, and `never` are retained because of their importance in sentiment classification.

### Nepali

1. Special character removal
2. Punctuation removal
3. Nepali numeral removal
4. Tokenization
5. Stopword removal
6. Insignificant/domain-specific word removal
7. Custom suffix-based stemming
8. Unicode NFC normalization

The Nepali-specific preprocessing pipeline accounts for the language's Unicode representation and common word inflections.

## Model Performance

|Metric|English|Nepali|
|---|---|---|
|Training Accuracy|**87.7%**|**93.9%**|
|Test Accuracy|**86.4%**|**74.2%**|
|Overall F1|**0.86**|**0.72**|
|Macro F1|—|**0.93**|

### English

The English model demonstrates good generalization, with training and test accuracy remaining close (**87.7% vs 86.4%**). Both classes achieve strong F1-scores:

- Class 0: **0.87**
- Class 1: **0.86**

### Nepali

The Nepali model achieves high training performance but has a significant generalization gap:

- Training accuracy: **93.9%**
- Test accuracy: **74.2%**
- Class 1 recall: **96.7%**
- Class 1 F1: **0.95**
- Class 0 recall: **88.5%**
- Class 0 F1: **0.91**
- Macro F1: **0.93**

The training/test gap indicates potential overfitting and highlights the need for more diverse Nepali training data and improved linguistic preprocessing.

## API

### Endpoint

```
POST /predict
```

### Request

```
{
  "text": "यो उत्पादन राम्रो छैन"
}
```

### Response

```
{
  "preprocessing_steps": {
    "special_characters_removed": "...",
    "punctuation_removed": "...",
    "nepali_numbers_removed": "...",
    "tokens": ["उत्पादन", "राम्रो", "छैन"],
    "stopwords_removed": ["उत्पादन", "राम्रो", "छैन"],
    "insignificant_words_removed": ["उत्पादन", "राम्रो", "छैन"],
    "stemmed": ["उत्पादन", "राम्रो", "छैन"],
    "unicode_normalized": "उत्पादन राम्रो छैन"
  },
  "prediction": "Negative",
  "probabilities": {
    "Positive": 0.2,
    "Negative": 0.8
  },
  "language": "Nepali"
}
```

The API returns:

- **Detected language**
- **Sentiment prediction**
- **Positive/Negative probabilities**
- **Complete preprocessing pipeline**
