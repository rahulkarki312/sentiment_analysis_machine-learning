import re
import pandas as pd

import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import unicodedata as un
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.naive_bayes import MultinomialNB
from MNB import MultinomialNB as MNB
from sklearn.metrics import confusion_matrix, f1_score, classification_report
import seaborn as sns


# Example list of Nepali negation words (expand as needed)
negation_words = {"छैन", "होइन", "न"}


significant_words = {'नराम्रो', 'राम्रो'}
insignificant_words = {'कोरोना', 'कोभीड', 'कोभिड', 'कोभडि', 'भाइरस',  'सरकार', 'नेपाल',  'संक्रमण', 'आज', 'माहामारी', 'महामारी' ,'खोप', 'लकडाउन', 'काठ्माडौँ'}

# Load Nepali stopwords

stop_words = set(stopwords.words('nepali'))
stop_words = stop_words - significant_words
# print(stop_words)
# print(len(stop_words))



def nepali_stemmer(word):
    # Common Nepali suffixes
    suffixes = ['हरू','हरु','मा','िसकेको','िएको','को','ले','लाई','्न','्ने','ने','्दै','िन्छ','्छ','्थे','्थेँ','्थी','्थ्यौं','्यो','्नु','्यौँ', '्छौँ']

    for suffix in suffixes:
        if word.endswith(suffix):
            # Remove the suffix without additional modification
            return word[:-len(suffix)]

    return word

#  List of Nepali words to stem
words = ['लेख्ने', 'लेख्दै', 'लेख्छ', 'लेखहरु', 'लेख', 'लेख्न', 'लेख्दै', 'लेखिन्छ', 'लेख्छौँ','लेख्यौँ', 'लेख्थे', 'लेख्थेँ', 'लेखिसकेको','लेखिएको', 'गाउँने', 'तपाईंहरू', 'चीजहरू', ]
print(words)
# Stem each word
stemmed_words = [nepali_stemmer(word) for word in words]
print(stemmed_words)





def preprocess_nepali_text(text):
    # Remove special characters like '!', ',', '.', '-' if they are before and/or after a space
    text = re.sub(r'(?<=\s)[\!\,\.\|\-]+(?=\s)', ' ', text)

    # Remove unnecessary punctuation like '!', ',', '।' at the end of sentences, but keep the context words
    text = re.sub(r'[!|।]+', ' ', text)  #

    # Exclude Nepali numbers (१२३४५६७८९०)
    text = re.sub(r'[१२३४५६७८९०]', '', text)

    # tokenize
    tokens = word_tokenize(text)

    processed_tokens = [word for word in tokens if word not in stop_words]

    processed_tokens = [word for word in tokens if word not in insignificant_words]

    processed_tokens = [nepali_stemmer(word) for word in processed_tokens]

    text = ' '.join(processed_tokens)

    # Normalize Unicode
    text = un.normalize('NFC', text)

    # Additional preprocessing can be added here

    return text.strip()  # Remove leading/trailing whitespace

# Example usage
sample_text = "म यो लेख लेख्न चाहन्छु! १२३४५ नजिकै"
cleaned_text = preprocess_nepali_text(sample_text)
print(cleaned_text)  # Output: "म यो लेख लेख्न चाहन्छु"


# preprocessing starts

sample_df = pd.read_csv("sentiment_analysis_nepali_final.csv")

# pd.set_option('display.max_colwidth', None)
# print(sample_df['Sentences'].to_string(index=False))

# drop rows with empty rows
sample_df = sample_df.dropna(subset=['Sentiment', 'Sentences'])

# apply preprocess text to all the data
sample_df['clean_text'] = sample_df['Sentences'].apply(preprocess_nepali_text)

pd.set_option('display.max_colwidth', None)

# for i in range(10):
#     print('original text: ' + sample_df['Sentences'].tolist()[i])
#     print('cleaned text: ' + sample_df['clean_text'].tolist()[i])

# data visualization purpose

negReview = sample_df[sample_df['Sentiment'] == -1]
negData = negReview['clean_text']

posReview = sample_df[sample_df['Sentiment'] == 1]
posData = posReview['clean_text']



def wordcloud(data):
  words =  ' '.join(data)
  font = 'MANGAL.TTF'
  wc = WordCloud(background_color = 'white', font_path=font, min_word_length=2, regexp=r"[\u0900-\u097F]+")
  wc = wc.generate(words)

  plt.figure(figsize = (10, 8))
  plt.imshow(wc)
  plt.axis('off')
  plt.show()




# print("negative reviews data words: ")
# wordcloud(negData)
#
# print("positive reviews data words: ")
# wordcloud(posData)


#2 Using tfidf Vectorizer and ngrams with range 1,2 to include both unigrams and bigrams.

v = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
X = v.fit_transform(sample_df['clean_text']).toarray()
y = sample_df['Sentiment'].values


# Split the data while also returning indices
X_train, X_test, y_train, y_test, train_indices, test_indices = train_test_split(
    X, y, sample_df.index, test_size=0.2, random_state=0
)

# finding the best value of alpha

param_grid = {'alpha': [0.1, 0.5, 1.0, 2.0, 5.0]}
grid_search = GridSearchCV(MultinomialNB(), param_grid, cv=5, scoring='f1_macro')
grid_search.fit(X_train, y_train)
print("Best parameters:", grid_search.best_params_)

# gave output: Best parameters: {'alpha': 0.1}

model = MNB(alpha=0.1)

# training the model
model.fit(X_train, y_train)

# store the predicted data in y_pred
y_pred = model.predict(X_test)


pd.set_option('display.max_colwidth', None)
print(pd.DataFrame({'Actual': y_test, 'Predicted': y_pred}).head(10))

train_accuracy = model.score(X_train, y_train)
test_accuracy = model.score(X_test, y_test)

print('Accuracy on Training Data: ')
print(train_accuracy)
print('Accuracy on Test Data: ')
print(test_accuracy)

# Define the label order as per the sentiment classes
label_order = [-1, 0, 1]

# visualize the confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=label_order)
classification_rep = classification_report(y_test, y_pred, output_dict=True)
f1 = f1_score(y_test, y_pred, average='macro')

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Negative','Neutral', 'Positive'], yticklabels=['Negative', 'Neutral','Positive'])
plt.xlabel('Predicted')
plt.ylabel('Actual')

# save confusion matrix
# plt.savefig('outputs/confusion_matrix.png',  format='png')

plt.show()

print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
print("f1 score: ")
print(f1)

results_df = pd.DataFrame({
    'Text': sample_df['Sentences'].iloc[test_indices],
    'Cleaned Text': sample_df['clean_text'].iloc[test_indices],
    'Actual': y_test,
    'Predicted': y_pred
})


pd.set_option('display.max_colwidth', None)
# Filter and print wrong predictions
wrong_predictions_df = results_df[results_df['Actual'] != results_df['Predicted']]
print("Incorrect Predictions:")
print(wrong_predictions_df)

