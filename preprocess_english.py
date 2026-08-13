import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
import time
from wordcloud import WordCloud
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.naive_bayes import MultinomialNB
from MNB import MultinomialNB as MNB
from sklearn.metrics import confusion_matrix, f1_score, classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
import seaborn as sns
import joblib


# take only 50000 rows for sample
sample_size = 50000
sample_df = pd.read_csv("amazon_reviews_train.csv", nrows=sample_size)



# dfchunks = pd.read_csv("amazon_reviews_train.csv", chunksize=10000)

# for chunk in df:
#     print(chunk)

sn = PorterStemmer()
stop = set(stopwords.words('english'))



def contains_target_words(text):
  target_words = {'good', 'nice', 'great', 'better'}
  return any(word in text for word in target_words)


def counter():
  # Initialize the attribute if it doesn't exist
  if not hasattr(counter, "count"):
    counter.count = 0
  # Increment and return the count
  counter.count += 1
  print(counter.count)
  return counter.count

def contains_key(sentence, dictionary):
  for key in dictionary.keys():
    if key in sentence:
      return True
  return False

positive_words = {'good', 'great', 'nice', 'better', 'love', 'amazing'}
negation_words = {'not', 'never', 'no', 'none', 'nobody', 'nothing', 'neither', 'nor'}
insignificant_words = ['a', 'an', 'the', 'of', 'in', 'on', 'at', 'all']

def preprocess_text(text):
  # Lowercasing
  text = text.lower()

  # Removing special characters and punctuation
  text = re.sub(r'[^\w\s]', '', text)

  # Tokenization
  tokens = word_tokenize(text)
  processed_tokens = []
  # Flag to detect if the previous word was a negation
  negation_flag = False
  for i, token in enumerate(tokens):
      if negation_flag:
          if token not in insignificant_words:
              # Combine negation with the next significant word
              processed_tokens.append(f"{negation_word}_{token}")
              negation_flag = False  # Reset flag after combining
          # Skip insignificant words without resetting the negation flag
      elif token in negation_words:
          # Set flag if current word is a negation
          negation_flag = True
          negation_word = token
      else:
          processed_tokens.append(token)

  # Removing stopwords
  stop_words = set(stopwords.words('english'))
  stop_words = stop_words - negation_words

  processed_tokens = [word for word in tokens if word not in stop_words]

  # Stemming
  stemmer = PorterStemmer()
  processed_tokens = [stemmer.stem(word) for word in processed_tokens]

  # Removing short words
  processed_tokens = [word for word in processed_tokens if len(word) > 1]

  # Reconstructing text
  cleaned_text = ' '.join(processed_tokens)

  return cleaned_text



# start_time = time.time()

# for df in dfchunks:
#     df['clean_text'] = df['text'].apply(preprocess_text)

# sample_df['clean_text'] = sample_df['text'].apply(preprocess_text)


# drop rows with empty rows
sample_df = sample_df.dropna(subset=['label', 'text'])

# apply preprocess text to all the data
sample_df['clean_text'] = sample_df['text'].apply(preprocess_text)




# cleaned_texts = [preprocess_text(text, 1) for text in sample_text]
# for original, cleaned in zip(sample_text, cleaned_texts):
#     print(f"Original: {original}\nCleaned: {cleaned}\n")


# end_time = time.time()
# execution_time = end_time - start_time
#
# time_per_row = execution_time / sample_size

# Estimate for 3.6 million rows
# estimated_time = time_per_row * 3600000
# print(f"Estimated time for 3.6 million rows: {estimated_time} seconds ({estimated_time / 60} minutes)")



# data visualization purpose:

# negReview = sample_df[sample_df['label'] == 1]
# negData = negReview['clean_text']
#
# posReview = sample_df[sample_df['label'] == 0]
# posData = posReview['clean_text']

def wordcloud(data):
  words =  ' '.join(data)
  wc = WordCloud(background_color = 'white')
  wc = wc.generate(words)

  plt.figure(figsize = (10, 8))
  plt.imshow(wc)
  plt.axis('off')
  plt.show()

# pd.set_option('display.max_colwidth', 100)


# print("negative reviews data words: ")
# wordcloud(negData)
#
# print("positive reviews data words: ")
# wordcloud(posData)




#2 Using tfidf Vectorizer and ngrams with range 1,2 to include both unigrams and bigrams.

v = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
X = v.fit_transform(sample_df['clean_text']).toarray()
y = sample_df['label'].values

# split the same data into test and train for now
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# Split the data while also returning indices
X_train, X_test, y_train, y_test, train_indices, test_indices = train_test_split(
    X, y, sample_df.index, test_size=0.2, random_state=0
)

# finding the best value of alpha

param_grid = {'alpha': [0.1, 0.5, 1.0, 2.0, 5.0]}
grid_search = GridSearchCV(MultinomialNB(), param_grid, cv=5, scoring='f1')
grid_search.fit(X_train, y_train)
print("Best parameters:", grid_search.best_params_)
# output : Alpha = 2.0: This suggests that a bit more smoothing is beneficial for our dataset. It can help improve the model’s performance
# by preventing extreme values for probabilities and ensuring that even less frequent words contribute to the prediction.

model = MNB(alpha=2.0)

# training the model
model.fit(X_train, y_train)



# store the predicted data in y_pred
y_pred = model.predict(X_test)

print(pd.DataFrame({'Actual': y_test, 'Predicted': y_pred}).head(10))

train_accuracy = model.score(X_train, y_train)
test_accuracy = model.score(X_test, y_test)

print('Accuracy on Training Data: ')
print(train_accuracy)
print('Accuracy on Test Data: ')
print(test_accuracy)

# visualize the confusion matrix
cm = confusion_matrix(y_test, y_pred)
classification_rep = classification_report(y_test, y_pred, output_dict=True)
f1 = f1_score(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Negative', 'Positive'], yticklabels=['Negative', 'Positive'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
# save confusion matrix
plt.savefig('outputs/confusion_matrix.png',  format='png')

plt.show()

print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
print("f1 score: ")
print(f1)


# Save the trained model, vectorizer and scores
evaluation_results = {
    'train_accuracy': train_accuracy,
    'test_accuracy': test_accuracy,
    'confusion_matrix': cm.tolist(),  # Convert NumPy array to list for JSON serialization
    'classification_report': classification_rep,
    'f1_score': f1
}
# Save the results as a JSON file
with open('outputs/evaluation_results.json', 'w') as f:
    json.dump(evaluation_results, f)




# save models
joblib.dump(model, 'outputs/mnb_model.pkl')
joblib.dump(v, 'outputs/tfidf_vectorizer.pkl')


# testing where there are false positives and false negatives
# Create a DataFrame with true labels, predicted labels, and the text


sample_text = [
    "The product was not good and I cannot recommend it.",
    "The service was excellent, and the product was as described.",
    "This is not a good experience, and I would not recommend this to anyone.",
    "This is never a good experience, and I would not recommend this to anyone.",
    "Don't buy this one",
    "no to this",
    "pretty nice in my opinion",
    "I loved the shoes! Wow",
    "not that good imo",
    "they are very terrible",
    "totally disappointed at these shoes not recommending them",
    "worst in my opinion",
    '''Pathetic: Rollerball in name only. While the original 1975 production was intelligent Science Fiction mixed with action and a touch of intrigue this sequel is nothing but garbage. To compare the two is like saying the first was a Rembrandt while this is urban scrawled graffiti.A great movie from 1975 dumbed down to suit the ethnically urbanized pseudo gangsters that make up the majority of todays youth sub culture. There's good reason that there are hundreds of this Rollerball movie being sold for a penny on Amazon and Ebay while the 1975 version still demands a fair price.Talk about living in a dystopic future society. With movies coming out that cater only to the sub culture niche of wanna be "gangsta's" and their hip hop mentality, it's becoming obvious that we ARE living in a dystopic society. This movie was trash.''',
    "Not at all good: This book is filled with recipes using brand-name adulterated products that contain large amounts of additives, preservatives, artificial flavors, colors, trans-fats, bland flavors and also cost a lot more then scratch foods.If you believe boiling potatoes, using fresh vegetables or measuring flour unthinkable, by all means this book is right up your alley",
    '''Disappointing: One truly great song (the first on the disc) followed by 11 weird takes on Mexican folk music and depressing moans. The brilliant arrangement and accompaniment of the first song "Mi Cara de Pared," a sexy, mournfully loping tango, led me to expect greatness within, but alas, Lhasa is a one-trick pony, one with a potentially great voice, which is reduced to strained yodelling on the subsequent uninteresting numbers. It's almost as if she were undecided what category she wanted to present herself in - is it world music? Latin? Pop? Rock? Unfortunately it seems to be none of the above. If I want Mexican folk songs, I'll call Linda Ronstadt. The arranger and producer (name forgotten) should have waited to present the CD when he had more tricks up his sleeve and the singer had better songs. A great disappointment - but that first number is a killer.''',
    "Dawn on a Distant Shore: I was hoping that this would be a great sequel, but was very disappointed. The characters, except for Hanna did not develop at all. Nathaniel and Elizabeth had the beginning of a relationship in the first book and their characters were well developed, but they were very two dimensional in this book. That said I await the next book because I trust Ms. Donati will continue the story without destroying the characters",
    "I think i dont like it"

]



cleaned_texts = [preprocess_text(text) for text in sample_text]

transformed_texts = v.transform(cleaned_texts).toarray()

predictions = model.predict(transformed_texts)

for text, prediction in zip(cleaned_texts, predictions):
    sentiment = "Negative review" if prediction == 1 else "Positive review"
    print(f"Original Text: {text}\nPredicted Sentiment: {sentiment}\n")

# negReviews = negReview['text'][0:200]
# pd.set_option('display.max_colwidth', 100)
#
# for review in negReviews:
#     print(review)
#     print()


pd.set_option('display.max_colwidth', None)
results_df = pd.DataFrame({
    'text': sample_df.loc[test_indices, 'text'].values,  # Extract corresponding text for test indices
    'true_label': y_test,
    'predicted_label': y_pred
})

# Extracting False Positives: True label = 1 (negative review), Predicted label = 0 (positive review)
false_positives = results_df[(results_df['true_label'] == 1) & (results_df['predicted_label'] == 0)]


# Displaying the false positive samples
print("False Positives (Predicted as Positive but are Negative):")
print(false_positives.head(100))  # Adjust the number of rows as needed


