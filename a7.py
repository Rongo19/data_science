#!/usr/bin/env python
# coding: utf-8

# In[2]:


pip install nltk scikit-learn


# In[3]:


import nltk

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag

from sklearn.feature_extraction.text import TfidfVectorizer


# In[13]:


nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt_tab')
nltk.download('averaged_perceptron_tagger_eng')


# In[14]:


text = "Natural Language Processing is very useful for text analytics and machine learning."


# In[15]:


tokens = word_tokenize(text)

print("Tokens:")
print(tokens)


# In[16]:


pos = pos_tag(tokens)

print("POS Tags:")
print(pos)


# In[17]:


stop_words = set(stopwords.words('english'))

filtered_words = []

for word in tokens:
    if word.lower() not in stop_words:
        filtered_words.append(word)

print("After Stop Words Removal:")
print(filtered_words)


# In[18]:


ps = PorterStemmer()

stemmed_words = []

for word in filtered_words:
    stemmed_words.append(ps.stem(word))

print("Stemmed Words:")
print(stemmed_words)


# In[19]:


lemmatizer = WordNetLemmatizer()

lemmatized_words = []

for word in filtered_words:
    lemmatized_words.append(lemmatizer.lemmatize(word))

print("Lemmatized Words:")
print(lemmatized_words)


# In[20]:


documents = [
    "Machine learning is fun",
    "Machine learning is useful",
    "Text analytics uses machine learning"
]


# In[21]:


vectorizer = TfidfVectorizer()

tfidf_matrix = vectorizer.fit_transform(documents)

print("Terms:")
print(vectorizer.get_feature_names_out())

print("\nTF-IDF Matrix:")
print(tfidf_matrix.toarray())

