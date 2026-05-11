#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, accuracy_score


# In[2]:


df = pd.read_csv("datasets/iris.csv")

print(df.head())


# In[5]:


X = df.iloc[:, 0:4]

y = df['Species']


# In[6]:


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0
)


# In[7]:


model = GaussianNB()

model.fit(X_train, y_train)


# In[8]:


y_pred = model.predict(X_test)

print(y_pred)


# In[9]:


cm = confusion_matrix(y_test, y_pred)

print(cm)


# In[10]:


accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)


# In[11]:


error_rate = 1 - accuracy

print("Error Rate:", error_rate)


# In[12]:


TP = cm[0][0]

FP = cm[0][1]

FN = cm[1][0]

TN = cm[1][1]

print("TP:", TP)
print("FP:", FP)
print("FN:", FN)
print("TN:", TN)


# In[13]:


precision = TP / (TP + FP)

print("Precision:", precision)


# In[14]:


recall = TP / (TP + FN)

print("Recall:", recall)

