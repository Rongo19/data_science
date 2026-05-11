#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score


# In[2]:


df = pd.read_csv("datasets/Social_Network_Ads.csv")

print(df.head())


# In[3]:


X = df[['Age', 'EstimatedSalary']]

y = df['Purchased']


# In[4]:


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0
)


# In[5]:


sc = StandardScaler()

X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)


# In[6]:


model = LogisticRegression()

model.fit(X_train, y_train)


# In[7]:


y_pred = model.predict(X_test)

print(y_pred)


# In[8]:


cm = confusion_matrix(y_test, y_pred)

print(cm)


# In[12]:


TN = 65
FP = 3
FN = 8
TP = 24


# In[9]:


accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)


# In[10]:


error_rate = 1 - accuracy

print("Error Rate:", error_rate)


# In[13]:


precision = TP / (TP + FP)

print("Precision:", precision)


# In[14]:


recall = TP / (TP + FN)

print("Recall:", recall)

