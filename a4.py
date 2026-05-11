#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


# In[3]:


df = pd.read_csv("datasets/HousingData.csv")

print(df.head())


# In[4]:


print(df.info())
print(df.shape)


# In[5]:


print(df.isnull().sum())


# In[6]:


df = df.fillna(df.mean())


# In[10]:


X = df.drop('medv', axis=1)

y = df['medv']


# In[11]:


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# In[12]:


model = LinearRegression()

model.fit(X_train, y_train)


# In[13]:


y_pred = model.predict(X_test)

print(y_pred)


# In[14]:


mse = mean_squared_error(y_test, y_pred)

print("Mean Squared Error:", mse)


# In[15]:


r2 = r2_score(y_test, y_pred)

print("R2 Score:", r2)

