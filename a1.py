#!/usr/bin/env python
# coding: utf-8

# 1. Import Required Python Libraries

# In[2]:


import pandas as pd
import numpy as np


# 2. Locate Open Source Dataset

# https://www.kaggle.com/c/titanic/data

# 3. Load Dataset into Pandas DataFrame

# In[3]:


# Load dataset
df = pd.read_csv("datasets/titanic.csv")

# Display first 5 rows
print(df.head())


# 4. Data Preprocessing

# In[4]:


print(df.isnull().sum())


# In[5]:


print(df.describe())


# In[6]:


print(df.info())


# In[7]:


print("Shape of Dataset:", df.shape)


# 5. Data Formatting and Normalization

# In[8]:


print(df.dtypes)


# In[9]:


df['Age'] = df['Age'].fillna(0)
df['Age'] = df['Age'].astype(int)

print(df['Age'].dtypes)


# In[10]:


df['Fare'] = (df['Fare'] - df['Fare'].min()) / (df['Fare'].max() - df['Fare'].min())

print(df['Fare'].head())


# 6. Convert Categorical Variables into Quantitative Variables

# In[11]:


df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

print(df['Sex'].head())

