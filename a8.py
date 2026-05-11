#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


# In[2]:


titanic = sns.load_dataset('titanic')

print(titanic.head())


# In[3]:


print(titanic.info())


# In[4]:


sns.countplot(x='survived', data=titanic)

plt.title("Survival Count")

plt.show()


# In[5]:


sns.countplot(x='survived', hue='sex', data=titanic)

plt.title("Survival Based on Gender")

plt.show()


# In[6]:


sns.countplot(x='survived', hue='class', data=titanic)

plt.title("Survival Based on Passenger Class")

plt.show()


# In[7]:


plt.hist(titanic['fare'], bins=30)

plt.title("Fare Distribution")

plt.xlabel("Fare")

plt.ylabel("Number of Passengers")

plt.show()

