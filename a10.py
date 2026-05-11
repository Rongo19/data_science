#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


# In[2]:


df = pd.read_csv("datasets/iris.csv")

print(df.head())


# In[3]:


print(df.info())


# In[4]:


df.hist(figsize=(10, 8))

plt.suptitle("Histograms of Iris Dataset Features")

plt.show()


# In[5]:


plt.figure(figsize=(10, 6))

sns.boxplot(data=df.iloc[:, 0:4])

plt.title("Boxplots of Iris Dataset Features")

plt.show()

