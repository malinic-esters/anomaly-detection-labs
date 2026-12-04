#!/usr/bin/env python
# coding: utf-8

# ## Lab 5 - PCA, Autoencoders
# 
# #### Malina-Elena Cantemir

# In[7]:


import sklearn
import pyod
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import keras


# ### Ex. 1
# 
# 1. In the first exercise you will generate a 3D dataset with 500 points using `np.random.multivariate_normal` function with the mean vector **[5, 10, 2]** and the covariance matrix **[[3, 2, 2], [2, 10, 1], [2, 1, 2]]** and plot it (3D). Then you will perform the PCA steps from the course (center data, compute covariance matrix, EVD). 
# 
# 2. Plot in the same figure both the cumulative explained variance (computed with the sorted [descending] eigenvalues and the `numpy.cumsum` function) with the `pyplot.step` function and the individual variances (respecting the order) - using the `pyplot.bar` function. 
# 
# 3. Project the data in the new space and identify the outliers based on the deviation of the values over the dimension corresponding to the 3rd principal component (compared to the mean of all the values of the same component). Use **0.1** as contamination rate and the `numpy.quantile` function in order to find the corresponding threshold and predict the labels. Plot the dataset again (using a different color for points labeled as anomalies). Repeat the same steps for the second principal component. 
# 
# 4. Project the data in the new space and identify the outliers based on the normalized distance (by the corresponding standard deviation) of the data points to the centroid (in the new space) along all the principal components (follow the steps from the algorithm in the first part of the lab). Plot the dataset again (using a different color for points labeled as anomalies)

# In[16]:


mean = np.array([5,10,2])
cov = np.array([[3, 2, 2], [2, 10, 1], [2, 1, 2]])

data = np.random.multivariate_normal(mean,cov, size = 500)

fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(7, 7))
ax = fig.add_subplot(1, 1,1, projection='3d')
ax.scatter(data[:, 0],data[:, 1],data[:, 2])
ax.set_title('Points')
plt.show()


# In[ ]:


data_centered = data - mean.T
cov_matrix = np.cov(data_centered.T)
# from numpy.linalg import eig
eig_values, eig_vectors = np.linalg.eig(cov_matrix)


# In[ ]:


# taken fron Hands-On ML w/ Scikit-Learn, Keras and TensorFlow book
X_centered = data - data.mean(axis=0)
U, s, Vt = np.linalg.svd(X_centered)
c1=Vt.T[:,0]
c2=Vt.T[:,1]
c3=Vt.T[:,2]
# W2 = Vt.T[:,:2]
X2D = X_centered.dot(Vt.T) 


# In[ ]:





# ### Ex. 2
# 
# 1. In this exercise you will use the shuttle dataset. Split the data in a training set and a testing set (60% of data). Standardize your data and fit a `pyod.models.pca.PCA` model with the training set using the real contamination rate of the training set. Plot the cumulative explained variance and the individual variances as in the previous exercise (you can access the variances with the **explained_variance** attribute). 
# 
# 2. Compute the balanced accuracy for both the train and test sets. Then fit the `pyod.models.kpca.KPCA` model with the same training data and compute the scores again.

# In[2]:


import scipy.io as sio
import os

shuttle = sio.loadmat('shuttle.mat')
# print(shuttle)

remove = ["__header__", "__globals__", "__version__"]

for key in remove:
    shuttle.pop(key, None)

values = list(shuttle.values())

data = np.array(np.hstack((values[0],values[1].astype(int))))

from sklearn.model_selection import train_test_split
from pyod.utils.utility import standardizer

X_train, X_test = train_test_split(data, test_size=0.60, random_state=42)

y_train = X_train[:,-1].astype(int)
y_test = X_test[:,-1].astype(int)

X_train = X_train[:, 0:-1]
X_test = X_test[:, 0:-1]

X_train, X_test = standardizer(X_train, X_test)


# In[3]:


from pyod.models.pca import PCA
from sklearn.metrics import balanced_accuracy_score

clf_pca = PCA(contamination=0.07, random_state=42)
clf_pca.fit(X_train)
y_train_pred = clf_pca.labels_
y_test_pred = clf_pca.predict(X_test)

variance = clf_pca.explained_variance_


# In[6]:


inverted_variances = np.sort(variance)[::-1]

cummulative_var = np.cumsum(inverted_variances)

plt.bar(range(1, len(inverted_variances)+1),inverted_variances)
plt.step(range(1, len(inverted_variances)+1), cummulative_var,"r")
plt.xlabel("PCA components")
plt.show()
# work in progress


# In[ ]:


print(f'BA, training, PCA: {balanced_accuracy_score(y_train, y_train_pred):.3f}')
print(f'BA, testing, PCA: {balanced_accuracy_score(y_test, y_test_pred):.3f}')


# In[ ]:


# very slow for some reason

from pyod.models.kpca import KPCA

clf_kpca = KPCA(contamination=0.07, random_state=42)
clf_kpca.fit(X_train)
y_train_pred_kpca = clf_kpca.labels_
y_test_pred_kpca = clf_kpca.predict(X_test)

print(f'BA, training, KPCA: {balanced_accuracy_score(y_train, y_train_pred_kpca):.3f}')
print(f'BA, testing, KPCA: {balanced_accuracy_score(y_test, y_test_pred_kpca):.3f}')


# ### Ex. 3
# 
# 1. In this exercise you will use the shuttle dataset from ODDS. Load the data using `scipy.io.loadmat()` and use `train_test_split()` to split it into train and test subsets (use 50% of data for testing). Use min-max normalization to bring your train data in the [0-1] range. 
# 
# 2. Design an Autoencoder class that subclasses `keras.Model`. Use the `keras.Sequential` model to create encoder and decoder submodels that contain only `keras.layers.Dense` layers. The 2 submodels should contain layers with [8, 5, 3] and [5, 8, 9] output units. Use **relu** activation function for each layer except the last one (from the decoder), which will use **sigmoid** activation. 
# 
# 3. Compile your model using **adam** optimizer and **mse** loss and fit it with your training data using **100 epochs** and a batch size of **1024** (use the test data as validation data in the trainig process). Plot the training and validation loss. 
# 
# 4. In order to obtain the scores for the training data pass it through the autoencoder and get the reconstruction error for each sample. Compute a threshold that will be used to classify data with the `numpy.quantile` function and the contamination rate of the dataset. Compute the balanced accuracy for both the training and testing set.

# ### Ex. 4
# 
# 1. In this exercise we will use the mnist dataset from `tensorflow.keras.datasets.mnist`. After you load the dataset with `tensorflow.keras.datasets.mnist.load_data()` you will normalize it by dividing with 255. In order to simulate anomalies, you will add some noise to the images with `tensorflow.random.normal` (multiplied by a factor of 0.35). You will use `tensorflow.clip_by_value` to keep the range of the pixels [0, 1].
# 
# 

# 2. Design a Convolutional Autoencoder class that uses the `keras.Sequential` model to create encoder and decoder submodels that contain `keras.layers.Conv2D` and `keras.layers.Conv2DTranspose` layers. The encoder will contain: 
# 
# • 1 **Conv2D** layer with 8 (3 X 3) filters, relu activation, strides=2 and padding- ’same’ 
# 
# • 1 **Conv2D** layer with 4 (3 X 3) filters and the rest of params as above 
# 
# The decoder will consist of: 
# 
# • 1 **Conv2DTranspose** layer with the same parameters as the last layer of the encoder 
# 
# • 1 **Conv2DTranspose** layer with the same parameters as the first layer of the encoder 
# 
# • 1 **Conv2D** layer with 1 filter with sigmoid activation that will reconstruct the original image

# 3. Compile your model using **adam** optimizer and **mse** loss and fit it with your training data using **10 epochs** and a batch size of **64** (use the test data as validation data in the trainig process). 
# 
# Use only the original train data for training. 
# 
# Compute the reconstruction loss for the training data and a threshold (that will be the mean of the reconstruction errors + their standard deviation). 
# 
# Based on the threshold and the obtained reconstruction errors classify both the original test images and the ones that have the added noise (and compute the corresponding accuracy).

# 4. Plot in the same figure, on four rows, 5 test images: on the first rowthe original ones, on the second one- the images with the added noise, on the third, the reconstructed images obtained from the original ones and on the last row the reconstructed images obtained from the images with added noise.

# 5. Modify the training stage in order to obtain a Denoising Autoencoder and print the same figure again.
