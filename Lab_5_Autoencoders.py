#!/usr/bin/env python
# coding: utf-8

# ## Lab 5 - PCA, Autoencoders
# 
# #### Malina-Elena Cantemir

# In[1]:


import sklearn
import pyod
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


# ### Ex. 1
# 
# 1. In the first exercise you will generate a 3D dataset with 500 points using `np.random.multivariate_normal` function with the mean vector **[5, 10, 2]** and the covariance matrix **[[3, 2, 2], [2, 10, 1], [2, 1, 2]]** and plot it (3D). Then you will perform the PCA steps from the course (center data, compute covariance matrix, EVD). 
# 
# 2. Plot in the same figure both the cumulative explained variance (computed with the sorted [descending] eigenvalues and the `numpy.cumsum` function) with the `pyplot.step` function and the individual variances (respecting the order) - using the `pyplot.bar` function. 
# 
# 3. Project the data in the new space and identify the outliers based on the deviation of the values over the dimension corresponding to the 3rd principal component (compared to the mean of all the values of the same component). Use **0.1** as contamination rate and the `numpy.quantile` function in order to find the corresponding threshold and predict the labels. Plot the dataset again (using a different color for points labeled as anomalies). Repeat the same steps for the second principal component. 
# 
# 4. Project the data in the new space and identify the outliers based on the normalized distance (by the corresponding standard deviation) of the data points to the centroid (in the new space) along all the principal components (follow the steps from the algorithm in the first part of the lab). Plot the dataset again (using a different color for points labeled as anomalies)

# In[2]:


mean = np.array([5,10,2])
cov = np.array([[3, 2, 2], [2, 10, 1], [2, 1, 2]])

data = np.random.multivariate_normal(mean,cov, size = 500)

fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(7, 7))
ax = fig.add_subplot(1, 1,1, projection='3d')
ax.scatter(data[:, 0],data[:, 1],data[:, 2])
ax.set_title('Points')
plt.show()


# In[3]:


data_centered = data - mean.T
cov_matrix = np.cov(data_centered.T)
# from numpy.linalg import eig
eig_values, eig_vectors = np.linalg.eig(cov_matrix)


# In[4]:


# taken fron Hands-On ML w/ Scikit-Learn, Keras and TensorFlow book
X_centered = data - data.mean(axis=0)
U, s, Vt = np.linalg.svd(X_centered)
c1=Vt.T[:,0]
c2=Vt.T[:,1]
c3=Vt.T[:,2]
# W2 = Vt.T[:,:2]
X2D = X_centered.dot(Vt.T) 
#Vt.T is equivalent to eig_vectors


# In[6]:


inverted_variances = np.sort(eig_values)[::-1].real

cummulative_var = np.cumsum(inverted_variances)

fig,ax = plt.subplots(1,1,figsize=(6,6))
ax.bar(np.arange(1, len(inverted_variances)+1), inverted_variances, zorder=1)
ax.step(np.arange(1, len(inverted_variances)+1), cummulative_var, "r" , zorder=2)
ax.set_xlabel("PCA components")
# plt.legend()
plt.show()
# work in progress


# 3. Project the data in the new space and identify the outliers based on the deviation of the values over the dimension corresponding to the 3rd principal component (compared to the mean of all the values of the same component). Use **0.1** as contamination rate and the `numpy.quantile` function in order to find the corresponding threshold and predict the labels. Plot the dataset again (using a different color for points labeled as anomalies). Repeat the same steps for the second principal component. 

# In[7]:


projected_data = data_centered.dot(eig_vectors).real # otherwise we get complex numbers....


# In[17]:


labels_c3 = projected_data[:,2] > np.quantile(np.mean(projected_data[:,2]),q=0.90).astype(int)

from matplotlib.colors import ListedColormap
cmap = ListedColormap(["dodgerblue", "lightcoral"])

fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(7, 7))
ax = fig.add_subplot(1, 1,1, projection='3d')
scatter = ax.scatter(projected_data[:, 0], projected_data[:, 1],projected_data[:, 2],c=labels_c3, cmap=cmap)
handles, _ = scatter.legend_elements()
plt.legend(handles=handles, labels=["Inlier", "Outlier"], title="Legend",loc='lower right')
ax.set_title('Points, labeled by 3rd component outliers')
plt.show()


# In[21]:


labels_c2 = projected_data[:,1] > np.quantile(np.mean(projected_data[:,1]),q=0.90).astype(int)


fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(7, 9))
ax = fig.add_subplot(1, 1,1, projection='3d')
scatter = ax.scatter(data[:, 0], data[:, 1],data[:, 2],c=labels_c2, cmap=cmap)
handles, _ = scatter.legend_elements()
plt.legend(handles=handles, labels=["Inlier", "Outlier"], title="Legend",loc='lower right')
ax.set_title('Points, labeled by 2nd component outliers', y = 1.3)
ax.view_init(elev=55, azim=-165, roll=-135)
plt.show()
# plt.close()


# 4. Project the data in the new space and identify the outliers based on the normalized distance (by the corresponding standard deviation) of the data points to the centroid (in the new space) along all the principal components (follow the steps from the algorithm in the first part of the lab). Plot the dataset again (using a different color for points labeled as anomalies)

# In[ ]:


# no idea
# Mahalanobis distance?


# ### Ex. 2
# 
# 1. In this exercise you will use the shuttle dataset. Split the data in a training set and a testing set (60% of data). Standardize your data and fit a `pyod.models.pca.PCA` model with the training set using the real contamination rate of the training set. Plot the cumulative explained variance and the individual variances as in the previous exercise (you can access the variances with the **explained_variance** attribute). 
# 
# 2. Compute the balanced accuracy for both the train and test sets. Then fit the `pyod.models.kpca.KPCA` model with the same training data and compute the scores again.

# In[29]:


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


# In[23]:


from pyod.models.pca import PCA
from sklearn.metrics import balanced_accuracy_score

clf_pca = PCA(contamination=0.07, random_state=42)
clf_pca.fit(X_train)
y_train_pred = clf_pca.labels_
y_test_pred = clf_pca.predict(X_test)

variance = clf_pca.explained_variance_


# In[ ]:


inverted_variances = np.sort(variance)[::-1]

cummulative_var = np.cumsum(inverted_variances)

fig,ax = plt.subplots(1,1,figsize=(6,6))
ax.bar(np.arange(1, len(inverted_variances)+1), inverted_variances, zorder=1)
ax.step(np.arange(1, len(inverted_variances)+1), cummulative_var, "r" , zorder=2)
ax.set_xlabel("PCA components")
plt.show()


# In[25]:


print(f'BA, training, PCA: {balanced_accuracy_score(y_train, y_train_pred):.3f}')
print(f'BA, testing, PCA: {balanced_accuracy_score(y_test, y_test_pred):.3f}')


# In[ ]:


# very slow for some reason
# 26 minutes to finish!! 
from pyod.models.kpca import KPCA

clf_kpca = KPCA(contamination=0.07, random_state=42)
clf_kpca.fit(X_train)
y_train_pred_kpca = clf_kpca.labels_
y_test_pred_kpca = clf_kpca.predict(X_test)

print(f'BA, training, KPCA: {balanced_accuracy_score(y_train, y_train_pred_kpca):.3f}')
print(f'BA, testing, KPCA: {balanced_accuracy_score(y_test, y_test_pred_kpca):.3f}')


# BA, training, KPCA: 0.623
# 
# BA, testing, KPCA: 0.745

# ### Ex. 3
# 
# 1. In this exercise you will use the shuttle dataset from ODDS. Load the data using `scipy.io.loadmat()` and use `train_test_split()` to split it into train and test subsets (use 50% of data for testing). Use min-max normalization to bring your train data in the [0-1] range. 
# 
# 2. Design an Autoencoder class that subclasses `keras.Model`. Use the `keras.Sequential` model to create encoder and decoder submodels that contain only `keras.layers.Dense` layers. The 2 submodels should contain layers with [8, 5, 3] and [5, 8, 9] output units. Use **relu** activation function for each layer except the last one (from the decoder), which will use **sigmoid** activation. 
# 
# 3. Compile your model using **adam** optimizer and **mse** loss and fit it with your training data using **100 epochs** and a batch size of **1024** (use the test data as validation data in the trainig process). Plot the training and validation loss. 
# 
# 4. In order to obtain the scores for the training data pass it through the autoencoder and get the reconstruction error for each sample. Compute a threshold that will be used to classify data with the `numpy.quantile` function and the contamination rate of the dataset. Compute the balanced accuracy for both the training and testing set.

# In[102]:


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

X_train, X_test = train_test_split(data, test_size=0.50, random_state=42)

y_train = X_train[:,-1].astype(int)
y_test = X_test[:,-1].astype(int)

X_train = X_train[:, 0:-1]
X_test = X_test[:, 0:-1]

from sklearn.preprocessing import MinMaxScaler

X_train = MinMaxScaler().fit_transform(X_train)
X_test = MinMaxScaler().fit_transform(X_test)


# 
# 2. Design an Autoencoder class that subclasses `keras.Model`. Use the `keras.Sequential` model to create encoder and decoder submodels that contain only `keras.layers.Dense` layers. The 2 submodels should contain layers with [8, 5, 3] and [5, 8, 9] output units. Use **relu** activation function for each layer except the last one (from the decoder), which will use **sigmoid** activation. 

# In[103]:


# taken from here: https://www.tensorflow.org/tutorials/generative/autoencoder#third_example_anomaly_detection

import tensorflow as tf
from tensorflow import keras

class AnomalyDetector(tf.keras.Model):
  def __init__(self):
    super(AnomalyDetector, self).__init__()
    self.encoder = tf.keras.models.Sequential([
        keras.layers.Dense(8, activation = "relu"),
        keras.layers.Dense(5, activation = "relu"),
        keras.layers.Dense(3, activation = "relu")])

    self.decoder = tf.keras.models.Sequential([
        keras.layers.Dense(5, activation = "relu"),
        keras.layers.Dense(8, activation = "relu"),
        keras.layers.Dense(9, activation = "sigmoid")])

  def call(self, x):
    encoded = self.encoder(x)
    decoded = self.decoder(encoded)
    return decoded

autoencoder = AnomalyDetector()


# 3. Compile your model using **adam** optimizer and **mse** loss and fit it with your training data using **100 epochs** and a batch size of **1024** (use the test data as validation data in the trainig process). Plot the training and validation loss. 

# In[104]:


autoencoder.compile(optimizer='adam', loss='mse')

history = autoencoder.fit(X_train, X_train,
                epochs=100,
                batch_size=1024,
                shuffle=True,
                validation_data=(X_test, X_test))

plt.plot(figsize=(8,5))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.grid(True)
plt.gca().set_ylim(0,0.025)
plt.legend()
plt.xlabel("Epochs")
plt.show()


# 4. In order to obtain the scores for the training data pass it through the autoencoder and get the reconstruction error for each sample. Compute a threshold that will be used to classify data with the `numpy.quantile` function and the contamination rate of the dataset. Compute the balanced accuracy for both the training and testing set.

# In[107]:


reconstructions = autoencoder.predict(X_train)
train_loss = tf.keras.losses.mse(reconstructions, X_train)

threshold = np.quantile(train_loss, q=0.93)

reconstructions_test = autoencoder.predict(X_test)
test_loss = tf.keras.losses.mse(reconstructions_test, X_test)

preds_train = tf.math.greater(train_loss, threshold)
preds_test = tf.math.greater(test_loss, threshold)
# greater outputs 0 for low reconstruction error = not anomaly; 1 = high error = likely anomaly
# less outputs 0 = false = high reconstruction error (anomalies); true (1 = true = low reconstruction error (not anomalous samples) 

print(f'BA, training: {balanced_accuracy_score(y_train, preds_train):.3f}')
print(f'BA, testing: {balanced_accuracy_score(y_test, preds_test):.3f}')


# ### Ex. 4
# 
# 1. In this exercise we will use the mnist dataset from `tensorflow.keras.datasets.mnist`. After you load the dataset with `tensorflow.keras.datasets.mnist.load_data()` you will normalize it by dividing with 255. In order to simulate anomalies, you will add some noise to the images with `tensorflow.random.normal` (multiplied by a factor of 0.35). You will use `tensorflow.clip_by_value` to keep the range of the pixels [0, 1].
# 
# 

# In[108]:


from keras.datasets import mnist
import numpy as np
(X_train, y_train), (X_test, y_test) = mnist.load_data()


# In[ ]:


# taken from here: https://www.tensorflow.org/tutorials/generative/autoencoder#second_example_image_denoising

X_train = X_train.astype('float32') / 255.
X_test = X_test.astype('float32') / 255.

X_train = X_train[..., tf.newaxis] 
X_test = X_test[..., tf.newaxis]

# this is required to reshape the arrays from 600000 x 28 x 28 to 600000 x 28 x 28 X 1
# otherwise the convolutional layer dimensions don't match as they should

X_train_noise = tf.clip_by_value(X_train + 0.35 * tf.random.normal(shape = tf.shape(X_train)),0,1)
X_test_noise = tf.clip_by_value(X_test + 0.35 * tf.random.normal(shape = tf.shape(X_test)),0,1)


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

# In[132]:


class ConvAutoEncoder(tf.keras.Model):
  def __init__(self):
    super(ConvAutoEncoder, self).__init__()
    self.encoder = tf.keras.models.Sequential([
        # keras.layers.Input(shape=(28, 28, 1)),
        keras.layers.Conv2D(filters = 8, kernel_size = 3, strides = 2, padding="same", activation = "relu"),
        keras.layers.Conv2D(filters = 4, kernel_size = 3, strides = 2, padding="same", activation = "relu")])

    self.decoder = tf.keras.models.Sequential([
        keras.layers.Conv2DTranspose(filters = 4, kernel_size = 3, strides = 2, padding="same", activation = "relu"),
        keras.layers.Conv2DTranspose(filters = 8, kernel_size = 3, strides = 2, padding="same", activation = "relu"),
        keras.layers.Conv2D(filters = 1, kernel_size = 3, strides = 1, padding="same", activation = "sigmoid")])

  def call(self, x):
    encoded = self.encoder(x)
    decoded = self.decoder(encoded)
    return decoded

conv_autoencoder = ConvAutoEncoder()


# 3. Compile your model using **adam** optimizer and **mse** loss and fit it with your training data using **10 epochs** and a batch size of **64** (use the test data as validation data in the training process). Use only the original train data for training. 
# 
# Compute the reconstruction loss for the training data and a threshold (that will be the mean of the reconstruction errors + their standard deviation). 
# 
# Based on the threshold and the obtained reconstruction errors classify both the original test images and the ones that have the added noise (and compute the corresponding accuracy).

# In[133]:


conv_autoencoder.compile(optimizer='adam', loss='mse')

history_conv_ae = conv_autoencoder.fit(X_train, X_train,
                epochs=10,
                batch_size=64,
                shuffle=True,
                validation_data=(X_test, X_test))


# In[ ]:


# confused about what exactly are we thresholding on
# because original labels go from 0 to 9
# so what kind of accuracy are we computing if we're not training on the labels?
# was i supposed to only make a few X samples noisy?

reconstruction_train = conv_autoencoder.predict(X_train)
# train_loss = tf.keras.losses.mse(reconstruction_train, X_train)

threshold = np.mean(train_loss) + np.std(train_loss)
# preds_train = tf.math.less(train_loss, threshold)

train_loss = tf.reduce_mean(tf.square(X_train - reconstruction_train), axis=(1, 2, 3)).numpy()

preds_train = (train_loss > threshold).astype(int)
print(f"Accuracy, training: {accuracy_score(y_train, preds_train):.3f}")



# reconstructions_test_og = autoencoder.predict(X_test)
# reconstructions_test_noise = autoencoder.predict(X_test_noise)

# -----------------------------------------------------------------

# test_loss = tf.keras.losses.mse(reconstructions_test, X_test)
# preds_test = tf.math.less(test_loss, threshold)
# print(f'BA, testing: {balanced_accuracy_score(y_test, preds_test):.3f}')


# 4. Plot in the same figure, on four rows, 5 test images: on the first row the original ones, on the second one - the images with the added noise, on the third, the reconstructed images obtained from the original ones and on the last row the reconstructed images obtained from the images with added noise.

# In[134]:


encoded_imgs_og = conv_autoencoder.encoder(X_test).numpy()
decoded_imgs_og = conv_autoencoder.decoder(encoded_imgs_og).numpy()

encoded_imgs = conv_autoencoder.encoder(X_test_noise).numpy()
decoded_imgs = conv_autoencoder.decoder(encoded_imgs).numpy()


# In[137]:


n = 5
plt.figure(figsize=(20, 8))
for i in range(n):

    # original, no noise
    ax = plt.subplot(4, n, i + 1)
    plt.title("original")
    plt.imshow(tf.squeeze(X_test[i]))
    plt.gray()
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

    # display original + noise
    bx = plt.subplot(4, n, i + n + 1)
    plt.title("original + noise")
    plt.imshow(tf.squeeze(X_test_noise[i]))
    plt.gray()
    bx.get_xaxis().set_visible(False)
    bx.get_yaxis().set_visible(False)

    # display reconstruction
    cx = plt.subplot(4, n, i + 2 * n + 1)
    plt.title("reconstructed, no noise")
    plt.imshow(tf.squeeze(decoded_imgs_og[i]))
    plt.gray()
    cx.get_xaxis().set_visible(False)
    cx.get_yaxis().set_visible(False)

    # display reconstruction
    dx = plt.subplot(4, n, i + 3 * n + 1)
    plt.title("reconstructed, from noise")
    plt.imshow(tf.squeeze(decoded_imgs[i]))
    plt.gray()
    dx.get_xaxis().set_visible(False)
    dx.get_yaxis().set_visible(False)

plt.suptitle("Convolutional AE, w/o denoising", size = 20)   
plt.show()


# 5. Modify the training stage in order to obtain a Denoising Autoencoder and print the same figure again.

# In[119]:


conv_autoencoder.fit(X_train_noise, X_train,
                epochs=10,
                batch_size=64,
                shuffle=True,
                validation_data=(X_test_noise, X_test))


# In[122]:


encoded_imgs = conv_autoencoder.encoder(X_test_noise).numpy()
decoded_imgs = conv_autoencoder.decoder(encoded_imgs).numpy()

encoded_imgs_og = conv_autoencoder.encoder(X_test).numpy()
decoded_imgs_og = conv_autoencoder.decoder(encoded_imgs_og).numpy()


# In[ ]:


n = 5
plt.figure(figsize=(20, 8))
for i in range(n):

    # original, no noise
    ax = plt.subplot(4, n, i + 1)
    plt.title("original")
    plt.imshow(tf.squeeze(X_test[i]))
    plt.gray()
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

    # display original + noise
    bx = plt.subplot(4, n, i + n + 1)
    plt.title("original + noise")
    plt.imshow(tf.squeeze(X_test_noise[i]))
    plt.gray()
    bx.get_xaxis().set_visible(False)
    bx.get_yaxis().set_visible(False)

    # display reconstruction
    cx = plt.subplot(4, n, i + 2 * n + 1)
    plt.title("reconstructed, no noise")
    plt.imshow(tf.squeeze(decoded_imgs_og[i]))
    plt.gray()
    cx.get_xaxis().set_visible(False)
    cx.get_yaxis().set_visible(False)

    # display reconstruction
    dx = plt.subplot(4, n, i + 3 * n + 1)
    plt.title("reconstructed, from noise")
    plt.imshow(tf.squeeze(decoded_imgs[i]))
    plt.gray()
    dx.get_xaxis().set_visible(False)
    dx.get_yaxis().set_visible(False)

plt.suptitle("Denoising AE", size = 20)       
plt.show()

