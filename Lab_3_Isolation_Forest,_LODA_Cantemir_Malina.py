#!/usr/bin/env python
# coding: utf-8

# ## Lab 3 - Isolation Forest & LODA
# 
# #### Malina-Elena Cantemir

# In[108]:


# load sklearn-env (Python 3.12.3)

import sklearn
import pyod
import matplotlib.pyplot as plt
import numpy as np
import torch


# ### Ex. 1
# 
# 1. In the first exercise you will design a simpler variant of LODA. First you will generate a 2D dataset that follows a standard normal distribution (500 points) using `sklearn.datasets.make blobs`.
# 
# 2. Then you will randomly generate 5 unit-length projection vectors (you can use `numpy.random.multivariate_normal` with (0, 0) mean and identity matrix as covariance matrix) that will be used to generate 1D histograms (for the projected values). You will compute the corresponding histograms with equal-width bins using `numpy.histogram` (for the range parameter use a larger interval than the range of the projected values). For each histogram compute the probability corresponding to each bin and use them to compute the anomaly score of a sample as the mean of the probabilities (corresponding to each histogram).
# 
# 3. For testing, generate a dataset with 500 points from a uniform distribution (between-3 and 3 using `np.random.uniform`). Plot the points in the test dataset using a colormap (related to the anomaly scores).
# 
# 4. Use different number of bins and see how this affects the score map.

# In[365]:


# adapted from a solution made with gemini

from sklearn.datasets import make_blobs

X, y = make_blobs(n_samples=500, n_features=2)
testing = np.random.uniform(-3,3,size = (500,2))

vectors = np.random.multivariate_normal((0,0), np.identity(n=2), size=5)

magnitude = np.linalg.norm(vectors, axis = 1, keepdims = True)

# default is axis = None ==> single norm over the whole input. not good
# axis = 0 ==> collapses rows to give a norm per column... ndarray size (2, ) 
# axis = 1 ==> collapses columns to give a norm per row. we need axis = 1 because resultant ndarray (5, )
# keepdims=True is important bcz np.linalg.norm spits out a 1D array of 1 dimension, size of 5 (5,). we need a 2D array of 2 dimensions, shape (5,1) size = 5

projection_vectors = vectors / magnitude

def LODA_scratch(X_train, X_test, projection_vectors, n_bins):

    prediction_scores_matrix = np.zeros((500, 5)) # make an empty matrix of zeros of shape 500 x 5 (500 entries, 5 columns each corresponding to a set of projections on each of the 5 vectors)
    # would be better to define this dynamically based on the actual shapes of the input but whatever
    # ------------------------------------------------------------------------------------------------
    # because I'm using make_blobs w/ default settings, the range of possible values in the training data is bigger than the range of testing data
    # so if i used the smaller ranges specified by the testing data to make the histogram, I'd lose values 

    projected_train_full = X_train.dot(projection_vectors.T)
    projected_test_full = X_test.dot(projection_vectors.T)
    all_proj = np.concatenate([projected_train_full, projected_test_full])
    pad = 0.05 * (all_proj.max() - all_proj.min())

    hist_range = (all_proj.min() - 0.05, all_proj.max() + 0.05)

    for i in range(len(projection_vectors)):
        projected_train = X_train.dot(projection_vectors[i,:])

        counts, bin_edges = np.histogram(projected_train, bins=n_bins, range=hist_range) 
        # sorts 500 projections into bins of a histogram. get raw counts, and the determined edges of each bin 
        # getting the bin_edges amounts to "training" the model
        # this will be relevant in just a bit
        probabilities = counts/len(projected_train) # each raw count/bin gets converted into a probability/bin. the probas ofc add up to 1
        projected_test = X_test.dot(projection_vectors[i,:])
        bin_indices = np.digitize(projected_test, bin_edges) - 1 # np.digitize takes the test data projections, compares them to the bin_edges obtained from the TRAINING data, and consequently assigns them to the bins. it returns an array of 500 integers ranging 1-10 corresponding to the bin in which each projected values was placed. -1 is needed to convert from 1-indexing to 0-indexing
        bin_indices = np.clip(bin_indices, 0, n_bins - 1) # i guess this is needed for edge cases to make sure they don't land in an non-existent bin as a result of the 0/1-indexing issue

        prediction_scores_matrix[:, i] = probabilities[bin_indices] # every entry in bin_indices is matched with the calculated probability per bin that matches its index. then all those 500 probabilities are sorted in a column of the 500 x 5 of 0s made at the beginning 

    scores = np.mean(prediction_scores_matrix, axis = 1)
    return scores



fig,ax = plt.subplots(nrows=1, ncols=2, figsize=(10, 5))

sc0 = ax[0].scatter(X[:, 0],X[:, 1], c = LODA_scratch(X, X, projection_vectors, 10), vmin=0, vmax=np.max(LODA_scratch(X, X, projection_vectors, 10)))
ax[0].set_title('Training data')
fig.colorbar(sc0, ax=ax[0], label='Mean Probability (Score)')

sc1 = ax[1].scatter(testing[:, 0],testing[:, 1], c = LODA_scratch(X, testing, projection_vectors, 10),vmin=0, vmax=np.max(LODA_scratch(X, X, projection_vectors, 10)))
ax[1].set_title('Testing data')
fig.colorbar(sc1, ax=ax[1], label='Mean Probability (Score)')

plt.show()


# In[366]:


n_bins = [3, 5,10,20,50,100,200]

for bins in n_bins:
    fig,ax = plt.subplots(nrows=1, ncols=2, figsize=(8, 4))

    sc0 = ax[0].scatter(X[:, 0],X[:, 1], c = LODA_scratch(X, X, projection_vectors, bins), vmin=0, vmax=np.max(LODA_scratch(X, X, projection_vectors, bins)))
    ax[0].set_title('Training data')
    fig.colorbar(sc0, ax=ax[0], label='Mean Probability (Score)')

    sc1 = ax[1].scatter(testing[:, 0],testing[:, 1], c = LODA_scratch(X, testing, projection_vectors, bins),vmin=0, vmax=np.max(LODA_scratch(X, X, projection_vectors, bins)))
    ax[1].set_title('Testing data')
    fig.colorbar(sc1, ax=ax[1], label='Mean Probability (Score)')
    plt.suptitle(f'LODA scoremap, n_bins={bins}')
    plt.show()


# The more bins we use, particularly the better performance gets in situations where training data has a bunch of distinct clusters, as they're better able to identify each centre and define anomalies relative to each of those clusters. 
# But in the testing data, the uniform distribution of points means we see these stripes more than anything else, that get narrower and narrower and increasingly lower in value the further they move away from some area in the graph identified as an origin (meaning they're "more likely to be anomalies", even though that's not really possible in a uniform set like this.

# ### Ex. 2
# 
# 1. In this exercise we will try to see how the standard Isolation Forest algorithm introduces some artifacts when computing the anomaly scores. You will generate 2 clusters of 2-dimensional data using `make_blobs()` function. The 2 clusters will have (10, 0) and (0, 10) as centers, 1 as standard deviation and 500 samples each.
# 
# 2. You will fit an IForest model (from `pyod.models.iforest`) using this data (and a contamination rate of 0.02). Test data will be generated from a uniform distribution over the interval (-10, 20) using `np.random.uniform()` and will contain 1000 samples.
# 
# 3. Find the anomaly scores for the test data and plot the samples using a colormap (related to the anomaly scores). Observe the artefacts introduced by the axis-parallel separating hyperplanes used by standard IForest.
# 
# 4. Repeat the same procedure for Deep Isolation Forest model (DIF from pyod.models.dif) and LODA(from pyod.models.loda) and use 3 subplots for the 3 figures.
# 
# 5. Try different number of neurons for the hidden layers used by DIF and different number of bins for LODA. Try to explain why the score maps for LODA look that way.
# 
# 6. Redo all the steps in 3D (use (0, 10, 0) and (10, 0 , 10) as centers for the two clusters).

# In[367]:


X, y = make_blobs(n_samples=[500,500], centers=[(10,0),(0,10)], cluster_std = [1,1], n_features=2, random_state=2)

test_data = np.transpose(np.array(np.vstack((np.random.uniform(-10, 20, size = 1000),np.random.uniform(-10, 20, size = 1000)))))


# In[368]:


from matplotlib.colors import ListedColormap

cmap = ListedColormap(["#e584d0", "#14699a"])

fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(10, 5))
ax[0].scatter(X[:, 0],X[:, 1], c = y, cmap = cmap)
ax[0].set_title('Training samples')

ax[1].scatter(test_data[:, 0],test_data[:, 1], c = "red")
ax[1].set_title('Testing samples')

plt.show()

# When ax is a 1D NumPy array (like here, a 1 x 2), it needs indexing with ax[0] and ax[1]!!


# In[370]:


X, y = make_blobs(n_samples=[500,500], centers=[(10,0),(0,10)], cluster_std = [1,1], n_features=2, random_state=2)

test_data = np.transpose(np.array(np.vstack((np.random.uniform(-10, 20, size = 1000),np.random.uniform(-10, 20, size = 1000)))))

from pyod.models.iforest import IForest

clf_forest = IForest(contamination=0.02, random_state=33)
clf_forest.fit(X)

test_scores = clf_forest.decision_function(test_data)
test_labels_iforest = clf_forest.predict(test_data)

from matplotlib.colors import ListedColormap
cmap = ListedColormap(["#7025ba", "#ff7f0e"])

plt.scatter(test_data[:, 0],test_data[:, 1], c = test_labels_iforest, cmap = cmap)
plt.title("IForest samples")
plt.show()


# In[372]:


import warnings

warnings.filterwarnings(
    "ignore",
    module="torch"
) #pin_memory=True from torch which DIF uses, but i don't have any accelerators so...

from pyod.models.dif import DIF
clf_dif = DIF(contamination = 0.02, hidden_neurons=[200,100])
clf_dif.fit(X)
test_labels_DIF = clf_dif.predict(test_data)

plt.scatter(test_data[:, 0],test_data[:, 1], c = test_labels_DIF, cmap = cmap)
plt.title("DIF samples")
plt.show()


# In[394]:


from pyod.models.loda import LODA

clf_loda = LODA(contamination = 0.02, n_bins = 9)
clf_loda.fit(X)
test_labels_LODA = clf_loda.predict(test_data)

plt.scatter(test_data[:, 0],test_data[:, 1], c = test_labels_LODA, cmap = cmap)
plt.title("LODA samples")
plt.show()


# In[51]:


fig,ax = plt.subplots(nrows=1, ncols=3, figsize=(15, 5))

ax[0].scatter(test_data[:, 0],test_data[:, 1], c = test_labels_iforest, cmap = cmap)
ax[0].set_title('IForest')

ax[1].scatter(test_data[:, 0],test_data[:, 1], c = test_labels_DIF, cmap = cmap)
ax[1].set_title('DIF')

ax[2].scatter(test_data[:, 0],test_data[:, 1],c = test_labels_LODA, cmap = cmap)
ax[2].set_title('LODA')


plt.show()


# Redo all the steps in 3D (use (0, 10, 0) and (10, 0 , 10) as centers for the two clusters).

# In[ ]:


X3, y3 = make_blobs(n_samples=[500,500], centers=[(0,10,0),(10,0,10)], cluster_std = [1,1], n_features=3, random_state=2)

test_data_3d = np.transpose(np.array(np.vstack((np.random.uniform(-10, 20, size = 1000),np.random.uniform(-10, 20, size = 1000),np.random.uniform(-10, 20, size = 1000)))))




# In[57]:


fig,ax = plt.subplots(nrows=1, ncols=2, figsize=(20,10))

ax = fig.add_subplot(1, 2, 1, projection='3d')
ax.scatter(X3[:, 0],X3[:, 1],X3[:, 2], c = y3, cmap=cmap)
ax.set_title('Blobs')

ax = fig.add_subplot(1, 2, 2, projection='3d')
ax.scatter(test_data_3d[:, 0],test_data_3d[:, 1],test_data_3d[:, 2], c = "red")
ax.set_title('Testing')

# ax = fig.add_subplot(1, 3, 3, projection='3d')
# ax.scatter(x_transpose[:, 0],x_transpose[:, 1],x_transpose[:, 2], c = mv_z_outliers_2, cmap=cmap)
# ax.set_title('Euclidean distance Z-score prediction')

plt.show()


# In[59]:


clf_forest = IForest(contamination=0.02, random_state=33)
clf_forest.fit(X3)
# test_scores = clf_forest.decision_function(test_data)
test_labels_iforest_3d = clf_forest.predict(test_data_3d)

clf_dif = DIF(contamination = 0.02, random_state = 33, hidden_neurons=[200,100])
clf_dif.fit(X3)
test_labels_DIF_3d = clf_dif.predict(test_data_3d)

clf_loda = LODA(contamination = 0.02, n_bins = 10 , random_state = 33)
clf_loda.fit(X3)
test_labels_LODA_3d = clf_loda.predict(test_data_3d)



fig, ax = plt.subplots(nrows=1, ncols=3, figsize=(21,7))

ax = fig.add_subplot(1, 3, 1, projection='3d')
ax.scatter(test_data_3d[:, 0],test_data_3d[:, 1],test_data_3d[:, 2], c = test_labels_iforest_3d, cmap=cmap)
ax.set_title('IForest')

ax = fig.add_subplot(1, 3, 2, projection='3d')
ax.scatter(test_data_3d[:, 0],test_data_3d[:, 1],test_data_3d[:, 2], c = test_labels_DIF_3d, cmap=cmap)
ax.set_title('DIF')

ax = fig.add_subplot(1, 3, 3, projection='3d')
ax.scatter(test_data_3d[:, 0],test_data_3d[:, 1],test_data_3d[:, 2], c = test_labels_LODA_3d, cmap=cmap)
ax.set_title('LODA')

plt.show()


# ### Ex. 3
# 
# 1. For this exercise we will need the shuttle dataset from ODDS (https://odds.cs.stonybrook.edu/shuttle-dataset/). Load the data using `scipy.io.loadmat()` and use `train_test_split()` to split it into train and test subsets (use 40% of data for testing). Normalize your data accordingly.
# 
# 2. Fit IForest, LODA and DIF using the training data and compute the balanced accuracy (BA) and the area under the curve (ROC-AUC using `sklearn.metrics.roc_auc_score`) for each model. Compute the mean BA and ROC AUC obtained for 10 different train-test splits for each of the models.

# In[64]:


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

X_train, X_test = train_test_split(data, test_size=0.40, random_state=42)

y_train = X_train[:,-1].astype(int)
y_test = X_test[:,-1].astype(int)

X_train = X_train[:, 0:-1]
X_test = X_test[:, 0:-1]

X_train, X_test = standardizer(X_train, X_test)


# In[ ]:


clf_forest = IForest(contamination=0.07, random_state=33)
clf_forest.fit(X_train)
# test_scores = clf_forest.decision_function(test_data)
test_labels_iforest_3d = clf_forest.predict(X_test)

clf_dif = DIF(contamination = 0.07, random_state = 33, hidden_neurons=[500,100])
clf_dif.fit(X_train)
test_labels_DIF_3d = clf_dif.predict(X_test)

clf_loda = LODA(contamination = 0.07, n_bins = 480 , random_state = 33)
clf_loda.fit(X_train)
test_labels_LODA_3d = clf_loda.predict(X_test)


# In[96]:


clf_loda = LODA(contamination = 0.07, n_bins = 480 , random_state = 33)
clf_loda.fit(X_train)
test_labels_LODA_3d = clf_loda.predict(X_test)

from sklearn.metrics import balanced_accuracy_score, roc_auc_score

print(f'IForest: BA = {balanced_accuracy_score(y_test, test_labels_iforest_3d):.3f} | ROC-AUC = {roc_auc_score(y_test, test_labels_iforest_3d):.3f} ')
print(f'DIF: BA = {balanced_accuracy_score(y_test, test_labels_DIF_3d):.3f} | ROC-AUC = {roc_auc_score(y_test, test_labels_DIF_3d):.3f} ')
print(f'LODA: BA = {balanced_accuracy_score(y_test, test_labels_LODA_3d):.3f} | ROC-AUC = {roc_auc_score(y_test, test_labels_LODA_3d):.3f} ')

