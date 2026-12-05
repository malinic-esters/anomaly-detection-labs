#!/usr/bin/env python
# coding: utf-8

# ## Lab 3 - Isolation Forest & LODA
# 
# #### Malina-Elena Cantemir

# In[1]:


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

# In[2]:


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


# In[3]:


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
# But in the testing data, the uniform distribution of points means we see concentric stripes that decrease in value the further they move away from some area in the graph identified as an origin - meaning they're "more likely to be anomalies", even though that's not really possible in a uniform set like this.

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

# In[4]:


from sklearn.datasets import make_blobs

X, y = make_blobs(n_samples=[500,500], centers=[(10,0),(0,10)], cluster_std = [1,1], n_features=2, random_state=2)

test_data = np.transpose(np.array(np.vstack((np.random.uniform(-10, 20, size = 1000),np.random.uniform(-10, 20, size = 1000)))))


# In[6]:


fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(10, 5))
ax[0].scatter(X[:, 0],X[:, 1], c ="darkmagenta" ,s=7)
ax[0].set_title('Training samples')
ax[0].set_xlim(-10, 20)
ax[0].set_ylim(-10, 20)

ax[1].scatter(test_data[:, 0],test_data[:, 1], c = "darkmagenta",s=7)
ax[1].set_title('Testing samples')
# plt.xlim(-10, 20)
plt.show()

# When ax is a 1D NumPy array (like here, a 1 x 2), it needs indexing with ax[0] and ax[1]!!


# In[7]:


from pyod.models.iforest import IForest

clf_forest = IForest(contamination=0.02, random_state=33)
clf_forest.fit(X)

test_scores = clf_forest.decision_function(test_data)
test_labels_iforest = clf_forest.predict(test_data)

from matplotlib.colors import ListedColormap
cmap = ListedColormap(["dodgerblue", "lightcoral"])

scatter = plt.scatter(test_data[:, 0],test_data[:, 1], c = test_labels_iforest, cmap = cmap, s = 10)
handles, _ = scatter.legend_elements()
plt.legend(handles=handles, labels=["Inlier", "Outlier"], title="Legend",loc='lower right')
plt.title("IForest samples")
plt.show()


# In[8]:


import warnings

warnings.filterwarnings("ignore", module="torch") #pin_memory=True from torch which DIF uses, but i don't have any accelerators so...

from pyod.models.dif import DIF
clf_dif = DIF(contamination = 0.02, random_state=33)
clf_dif.fit(X)
test_labels_DIF = clf_dif.predict(test_data)

scatter=plt.scatter(test_data[:, 0],test_data[:, 1], c = test_labels_DIF, cmap = cmap,s = 10)
handles, _ = scatter.legend_elements()
plt.legend(handles=handles, labels=["Inlier"],loc='lower right')
plt.title("DIF samples")
plt.show()


# DIF uses "deep representation ensemble to achieve non-linear isolation" of data. DIF is meant to address the issue of artefacts introduced by linear hyperplanes that lead to those "starbursts" seen in the IForest plot. I suppose in our case here, although we train on 2 distinct blobs, no obious artefacts arise that we'd be able to see in the uniform data = everybody is classified as an inlier? Presumably the current defaults are NOT sufficient to actually detect anything.

# In[9]:


from pyod.models.loda import LODA

clf_loda = LODA(contamination = 0.02, random_state=33)
clf_loda.fit(X)
test_labels_LODA = clf_loda.predict(test_data)

scatter=plt.scatter(test_data[:, 0],test_data[:, 1], c = test_labels_LODA, cmap = cmap, s=10)
handles, _ = scatter.legend_elements()
plt.legend(handles=handles, labels=["Inlier","Outlier"],loc='lower right')
plt.title("LODA samples")
plt.show()


# In[10]:


fig,ax = plt.subplots(nrows=1, ncols=3, figsize=(15, 5))

ax[0].scatter(test_data[:, 0],test_data[:, 1], c = test_labels_iforest, cmap = cmap)
ax[0].set_title('IForest')

ax[1].scatter(test_data[:, 0],test_data[:, 1], c = test_labels_DIF, cmap = cmap)
ax[1].set_title('DIF')

scatter = ax[2].scatter(test_data[:, 0],test_data[:, 1],c = test_labels_LODA, cmap = cmap)
ax[2].set_title('LODA')
handles, _ = scatter.legend_elements()
plt.legend(handles=handles, labels=["Inlier","Outlier"],loc='lower right')
plt.show()


# In[11]:


clf_dif_1 = DIF(contamination = 0.02, random_state=33, hidden_neurons=[500,100])
clf_dif_1.fit(X)
test_labels_DIF_1 = clf_dif_1.predict(test_data)

clf_dif_2 = DIF(contamination = 0.02, random_state=33, hidden_neurons=[1000,100])
clf_dif_2.fit(X)
test_labels_DIF_2 = clf_dif_2.predict(test_data)

clf_dif_3 = DIF(contamination = 0.02, random_state=33, hidden_neurons=[500,100,100])
clf_dif_3.fit(X)
test_labels_DIF_3 = clf_dif_3.predict(test_data)

clf_dif_4 = DIF(contamination = 0.02, random_state=33, hidden_neurons=[500,100,100,100])
clf_dif_4.fit(X)
test_labels_DIF_4= clf_dif_4.predict(test_data)


# In[12]:


fig,ax = plt.subplots(nrows=1, ncols=4, figsize=(12, 3))

ax[0].scatter(test_data[:, 0],test_data[:, 1], c = test_labels_DIF_1, cmap = cmap, s = 10)
ax[0].set_title('hidden_neurons = [500,100]', size=9)

ax[1].scatter(test_data[:, 0],test_data[:, 1], c = test_labels_DIF_2, cmap = cmap, s = 10)
ax[1].set_title('hidden_neurons = [1000,100]', size=9)

ax[2].scatter(test_data[:, 0],test_data[:, 1],c = test_labels_DIF_3, cmap = cmap, s = 10)
ax[2].set_title('hidden_neurons = [500,100,100]', size=9)

scatter = ax[3].scatter(test_data[:, 0],test_data[:, 1],c = test_labels_DIF_4, cmap = cmap, s = 10)
ax[3].set_title('hidden_neurons = [500,100,100,100]', size=9)

handles, _ = scatter.legend_elements()
plt.legend(handles=handles, labels=["Inlier","Outlier"], fontsize=8,loc='lower right') 
plt.show()


# 3 layers of hidden neurons are necessary to begin detecting two groups. The more layers, the bigger (and in our case) the more accurate the distinctions between in/outlier. Though clearly it's also beginning to overfit slightly - the blobs begin to "stretch" out.

# In[13]:


n_bins = [5, 10,20,50,100,1000]

test_labels_LODA_bins = np.zeros((1000,len(n_bins)))

for i in range(len(n_bins)):
    clf_loda = LODA(contamination = 0.02, random_state=33, n_bins = n_bins[i])
    clf_loda.fit(X)
    test_labels_LODA_bins[:,i] = clf_loda.predict(test_data)


# In[14]:


fig,ax = plt.subplots(nrows=2, ncols=3, figsize=(10, 6))

ax[0,0].scatter(test_data[:, 0],test_data[:, 1], c = test_labels_LODA_bins[:,0], cmap = cmap, s = 10)
ax[0,0].set_title('n_bins = 5', size=9)

ax[0,1].scatter(test_data[:, 0],test_data[:, 1], c = test_labels_LODA_bins[:,1], cmap = cmap, s = 10)
ax[0,1].set_title('n_bins = 10', size=9)

ax[0,2].scatter(test_data[:, 0],test_data[:, 1],c = test_labels_LODA_bins[:,2], cmap = cmap, s = 10)
ax[0,2].set_title('n_bins = 20', size=9)

ax[1,0].scatter(test_data[:, 0],test_data[:, 1],c = test_labels_LODA_bins[:,3], cmap = cmap, s = 10)
ax[1,0].set_title('n_bins = 50', size=9)

ax[1,1].scatter(test_data[:, 0],test_data[:, 1],c = test_labels_LODA_bins[:,4], cmap = cmap, s = 10)
ax[1,1].set_title('n_bins = 100', size=9)

scatter = ax[1,2].scatter(test_data[:, 0],test_data[:, 1],c = test_labels_LODA_bins[:,5], cmap = cmap, s = 10)
ax[1,2].set_title('n_bins = 1000', size=9)

handles, _ = scatter.legend_elements()
plt.legend(handles=handles, labels=["Inlier","Outlier"], fontsize=8,loc='lower right') 
plt.suptitle("LODA performance")
plt.show()


# In[16]:


from pyod.models.loda import LODA

clf_loda = LODA(contamination = 0.02, random_state=33,n_bins=20)
clf_loda.fit(X)
# test_labels_LODA = clf_loda.predict(test_data)

plt.figure()
# fig, ax = plt.subplots(figsize=(5,5))
scatter=plt.scatter(X[:, 0],X[:, 1], c = clf_loda.labels_, cmap = cmap, s=10)
handles, _ = scatter.legend_elements()
plt.legend(handles=handles, labels=["Inlier","Outlier"],loc='lower right')
plt.title("LODA samples")
plt.show()


# LODA really struggles to get a decent performance even with increased OR decreased bin sizes. 
# 
# I guess something in the way it "crushes" 2D space into 1D space means that with our specific 2-cluster setup, LODA produces strongly bimodal histograms of probability. If we imagine projecting perfectly onto the x and y axes, respectively, 2 areas of high-point density appear centered around x = 0 and x = 10, and y = 0, y = 10.
# After averaging out probabilities of each bin in each histogram, and overlaying those probabilities back onto 2D space, 2 ghost proabiblity regions appear (bottom left, top right) because the algorithm cannot discriminate that points belong only to ONE high density area at a time centered either on (10, 0) OR (0,10) - it also "sees" the overlaps of probability peaks at (0,0) and (10,10). In the training data, the lack of points around the blobs hides this artifact. 

# In[17]:


X3, y3 = make_blobs(n_samples=[500,500], centers=[(0,10,0),(10,0,10)], cluster_std = [1,1], n_features=3, random_state=2)

test_data_3d = np.transpose(np.array(np.vstack((np.random.uniform(-10, 20, size = 1000),np.random.uniform(-10, 20, size = 1000),np.random.uniform(-10, 20, size = 1000)))))


# In[18]:


fig,ax = plt.subplots(nrows=1, ncols=2, figsize=(10,5))

ax = fig.add_subplot(1, 2, 1, projection='3d')
ax.scatter(X3[:, 0],X3[:, 1],X3[:, 2], c = "darkmagenta")
ax.set_xlim3d(-10, 20) 
ax.set_ylim3d(-10, 20) 
ax.set_zlim3d(-10, 20) 
ax.set_title('Blobs')

ax = fig.add_subplot(1, 2, 2, projection='3d')
ax.scatter(test_data_3d[:, 0],test_data_3d[:, 1],test_data_3d[:, 2], c = "darkmagenta")
ax.set_title('Testing')

plt.show()


# In[19]:


clf_forest = IForest(contamination=0.02, random_state=33)
clf_forest.fit(X3)
test_labels_iforest_3d = clf_forest.predict(test_data_3d)

clf_dif = DIF(contamination = 0.02, random_state = 33, hidden_neurons=[500,100,100])
clf_dif.fit(X3)
test_labels_DIF_3d = clf_dif.predict(test_data_3d)

clf_loda = LODA(contamination = 0.02, n_bins = 100 , random_state = 33)
clf_loda.fit(X3)
test_labels_LODA_3d = clf_loda.predict(test_data_3d)


# In[20]:


fig, ax = plt.subplots(nrows=1, ncols=3, figsize=(12,5))

ax = fig.add_subplot(1, 3, 1, projection='3d')
ax.scatter(test_data_3d[:, 0],test_data_3d[:, 1],test_data_3d[:, 2], c = test_labels_iforest_3d, cmap=cmap, s = 10, alpha = 0.8)
ax.set_title('IForest')

ax = fig.add_subplot(1, 3, 2, projection='3d')
ax.scatter(test_data_3d[:, 0],test_data_3d[:, 1],test_data_3d[:, 2], c = test_labels_DIF_3d, cmap=cmap, s = 10,alpha = 0.8)
ax.set_title('DIF')

ax = fig.add_subplot(1, 3, 3, projection='3d')
ax.scatter(test_data_3d[:, 0],test_data_3d[:, 1],test_data_3d[:, 2], c = test_labels_LODA_3d, cmap=cmap, s = 10, alpha = 0.8)
ax.set_title('LODA')

plt.show()


# ### Ex. 3
# 
# 1. For this exercise we will need the shuttle dataset from ODDS (https://odds.cs.stonybrook.edu/shuttle-dataset/). Load the data using `scipy.io.loadmat()` and use `train_test_split()` to split it into train and test subsets (use 40% of data for testing). Normalize your data accordingly.
# 
# 2. Fit IForest, LODA and DIF using the training data and compute the balanced accuracy (BA) and the area under the curve (ROC-AUC using `sklearn.metrics.roc_auc_score`) for each model. Compute the mean BA and ROC AUC obtained for 10 different train-test splits for each of the models.

# In[ ]:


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


from sklearn.metrics import balanced_accuracy_score, roc_auc_score

ba_if = []
roc_if = []

for i in range(9):
    X_train, X_test = train_test_split(data, test_size=0.40)

    y_train = X_train[:,-1].astype(int)
    y_test = X_test[:,-1].astype(int)

    X_train = X_train[:, 0:-1]
    X_test = X_test[:, 0:-1]

    X_train, X_test = standardizer(X_train, X_test)

    clf_forest = IForest(contamination=0.07, random_state=33)
    clf_forest.fit(X_train)
    test_labels_iforest = clf_forest.predict(X_test)

    ba_if.append(balanced_accuracy_score(y_test, test_labels_iforest))
    roc_if.append(roc_auc_score(y_test, test_labels_iforest))

print(f'IForest mean BA = {np.mean(ba_if):.3f} | mean ROC-AUC = {np.mean(roc_if):.3f}')



# IForest mean BA = 0.964 | mean ROC-AUC = 0.964

# In[ ]:


VERY SLOW (~22 mins) - DON'T RERUN
ba_dif = []
roc_dif = []

for i in range(9):
    X_train, X_test = train_test_split(data, test_size=0.40)

    y_train = X_train[:,-1].astype(int)
    y_test = X_test[:,-1].astype(int)

    X_train = X_train[:, 0:-1]
    X_test = X_test[:, 0:-1]

    X_train, X_test = standardizer(X_train, X_test)

    clf_dif = DIF(contamination = 0.07, random_state = 33, hidden_neurons=[100,100,100])
    clf_dif.fit(X_train)
    test_labels_dif = clf_dif.predict(X_test)

    ba_dif.append(balanced_accuracy_score(y_test, test_labels_dif))
    roc_dif.append(roc_auc_score(y_test, test_labels_dif))

print(f'DIF mean BA = {np.mean(ba_dif):.3f} | mean ROC-AUC = {np.mean(roc_dif):.3f}')


# DIF mean BA = 0.794 | mean ROC-AUC = 0.794

# In[ ]:


ba_loda = []
roc_loda = []

for i in range(9):
    X_train, X_test = train_test_split(data, test_size=0.40)

    y_train = X_train[:,-1].astype(int)
    y_test = X_test[:,-1].astype(int)

    X_train = X_train[:, 0:-1]
    X_test = X_test[:, 0:-1]

    X_train, X_test = standardizer(X_train, X_test)

    clf_loda = LODA(contamination=0.07, random_state=33,n_bins=480)
    clf_loda.fit(X_train)
    test_labels_loda = clf_forest.predict(X_test)

    ba_loda.append(balanced_accuracy_score(y_test, test_labels_loda))
    roc_loda.append(roc_auc_score(y_test, test_labels_loda))

print(f'LODA mean BA = {np.mean(ba_loda):.3f} | mean ROC-AUC = {np.mean(roc_loda):.3f}')



# LODA mean BA = 0.981 | mean ROC-AUC = 0.981
