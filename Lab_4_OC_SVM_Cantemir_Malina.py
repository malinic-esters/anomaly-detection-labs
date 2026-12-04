#!/usr/bin/env python
# coding: utf-8

# ## Lab 4 - One-class SVM
# 
# #### Malina-Elena Cantemir

# In[25]:


# load sklearn-env (Python 3.12.3)

import sklearn
import pyod
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ### Ex. 1 
# In the first exercise you will use `generate_data()` function from `pyod.utils.data` to generate a 3-dimensional dataset with 300 training samples and 200 test samples using a contamination of 0.15.

# In[138]:


X_train, X_test, y_train, y_test = pyod.utils.data.generate_data(n_train=300, n_test=200, n_features=3, contamination=0.15, random_state=17)


# ### Ex. 2
# You will fit an OCSVM model (from `pyod.models.ocsvm`) using the training data and then you will predict the labels for test data. Use the linear kernel and the contamination rate specified above. Compute the balanced accuracy and the ROC AUC for the test data.

# In[ ]:


from pyod.models.ocsvm import OCSVM
clf_ocsvm = OCSVM(kernel = 'linear', contamination = 0.15)
clf_ocsvm.fit(X_train)
y_train_pred=clf_ocsvm.labels_
y_test_pred = clf_ocsvm.predict(X_test)

from sklearn.metrics import balanced_accuracy_score, roc_auc_score

print(f'OC-SVM (linear kernel): BA = {balanced_accuracy_score(y_test, y_test_pred):.3f} | ROC-AUC = {roc_auc_score(y_test, y_test_pred):.3f} ')


# ### Ex. 3
# Create 4 3D subplots where you will plot the test and training data (using different colors for inliers and outliers) for both the ground truth and the predicted labels.

# In[140]:


from mpl_toolkits.mplot3d.axes3d import get_test_data
from matplotlib.colors import ListedColormap

cmap = ListedColormap(["#e584d0", "#14699a"])

fig,ax = plt.subplots(nrows=2, ncols=2, figsize=(10,10))

ax = fig.add_subplot(2, 2, 1, projection='3d')
ax.scatter(X_train[:, 0],X_train[:, 1],X_train[:, 2], c = y_train, cmap = cmap)
ax.set_title('Training, ground truth')

ax = fig.add_subplot(2, 2, 2, projection='3d')
ax.scatter(X_train[:, 0],X_train[:, 1],X_train[:, 2], c = y_train_pred, cmap = cmap)
ax.set_title('Training, prediction (linear)')


ax = fig.add_subplot(2, 2, 3, projection='3d')
ax.scatter(X_test[:, 0],X_test[:, 1],X_test[:, 2], c = y_test, cmap = cmap)
ax.set_title('Testing, ground truth')

ax = fig.add_subplot(2, 2, 4, projection='3d')
ax.scatter(X_test[:, 0],X_test[:, 1],X_test[:, 2], c = y_test_pred, cmap = cmap)
ax.set_title('Testing, prediction (linear)')

plt.show()


# ### Ex. 4
# Observe how the predicted labels change when you use an RBF kernel.

# In[141]:


from pyod.models.ocsvm import OCSVM
clf_ocsvm_rbf = OCSVM(kernel = 'rbf', contamination = 0.15)

clf_ocsvm_rbf.fit(X_train)

y_train_pred_rbf = clf_ocsvm_rbf.labels_
y_test_pred_rbf = clf_ocsvm_rbf.predict(X_test)

print(f'OC-SVM (RBF kernel): BA = {balanced_accuracy_score(y_test, y_test_pred_rbf):.3f} | ROC-AUC = {roc_auc_score(y_test, y_test_pred_rbf):.3f} ')


# In[142]:


fig,ax = plt.subplots(nrows=2, ncols=2, figsize=(10,10))

ax = fig.add_subplot(2, 2, 1, projection='3d')
ax.scatter(X_train[:, 0],X_train[:, 1],X_train[:, 2], c = y_train, cmap = cmap)
ax.set_title('Training, ground truth')

ax = fig.add_subplot(2, 2, 2, projection='3d')
ax.scatter(X_train[:, 0],X_train[:, 1],X_train[:, 2], c = y_train_pred_rbf, cmap = cmap)
ax.set_title('Training, prediction (RBF)')


ax = fig.add_subplot(2, 2, 3, projection='3d')
ax.scatter(X_test[:, 0],X_test[:, 1],X_test[:, 2], c = y_test, cmap = cmap)
ax.set_title('Testing, ground truth')

ax = fig.add_subplot(2, 2, 4, projection='3d')
ax.scatter(X_test[:, 0],X_test[:, 1],X_test[:, 2], c = y_test_pred_rbf, cmap = cmap)
ax.set_title('Testing, prediction (RBF)')

plt.show()


# Performance of the classifiers depends a lot on how the data was generated. With random_state = 17, there's a far less obvious separation between the two clusters.
# So in this instance, the linear-kernel very obviously outperforms the RBF-kernel - BAs of 0.908 versus 0.748.

# ### Ex. 5
# Perform steps 2 and 3 for DeepSVDD model from `pyod.models.deep_svdd`

# In[163]:


from pyod.models.deep_svdd import DeepSVDD

clf_SVDD = DeepSVDD(n_features = 3, contamination = 0.15, hidden_neurons=[64, 32])
clf_SVDD.fit(X_train)
y_train_pred_SVDD=clf_SVDD.labels_
y_test_pred_SVDD = clf_SVDD.predict(X_test)


print(f'DeepSVDD: BA = {balanced_accuracy_score(y_test, y_test_pred_SVDD):.3f} | ROC-AUC = {roc_auc_score(y_test, y_test_pred_SVDD):.3f} ')


# In[162]:


fig,ax = plt.subplots(nrows=2, ncols=2, figsize=(10,10))

ax = fig.add_subplot(2, 2, 1, projection='3d')
ax.scatter(X_train[:, 0],X_train[:, 1],X_train[:, 2], c = y_train, cmap = cmap)
ax.set_title('Training, ground truth')

ax = fig.add_subplot(2, 2, 2, projection='3d')
ax.scatter(X_train[:, 0],X_train[:, 1],X_train[:, 2], c = y_train_pred_SVDD, cmap = cmap)
ax.set_title('Training, prediction (linear)')


ax = fig.add_subplot(2, 2, 3, projection='3d')
ax.scatter(X_test[:, 0],X_test[:, 1],X_test[:, 2], c = y_test, cmap = cmap)
ax.set_title('Testing, ground truth')

ax = fig.add_subplot(2, 2, 4, projection='3d')
ax.scatter(X_test[:, 0],X_test[:, 1],X_test[:, 2], c = y_test_pred_SVDD, cmap = cmap)
ax.set_title('Testing, prediction (linear)')

plt.show()


# The DeepSVDD model without any tuning does far worse than the simpler OC-SVM models.

# ### Ex. 2
# 1. In this exercise you will use the cardio dataset from ODDS (https://odds.cs.stonybrook.edu/cardiotocography-dataset/). You will split the dataset into a training set consisting of 40% of the data and a testing set.
# 
# 2. You will use a cross-validation grid-search over a predefined map of possible parameters of **OneClassSVM** (from `sklearn.svm`) in order to find the ones that offer best results. The map of possible parameters must contain different kernels, different values for gamma parameter (for kernels that use it) and different values for the $ν$ parameter (including the contamination rate of train set).
# 
# 3. **GridSearchCV** from `sklearn.model_selection` will be used to perform the grid-search over the training set using Balanced Accuracy as score. The same metric will be reported for the model trained with the best parameters discovered by **GridSearchCV** (tested on the test set).
# 
# 4. **GridSearchCV** will have to perform standardization; for this, it will use a **Pipeline** from `sklearn.pipeline` that will perform standardization using **StandardScaler** before fitting the **OneClassSVM** model.
# 
# 5. You have to pay attention to the labels returned by **OneClassSVM** model (from sklearn):-1 for outliers and 1 for inliers. If you want to convert them to the pyod format you can use
# $$ label_{pyod} = (−1∗label_{sklearn} +1)/2 $$
# 
# In the current exercise you will perform the conversion from pyod format to sklearn for the ground truth labels
# 
# 6. Print the best parameters discovered by **GridSearchCV** and the balanced accuracy obtained by the model (trained with those parameters on the entire training dataset) when evaluating the testing set.

# In[29]:


import scipy.io as sio
import os
cardio = sio.loadmat('cardio.mat')

remove = ["__header__", "__globals__", "__version__"]

for key in remove:
    cardio.pop(key, None)

values = list(cardio.values())

data = np.array(np.hstack((values[0],values[1].astype(int))))

from sklearn.model_selection import train_test_split
from pyod.utils.utility import standardizer

X_train, X_test = train_test_split(data, test_size=0.40, random_state=42)

y_train = X_train[:,-1].astype(int)
y_train = -(2*y_train-1)

y_test = X_test[:,-1].astype(int)
y_test = -(2*y_test-1)

X_train = X_train[:, 0:-1]
X_test = X_test[:, 0:-1]

X_train, X_test = standardizer(X_train, X_test)


# In[46]:


from sklearn.pipeline import Pipeline 
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.svm import OneClassSVM

pipeline = Pipeline([
('scaler', StandardScaler()),
('model', OneClassSVM())
])

params = {'model__kernel': ['linear', 'poly', 'rbf','sigmoid'],
             'model__degree': [2,3,4,5],
             'model__gamma': ['scale','auto', 0.001, 0.01, 0.1],
             'model__nu': [0.05, 0.1, 0.3]}

grid_results = GridSearchCV(pipeline, params, cv=5, scoring='balanced_accuracy').fit(X_train, y_train)

params_to_print = ['rank_test_score','param_model__kernel','param_model__degree', 'param_model__gamma', 'param_model__nu', 'mean_test_score']
pd.DataFrame(grid_results.cv_results_).sort_values(by='rank_test_score')[params_to_print].head(20)


# In[47]:


params2 = {'model__kernel': ['rbf','sigmoid'],
             'model__degree': [2,3,4,5],
             'model__gamma': [0.0001,0.001,0.0015, 0.01],
             'model__nu': [0.1, 0.20, 0.22, 0.24]}

grid_results2 = GridSearchCV(pipeline, params2, cv=5, scoring='balanced_accuracy').fit(X_train, y_train)

params_to_print2 = ['rank_test_score','param_model__kernel','param_model__degree', 'param_model__gamma', 'param_model__nu', 'mean_test_score']
pd.DataFrame(grid_results2.cv_results_).sort_values(by='rank_test_score')[params_to_print].head(30)


# In[53]:


print(grid_results2.best_estimator_)
print(f"BA on test set (OC-SVM, rbf, deg = 2, gamma = 0.001, nu = 0.24): {balanced_accuracy_score(y_test, grid_results2.best_estimator_.predict(X_test)):.3f}")


# ### Ex. 3
# 
# 1. For this exercise we will need to download the shuttle dataset from ODDS (https://odds.cs.stonybrook.edu/shuttle-dataset/). Load the data using `scipy.io.loadmat()` and use `train_test_split()` to split it into train and test subsets (use 50% of data for testing). Normalize your data accordingly.
# 
# 2. Fit **OCSVM** and **DeepSVDD** models (from pyod) using the training data and compute the balanced accuracy (BA) and the area under the curve for the testing data for both models (ROC AUC - using `sklearn.metrics.roc_auc_score`).
# 
# 3. Use different architectures for **DeepSVDD** and compute the 2 aforementioned metrics for each case.

# In[54]:


shuttle = sio.loadmat('shuttle.mat')
# print(shuttle)

remove = ["__header__", "__globals__", "__version__"]

for key in remove:
    shuttle.pop(key, None)

values = list(shuttle.values())

data = np.array(np.hstack((values[0],values[1].astype(int))))


X_train, X_test = train_test_split(data, test_size=0.50, random_state=42)

y_train = X_train[:,-1].astype(int)
y_test = X_test[:,-1].astype(int)

X_train = X_train[:, 0:-1]
X_test = X_test[:, 0:-1]

X_train, X_test = standardizer(X_train, X_test)


# In[55]:


clf_ocsvm = OCSVM(contamination = 0.07)
clf_ocsvm.fit(X_train)
y_train_pred_ocsvm = clf_ocsvm.labels_
y_test_pred_ocsvm = clf_ocsvm.predict(X_test)

print(f'OC-SVM (linear kernel): BA = {balanced_accuracy_score(y_test, y_test_pred_ocsvm):.3f} | ROC-AUC = {roc_auc_score(y_test, y_test_pred_ocsvm):.3f} ')


# In[112]:


clf_SVDD = DeepSVDD(n_features = 9, contamination = 0.07,random_state=20)
clf_SVDD.fit(X_train)
y_train_pred_SVDD=clf_SVDD.labels_
y_test_pred_SVDD = clf_SVDD.predict(X_test)

print(f'DeepSVDD: BA = {balanced_accuracy_score(y_test, y_test_pred_SVDD):.3f} | ROC-AUC = {roc_auc_score(y_test, y_test_pred_SVDD):.3f} ')


# The following is DeepSVDD with its default parameters:
# 
# clf_SVDD = DeepSVDD(n_features = 9, contamination = 0.07, hidden_neurons = [64, 32], hidden_activation = "relu", optimizer = "adam", dropout_rate = 0.2, learning_rate = 1e-4, ls_regularizer = 0.5e-6, epochs = 100, random_state=20)
# 
# DeepSVDD: BA = 0.507 | ROC-AUC = 0.507 

# In[130]:


clf_SVDD = DeepSVDD(n_features = 9, contamination = 0.07,random_state=20,epochs=10)
clf_SVDD.fit(X_train)
y_train_pred_SVDD=clf_SVDD.labels_
y_test_pred_SVDD = clf_SVDD.predict(X_test)

print(f'DeepSVDD: BA = {balanced_accuracy_score(y_test, y_test_pred_SVDD):.3f} | ROC-AUC = {roc_auc_score(y_test, y_test_pred_SVDD):.3f} ')


# DeepSVDD(n_features = 9, contamination = 0.07, random_state=20, epochs=10)
# 
# DeepSVDD: BA = 0.937 | ROC-AUC = 0.937 
# 
# Achieves an abonormally good performance?

# In[135]:


clf_SVDD = DeepSVDD(n_features = 9, contamination = 0.07, hidden_neurons=[64,32],hidden_activation="elu", optimizer="nadam",dropout_rate=0.3, learning_rate=0.001, l2_regularizer=0.0001,epochs=10, random_state=20)
clf_SVDD.fit(X_train)
y_train_pred_SVDD=clf_SVDD.labels_
y_test_pred_SVDD = clf_SVDD.predict(X_test)

print(f'DeepSVDD: BA = {balanced_accuracy_score(y_test, y_test_pred_SVDD):.3f} | ROC-AUC = {roc_auc_score(y_test, y_test_pred_SVDD):.3f} ')


# DeepSVDD(n_features = 9, contamination = 0.07, hidden_neurons=[64,32],hidden_activation="elu", optimizer="nadam",dropout_rate=0.3, learning_rate=0.001, l2_regularizer=0.0001,epochs=10, random_state=20)
# 
# DeepSVDD: BA = 0.601 | ROC-AUC = 0.601 
# 
# Exactly same architecture but with some slightly different hyperparameters vertiginously drops from 0.937 to 0.601

# In[128]:


clf_SVDD = DeepSVDD(n_features = 9, contamination = 0.07, hidden_neurons=[64,64,32],hidden_activation="relu", optimizer="adam",dropout_rate=0.2, learning_rate=1e-4, l2_regularizer=0.5e-6,epochs=10, random_state=20)
clf_SVDD.fit(X_train)
y_train_pred_SVDD=clf_SVDD.labels_
y_test_pred_SVDD = clf_SVDD.predict(X_test)

print(f'DeepSVDD: BA = {balanced_accuracy_score(y_test, y_test_pred_SVDD):.3f} | ROC-AUC = {roc_auc_score(y_test, y_test_pred_SVDD):.3f} ')


# clf_SVDD = DeepSVDD(n_features = 9, contamination = 0.07, hidden_neurons=[64,64,32],hidden_activation="relu", optimizer="adam",dropout_rate=0.2, learning_rate=1e-4, l2_regularizer=0.5e-6,epochs=10, random_state=20)
# 
# DeepSVDD: BA = 0.494 | ROC-AUC = 0.494 
# 
# Same default parameters, except an extra layer of 64 neurons to the architecture takes us back to an even worse performance than the OG architecture and parameters.

# In[122]:


clf_SVDD = DeepSVDD(n_features = 9, contamination = 0.07, hidden_neurons=[64,64,32],hidden_activation="elu", optimizer="nadam",dropout_rate=0.3, learning_rate=0.001, l2_regularizer=0.0001,epochs=10, random_state=20)
clf_SVDD.fit(X_train)
y_train_pred_SVDD=clf_SVDD.labels_
y_test_pred_SVDD = clf_SVDD.predict(X_test)

print(f'DeepSVDD: BA = {balanced_accuracy_score(y_test, y_test_pred_SVDD):.3f} | ROC-AUC = {roc_auc_score(y_test, y_test_pred_SVDD):.3f} ')


# DeepSVDD(n_features = 9, contamination = 0.07, hidden_neurons=[64,64,32], hidden_activation ="elu", optimizer="nadam",dropout_rate=0.3, learning_rate=0.001, l2_regularizer=0.0001,epochs=10, random_state=20)
# 
# DeepSVDD: BA = 0.582 | ROC-AUC = 0.582 
# 
# Changing hyperparameters on this same architecture improves the scoring compared to the previous variant - from 0.494 to 0.582.

# In[134]:


clf_SVDD = DeepSVDD(n_features = 9, contamination = 0.07, hidden_neurons=[512,32],hidden_activation="elu", optimizer="nadam",dropout_rate=0.3, learning_rate=0.0001, l2_regularizer=0.01, epochs=5,random_state=20)
clf_SVDD.fit(X_train)
y_train_pred_SVDD=clf_SVDD.labels_
y_test_pred_SVDD = clf_SVDD.predict(X_test)

print(f'DeepSVDD: BA = {balanced_accuracy_score(y_test, y_test_pred_SVDD):.3f} | ROC-AUC = {roc_auc_score(y_test, y_test_pred_SVDD):.3f} ')


# DeepSVDD(n_features = 9, contamination = 0.07, hidden_neurons=[512,32],hidden_activation="elu", optimizer="nadam",dropout_rate=0.3, learning_rate=0.0001, l2_regularizer=0.01, epochs=5,random_state=20)
# 
# DeepSVDD: BA = 0.649 | ROC-AUC = 0.649 
# 
# Reducing hidden layers back to 2, and increasing the # of first HL neurons 8-fold boosts scores to 0.649.

# In[ ]:


clf_SVDD = DeepSVDD(n_features = 9, contamination = 0.07, hidden_neurons=[512,32,8],hidden_activation="elu", optimizer="nadam",dropout_rate=0.3, learning_rate=0.0001, l2_regularizer=0.01, epochs=5,random_state=20)
clf_SVDD.fit(X_train)
y_train_pred_SVDD=clf_SVDD.labels_
y_test_pred_SVDD = clf_SVDD.predict(X_test)

print(f'DeepSVDD: BA = {balanced_accuracy_score(y_test, y_test_pred_SVDD):.3f} | ROC-AUC = {roc_auc_score(y_test, y_test_pred_SVDD):.3f} ')


# DeepSVDD(n_features = 9, contamination = 0.07, hidden_neurons=[512,32,8],hidden_activation="elu", optimizer="nadam",dropout_rate=0.3, learning_rate=0.0001, l2_regularizer=0.01, epochs=5,random_state=20)
# 
# DeepSVDD: BA = 0.721 | ROC-AUC = 0.721 
# 
# Adding a third HL of 8 neurons really has boosted our scoring from 0.582 to 0.721. 

# In[86]:


clf_SVDD = DeepSVDD(n_features = 9, contamination = 0.07, hidden_neurons=[512,32,32,8],hidden_activation="elu", optimizer="nadam",dropout_rate=0.3, learning_rate=0.0001, l2_regularizer=0.01, epochs=5,random_state=20)
clf_SVDD.fit(X_train)
y_train_pred_SVDD=clf_SVDD.labels_
y_test_pred_SVDD = clf_SVDD.predict(X_test)

print(f'DeepSVDD: BA = {balanced_accuracy_score(y_test, y_test_pred_SVDD):.3f} | ROC-AUC = {roc_auc_score(y_test, y_test_pred_SVDD):.3f} ')


# DeepSVDD(n_features = 9, contamination = 0.07, hidden_neurons=[512,32,32,8],hidden_activation="elu", optimizer="nadam",dropout_rate=0.3, learning_rate=0.0001, l2_regularizer=0.01, epochs=5,random_state=20)
# 
# DeepSVDD: BA = 0.728 | ROC-AUC = 0.728 
# 
# 
# Adding another HL layer of 32 neurons didn't do much, taking us from 0.721 to 0.728.

# In[106]:


clf_SVDD = DeepSVDD(n_features = 9, contamination = 0.07, hidden_neurons=[512,32,32,32,8],hidden_activation="elu", optimizer="nadam",dropout_rate=0.3, learning_rate=0.0001, l2_regularizer=0.01, epochs=5,random_state=20)
clf_SVDD.fit(X_train)
y_train_pred_SVDD=clf_SVDD.labels_
y_test_pred_SVDD = clf_SVDD.predict(X_test)

print(f'DeepSVDD: BA = {balanced_accuracy_score(y_test, y_test_pred_SVDD):.3f} | ROC-AUC = {roc_auc_score(y_test, y_test_pred_SVDD):.3f} ')


# DeepSVDD(n_features = 9, contamination = 0.07, hidden_neurons=[512,32,32,32,8],hidden_activation="elu", optimizer="nadam",dropout_rate=0.3, learning_rate=0.0001, l2_regularizer=0.01, epochs=5,random_state=20)
# 
# DeepSVDD: BA = 0.740 | ROC-AUC = 0.740 
# 
# A third HL of 32 neurons bumped up the scoring slightly.

# In[101]:


clf_SVDD = DeepSVDD(n_features = 9, contamination = 0.07, hidden_neurons=[512,32,32,32,8,8],hidden_activation="elu", optimizer="nadam",dropout_rate=0.3, learning_rate=0.0001, l2_regularizer=0.01, epochs=5,random_state=20)
clf_SVDD.fit(X_train)
y_train_pred_SVDD=clf_SVDD.labels_
y_test_pred_SVDD = clf_SVDD.predict(X_test)

print(f'DeepSVDD: BA = {balanced_accuracy_score(y_test, y_test_pred_SVDD):.3f} | ROC-AUC = {roc_auc_score(y_test, y_test_pred_SVDD):.3f} ')


# DeepSVDD(n_features = 9, contamination = 0.07, hidden_neurons=[512,32,32,32,8,8],hidden_activation="elu", optimizer="nadam",dropout_rate=0.3, learning_rate=0.0001, l2_regularizer=0.01, epochs=5,random_state=20)
# 
# DeepSVDD: BA = 0.750 | ROC-AUC = 0.750 
# 
# And lastly, with an extra last HL of 8 neurons, we reach scores of 0.750.

# It's clearly possible to tune a DeepSVDD model, but performance seems to depend a lot on where that hypersphere is initialized (which I've indirectly controlled with the random_state parameter). I still don't quite see the patterns behind what "works" in tuning and what doesn't. A more systematic GridSearchCv would likely be a better answer than manualyl choosing hyperparameters. 
