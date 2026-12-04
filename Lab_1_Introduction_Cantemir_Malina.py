#!/usr/bin/env python
# coding: utf-8

# ## Lab 1 - Introduction: data generation and tools
# #### Malina-Elena Cantemir

# In[1]:


# load sklearn-env (Python 3.12.3)

import sklearn
import pyod
import matplotlib.pyplot as plt
import numpy as np


# ### Ex. 1 
# Use the `generate_data()` function from `pyod.utils.data` to generate a 2dimensional dataset with 500 normal samples (400 training samples and 100 test samples) with a contamination rate of 0.1. Use `pyplot.scatter()` function to plot the training samples, choosing a different color for the outliers.

# In[2]:


X_train, X_test, y_train, y_test = pyod.utils.data.generate_data(n_train=400, n_test=100, n_features=2, contamination=0.1, random_state=7)

from matplotlib.colors import ListedColormap
cmap = ListedColormap(["#7025ba", "#ff7f0e"])

plt.scatter(X_train[:, 0],X_train[:, 1], c = y_train, cmap= cmap)
plt.title("Training samples")
plt.show()


# ### Ex. 2 
# Choose a model from pyod (ex: KNN), leave all the parameters default (except the contamination, which will match the contamination used for dataset generation) and fit it with the training data. Get the predictions of the model for both the training and the testing data. 
# 
# Use the `confusion_matrix()` function from `sklearn.metrics` to find the number of TN, TP, FN and FP and compute the balanced accuracy. 
# 
# Use the `roc_curve()` function from `sklearn.metrics` to compute the ROC curve and then plot it with `plot()` function. 
# 
# Change the contamination rate used by the model and see how the reported metrics change.

# In[3]:


from pyod.utils.utility import standardizer
from pyod.models.knn import KNN 

X_train_norm, X_test_norm = standardizer(X_train, X_test)

clf_knn = KNN(contamination=0.1)

clf_knn.fit(X_train_norm)
y_train_pred = clf_knn.labels_
y_test_pred = clf_knn.predict(X_test_norm)

from sklearn.metrics import ConfusionMatrixDisplay

ConfusionMatrixDisplay.from_predictions(y_train, y_train_pred, labels = [0,1])
plt.title("Training data")
plt.show()

ConfusionMatrixDisplay.from_predictions(y_test, y_test_pred, labels = [0,1])
plt.title("Testing data")
plt.show()


# In[4]:


from sklearn.metrics import confusion_matrix
matrix_train = confusion_matrix(y_true = y_train, y_pred = y_train_pred, labels = [0,1])
matrix_test = confusion_matrix(y_true = y_test, y_pred = y_test_pred, labels = [0,1])

def TPR(tp, fn):
    return tp/(tp+fn)
def TNR(tn, fp):
    return tn/(tn+fp)
def BA(tpr, tnr):
    return (tpr+tnr)/2

print(f'Balanced accuracy, training data, contaminaton = 0.1: {BA(TPR(matrix_train[0,0],matrix_train[0,1]), TNR(matrix_train[1,1], matrix_train[1,0])):.3f}')
print(f'Balanced accuracy, test data, contaminaton = 0.1: {BA(TPR(matrix_test[0,0],matrix_test[0,1]), TNR(matrix_test[1,1], matrix_test[1,0])):.3f}')


# In[6]:


from sklearn.metrics import roc_curve, roc_auc_score

fpr, tpr, thresh = roc_curve(y_train, y_train_pred, pos_label = 1)
auc = roc_auc_score(y_train, y_train_pred, labels = [0,1])


fpr2, tpr2, thresh2 = roc_curve(y_test, y_test_pred, pos_label = 1)
auc2 = roc_auc_score(y_test, y_test_pred, labels = [0,1])

## Create the plot
plt.plot(fpr,tpr,label=f"Training, auc={auc:.3f}")
plt.plot(fpr2,tpr2,label=f"Testing, auc={auc2:.3f}")
plt.legend(loc=0)
plt.title("KNN performance, contamination = 0.1")
plt.show()


# In[7]:


clf_knn_2 = KNN(contamination=0.2)

clf_knn_2.fit(X_train_norm)
y_train_pred_2 = clf_knn_2.labels_
y_test_pred_2 = clf_knn_2.predict(X_test_norm)

matrix_train_2 = confusion_matrix(y_true = y_train, y_pred = y_train_pred_2, labels = [0,1])
matrix_test_2 = confusion_matrix(y_true = y_test, y_pred = y_test_pred_2, labels = [0,1])

print(f'Balanced accuracy, training data, contamination = 0.2: {BA(TPR(matrix_train_2[0,0],matrix_train_2[0,1]), TNR(matrix_train_2[1,1], matrix_train_2[1,0])):.3f}')
print(f'Balanced accuracy, test data, contamination = 0.2: {BA(TPR(matrix_test_2[0,0],matrix_test_2[0,1]), TNR(matrix_test_2[1,1], matrix_test_2[1,0])):.3f}')


# In[8]:


fpr3, tpr3, thresh3 = roc_curve(y_train, y_train_pred_2, pos_label = 1)
auc3 = roc_auc_score(y_train, y_train_pred_2, labels = [0,1])


fpr4, tpr4, thresh4 = roc_curve(y_test, y_test_pred_2, pos_label = 1)
auc4 = roc_auc_score(y_test, y_test_pred_2, labels = [0,1])

## Create the plot
plt.plot(fpr3,tpr3,label=f"Training, auc={auc3:.3f}")
plt.plot(fpr4,tpr4,label=f"Testing, auc={auc4:.3f}")
plt.legend(loc=0)
plt.title("KNN performance, contamination = 0.2")
plt.show()


# ### Ex 3
# 
# Generate a unidimensional dataset with 10 % contamination rate, 1000 training samples and no testing samples using `generate_data()`. Try to detect the anomalies in the dataset by using the Z-scores. In order to do that you should compute the Z-score threshold that would classify the given percent (contamination rate) of data as anomalies (use `np.quantile()` function). Compute the balanced accuracy of the designed method.

# In[9]:


X_train_uni, X_test_uni, y_train_uni, y_test_uni = pyod.utils.data.generate_data(n_train=1000, n_test=0, n_features=1, contamination=0.1, random_state=10)
plt.scatter(X_train_uni,np.zeros_like(X_train_uni), c = y_train_uni, alpha = 0.2, cmap= cmap)
plt.title("Unidimensional training set, ground truth")
plt.show()


# In[10]:


z_scores = np.abs((X_train_uni - np.mean(X_train_uni))) /np.std(X_train_uni)

outliers = (z_scores > np.quantile(z_scores, q=0.9)).any(axis=1).astype(int) 
# the .astype(int) automatically coerces the booleans to 0s and 1s

fig = plt.figure(figsize=plt.figaspect(0.5))
fig.set_figheight(5)
fig.set_figwidth(10)

ax = fig.add_subplot(1, 2, 1)
ax.scatter(z_scores,np.zeros_like(X_train_uni), c = y_train_uni, alpha = 0.2, cmap = cmap)
ax.set_title('z-scores with ground truth labels')

ax = fig.add_subplot(1, 2, 2)
ax.scatter(np.abs(z_scores),np.zeros_like(X_train_uni), c = outliers, alpha = 0.2, cmap=cmap)
ax.set_title('z-scores with quantile-based outlier predictions')

plt.show()


# In[11]:


matrix_train_uni = confusion_matrix(y_true = y_train_uni, y_pred = outliers, labels = [0,1])

print(f'Balanced accuracy, Z-score with quantile threshold, unidimensional data: {BA(TPR(matrix_train_uni[0,0],matrix_train_uni[0,1]), TNR(matrix_train_uni[1,1], matrix_train_uni[1,0])):.3f}')


# ### Ex 4
# Same as Ex. 3 but for a multidimensional dataset. 
# Choose your own mean vector $µ$ and covariance matrix $Σ$ and build your dataset by hand starting with the samples generated from a multivariate standard normal distribution, $x ∼ N(0,I)$. 
# 
# Using the Cholesky decomposition of the covariance matrix $Σ = LL^T$ draw your samples y like this: $y = Lx+µ$ and then compute the Z-scores. All other tasks as in Ex. 3.
# 
# (Try to detect the anomalies in the dataset by using the Z-scores. In order to do that you should compute the Z-score threshold that would classify the given percent (contamination rate) of data as anomalies (use `np.quantile()` function). Compute the balanced accuracy of the designed method.)

# In[18]:


# used this for reference: https://juanitorduz.github.io/multivariate_normal/

d = 3
offset_param = 10.0
contamination_rate = 0.10

m = np.array([2,3,7]).reshape(3,1)
K_0 = np.array([[3,1,1],
                [1,3,1],
                [1,1,3]]
               )

np.linalg.eigvals(K_0) #this checks that the resulting matrix is pos definite?

L = np.linalg.cholesky(K_0)
outlier_L = L*np.sqrt(offset_param)

n = 1000
u = np.random.normal(loc=0, scale=1, size=d*n).reshape(d, n)
# x = m + np.dot(L, u)

is_outlier = np.random.uniform(size=n) < contamination_rate 
# bernoulli which generates an array of independent random numbers, each evenly distributed between 0.0 and 1.0

x = np.zeros((d, n))
# make an output array (shape 3 x 1000) to put the observations in

x[:, ~is_outlier] = m + np.dot(L, u[:, ~is_outlier]) 
x[:, is_outlier] = m + np.dot(outlier_L, u[:, is_outlier])
# : selects all 3 rows, the is_outlier then slects only columns with boolean mask as TRUE. ~is_outlier picks FALSE

true_outliers = is_outlier.astype(int) # coerces the True/False into 1/0s so it can be used for colors


# In[19]:


## Variant 1: Variable-by-variable Z-scores 

# each feature is scaled and standardised separately, thus yielding essentially 3 sets of Z-scores
# this wouldn't be an optimal strategy given we are working with a multi-variate dataset, and we might be interested in the correlations between features

x_transpose = np.transpose(x) # reshape from 3 rows X 1000 columns to 1000 rows x 3 columns
z_scores_var_1 = np.abs(x_transpose - np.mean(x_transpose, axis=0))/np.std(x_transpose, axis=0) 

# two possible "logics" for how to threshold your z-scores: (1) for each triplet, you pick out the Z of the most extreme dimension or (2) combine each triplet's Zs into a Euclidean distance 

scores_1 = np.max(np.abs(z_scores_var_1), axis=1)

mv_z_outliers_1 = (scores_1 > np.quantile(np.abs(scores_1), q=0.9)).astype(int) 
matrix_mv_Z_1 = confusion_matrix(y_true = true_outliers, y_pred = mv_z_outliers_1, labels = [0,1])
print(f'Balanced accuracy, Z-score, max-dim with quantile threshold, 3-dim data: {BA(TPR(matrix_mv_Z_1[0,0],matrix_mv_Z_1[0,1]), TNR(matrix_mv_Z_1[1,1], matrix_mv_Z_1[1,0])):.3f}')


scores_2 = np.linalg.norm(z_scores_var_1, axis=1)

mv_z_outliers_2 = (scores_2 > np.quantile(np.abs(scores_2), q=0.9)).astype(int) 
matrix_mv_Z_2 = confusion_matrix(y_true = true_outliers, y_pred = mv_z_outliers_2, labels = [0,1])
print(f'Balanced accuracy, Z-score, Euclidean distance with quantile threshold, 3-dim data: {BA(TPR(matrix_mv_Z_2[0,0],matrix_mv_Z_2[0,1]), TNR(matrix_mv_Z_2[1,1], matrix_mv_Z_2[1,0])):.3f}')

# Euclidean distance works a little better, as it assumes a spherical shape of the data


# In[20]:


fig = plt.figure(figsize=plt.figaspect(0.5))
fig.set_figheight(10)
fig.set_figwidth(20)

ax = fig.add_subplot(1, 3, 1, projection='3d')
ax.scatter(x_transpose[:, 0],x_transpose[:, 1],x_transpose[:, 2], c = true_outliers, cmap=cmap)
ax.set_title('Ground truth')

ax = fig.add_subplot(1, 3, 2, projection='3d')
ax.scatter(x_transpose[:, 0],x_transpose[:, 1],x_transpose[:, 2], c = mv_z_outliers_1, cmap=cmap)
ax.set_title('max Z-score prediction')

ax = fig.add_subplot(1, 3, 3, projection='3d')
ax.scatter(x_transpose[:, 0],x_transpose[:, 1],x_transpose[:, 2], c = mv_z_outliers_2, cmap=cmap)
ax.set_title('Euclidean distance Z-score prediction')

plt.show()


# In[21]:


## Variant 2: Mahalanobis distance, much better suited to multivariate data bcz it takes correlations into account

# the following taken from here: https://dilipkumar.medium.com/mahalanobis-distance-usage-in-machine-learning-2bd4bcacbcd2

from scipy.spatial import distance

x_transpose = np.transpose(x) # have to transpose, otherwise dimensions don't work in the distance.mahalanobis function
mean = np.mean(x, axis = 1)
inv_cov = np.linalg.inv(K_0)
distances = np.array([distance.mahalanobis(x, mean, inv_cov) for x in x_transpose])

mahalo_outliers = (np.abs(distances) > np.quantile(np.abs(distances), q=0.9)).astype(int) 

matrix_mahalanobis = confusion_matrix(y_true = true_outliers, y_pred = mahalo_outliers, labels = [0,1])

print(f'Balanced accuracy, Mahalanobis distance with quantile threshold, 3-dimensional data: {BA(TPR(matrix_mahalanobis[0,0],matrix_mahalanobis[0,1]), TNR(matrix_mahalanobis[1,1], matrix_mahalanobis[1,0])):.3f}')


# In[22]:


from mpl_toolkits.mplot3d.axes3d import get_test_data

fig = plt.figure(figsize=plt.figaspect(0.5))
fig.set_figheight(5)
fig.set_figwidth(10)

ax = fig.add_subplot(1, 2, 1, projection='3d')
ax.scatter(x_transpose[:, 0],x_transpose[:, 1],x_transpose[:, 2], c = true_outliers, cmap=cmap)
ax.set_title('Ground truth')

ax = fig.add_subplot(1, 2, 2, projection='3d')
ax.scatter(x_transpose[:, 0],x_transpose[:, 1],x_transpose[:, 2], c = mahalo_outliers, cmap=cmap)
ax.set_title('Mahalanobis distance prediction')

plt.show()

