#!/usr/bin/env python
# coding: utf-8

# ## Lab 2 - Basic anomaly detection algorithms
# 
# #### Malina-Elena Cantemir

# In[117]:


import sklearn
import pyod
import matplotlib.pyplot as plt
import numpy as np


# ### Ex. 1
# 
# In this exercise we verify numerically the purpose of the leverage scores discussed in class.
# 
# Generate a random linear model $y = ax_1 + b + ϵ$  where $ϵ$ is random Gaussian noise with mean $µ$ and variance $σ^2$. For various values of $µ,σ^2$ generate data and compute the leverage scores for all the points. 
# Create four types of points: 
# - regular (low noise, close to the model) 
# - high variance on x
# - high variance on y
# - high variance on both x and y
# 
# Plot all results, group in subplots for the various values of noise variance. Mark on the plots the points with the highest leverage scores. 
# 
# Repeat the exercise for the 2D case $y = ax_1+bx_2+c+ϵ$.

# In[118]:


# most of the exercise done with help from gemini for plotting bcz matplotlib is evil

# 1D Case: y = a*x1 + b + eps

import random

random.seed(10) 

variance = [0.2, 0.5, 1.5, 3.0]
mu = [0.0, 1.0, 4.0]

a = 3.0
b = 5.5

# -----------------------------------------------------------------------------------------------------

fig, axes = plt.subplots(1, len(variance), figsize=(16,4))

for c, sigma in enumerate(variance):
    mean = mu[0]

    x_reg = np.random.normal(0, 1, size=(100,1))
    y_reg = a*x_reg + b + np.random.normal(mean, sigma, size = (100,1))

    x_hi_x = np.random.normal(7, 1, size=(10,1))
    y_hi_x = a*x_hi_x + b + np.random.normal(mean, sigma, size = (10,1))

    x_hi_y = np.random.normal(0, 1, size=(10,1))
    y_hi_y = a * x_hi_y + b + np.random.normal(mean + 9, sigma, size=(10,1))

    x_hi_xy = np.random.normal(-3, 1, size=(10,1))
    y_hi_xy = a * x_hi_xy + b + np.random.normal(mean - 9, sigma, size=(10,1))

    x_all = np.vstack([x_reg, x_hi_x, x_hi_y, x_hi_xy])
    y_all = np.vstack([y_reg, y_hi_x, y_hi_y, y_hi_xy])
    X_mat = np.hstack([np.ones_like(x_all), x_all])

    lsq_coeff = np.linalg.lstsq(X_mat, y_all)[0]

    leverage = np.diag((X_mat.dot(np.linalg.inv((X_mat.T).dot(X_mat)))).dot(X_mat.T))
    top_lev = np.argsort(leverage)[-5:]

    axes[c].scatter(x_reg, y_reg, label = "regular point")
    axes[c].scatter(x_hi_x, y_hi_x,c = "red", label = "high X var")
    axes[c].scatter(x_hi_y, y_hi_y,c = "turquoise",label = "high Y var")
    axes[c].scatter(x_hi_xy, y_hi_xy,c = "goldenrod",label = "high X & Y var")

    axes[c].plot(np.arange(-7, 12, 1), a * np.arange(-7, 12, 1) + b + mean, 'k-', alpha=0.6, label='E[y|x]')
    axes[c].plot(np.arange(-7, 12, 1), lsq_coeff[0] + lsq_coeff[1] * np.arange(-7, 12, 1), 'r--', alpha=0.7, label='least squares')

    axes[c].scatter(x_all[top_lev], y_all[top_lev], s=150, marker="*", c = "gray", alpha = 0.8, label='leverage point')

    axes[c].set_ylim(-17,27)
    axes[c].set_xlim(-7,11)
    axes[c].set_title(f'$µ = {mean}, σ^2$ = {sigma*sigma:.2f}')

plt.legend(loc = "lower right", fontsize=8)      
plt.show() # indent OUT of the function so it doesn't close the active figure after the first iteration


# -----------------------------------------------------------------------------------------------------


fig, axes = plt.subplots(1, len(variance), figsize=(16,4))
for c, sigma in enumerate(variance):
    mean = mu[1]

    x_reg = np.random.normal(0, 1, size=(100,1))
    y_reg = a*x_reg + b + np.random.normal(mean, sigma, size = (100,1))

    x_hi_x = np.random.normal(7, 1, size=(10,1))
    y_hi_x = a*x_hi_x + b + np.random.normal(mean, sigma, size = (10,1))

    x_hi_y = np.random.normal(0, 1, size=(10,1))
    y_hi_y = a * x_hi_y + b + np.random.normal(mean + 9, sigma, size=(10,1))

    x_hi_xy = np.random.normal(-3, 1, size=(10,1))
    y_hi_xy = a * x_hi_xy + b + np.random.normal(mean - 9, sigma, size=(10,1))

    x_all = np.vstack([x_reg, x_hi_x, x_hi_y, x_hi_xy])
    y_all = np.vstack([y_reg, y_hi_x, y_hi_y, y_hi_xy])

    X_mat = np.hstack([np.ones_like(x_all), x_all])
    lsq_coeff = np.linalg.lstsq(X_mat, y_all)[0]

    leverage = np.diag((X_mat.dot(np.linalg.inv((X_mat.T).dot(X_mat)))).dot(X_mat.T))
    top_lev = np.argsort(leverage)[-5:]

    axes[c].scatter(x_reg, y_reg, label = "regular point")
    axes[c].scatter(x_hi_x, y_hi_x,c = "red", label = "high X var")
    axes[c].scatter(x_hi_y, y_hi_y,c = "turquoise",label = "high Y var")
    axes[c].scatter(x_hi_xy, y_hi_xy,c = "goldenrod",label = "high X & Y var")


    axes[c].plot(np.arange(-7, 12, 1), a * np.arange(-7, 12, 1) + b + mean, 'k-', alpha=0.6, label='E[y|x]')
    axes[c].plot(np.arange(-7, 12, 1), lsq_coeff[0] + lsq_coeff[1] * np.arange(-7, 12, 1), 'r--', alpha=0.7, label='least squares')

    axes[c].scatter(x_all[top_lev], y_all[top_lev], s=150, marker="*", c = "gray", alpha = 0.8, label='leverage point')

    axes[c].set_ylim(-17,27)
    axes[c].set_xlim(-7,11)
    axes[c].set_title(f'$µ = {mean}, σ^2$ = {sigma*sigma:.2f}')

plt.legend(loc = "lower right", fontsize=8)      
plt.show() 

# -----------------------------------------------------------------------------------------------------

fig, axes = plt.subplots(1, len(variance), figsize=(16,4))
for c, sigma in enumerate(variance):
    mean = mu[2]

    x_reg = np.random.normal(0, 1, size=(100,1))
    y_reg = a*x_reg + b + np.random.normal(mean, sigma, size = (100,1))

    x_hi_x = np.random.normal(7, 1, size=(10,1))
    y_hi_x = a*x_hi_x + b + np.random.normal(mean, sigma, size = (10,1))

    x_hi_y = np.random.normal(0, 1, size=(10,1))
    y_hi_y = a * x_hi_y + b + np.random.normal(mean + 9, sigma, size=(10,1))

    x_hi_xy = np.random.normal(-3, 1, size=(10,1))
    y_hi_xy = a * x_hi_xy + b + np.random.normal(mean - 9, sigma, size=(10,1))

    x_all = np.vstack([x_reg, x_hi_x, x_hi_y, x_hi_xy])
    y_all = np.vstack([y_reg, y_hi_x, y_hi_y, y_hi_xy])
    X_mat = np.hstack([np.ones_like(x_all), x_all])


    lsq_coeff = np.linalg.lstsq(X_mat, y_all)[0]

    leverage = np.diag((X_mat.dot(np.linalg.inv((X_mat.T).dot(X_mat)))).dot(X_mat.T))
    top_lev = np.argsort(leverage)[-5:]

    axes[c].scatter(x_reg, y_reg, label = "regular point")
    axes[c].scatter(x_hi_x, y_hi_x,c = "red", label = "high X var")
    axes[c].scatter(x_hi_y, y_hi_y,c = "turquoise",label = "high Y var")
    axes[c].scatter(x_hi_xy, y_hi_xy,c = "goldenrod",label = "high X & Y var")


    axes[c].plot(np.arange(-7, 12, 1), a * np.arange(-7, 12, 1) + b + mean, 'k-', alpha=0.6, label='E[y|x]')
    axes[c].plot(np.arange(-7, 12, 1), lsq_coeff[0] + lsq_coeff[1] * np.arange(-7, 12, 1), 'r--', alpha=0.7, label='least squares')

    axes[c].scatter(x_all[top_lev], y_all[top_lev], s=150, marker="*", c = "gray", alpha = 0.8, label='leverage points')

    axes[c].set_ylim(-17,27)
    axes[c].set_xlim(-7,11)
    axes[c].set_title(f'$µ = {mean}, σ^2$ = {sigma*sigma:.2f}')

plt.legend(loc = "lower right", fontsize=8)   
plt.show() 


# In[119]:


# 12D Case: y = a*x1 + b*x2 + c + eps

random.seed(10) 

a = 3.0
b = 5.5
c = 4

mu = [0.0, 1.0, 4.0]
variance = [0.2, 0.5, 1.5, 3.0]

fig, axes = plt.subplots(1, len(variance), figsize=(16,4),constrained_layout=True)

for c, sigma in enumerate(variance):
    mean = mu[0]

    x1_reg = np.random.normal(0, 1, size=(100,1))
    x2_reg = np.random.normal(0, 1, size=(100,1))
    y_reg = a*x1_reg + b*x2_reg + c + np.random.normal(mean, sigma, size = (100,1))

    x1_hi_x = np.random.normal(7, 1, size=(10,1))
    x2_hi_x = np.random.normal(7, 1, size=(10,1))
    y_hi_x = a*x1_hi_x + b*x2_hi_x  + c + np.random.normal(mean, sigma, size = (10,1))

    x1_hi_y = np.random.normal(0, 1, size=(10,1))
    x2_hi_y = np.random.normal(0, 1, size=(10,1))
    y_hi_y = a * x1_hi_y + b*x2_hi_y + c + np.random.normal(mean + 9, sigma, size=(10,1))

    x1_hi_xy = np.random.normal(-3, 1, size=(10,1))
    x2_hi_xy = np.random.normal(-3, 1, size=(10,1))
    y_hi_xy = a * x1_hi_xy + b*x2_hi_xy + c + np.random.normal(mean - 9, sigma, size=(10,1))

    x1_all = np.vstack([x1_reg, x1_hi_x, x1_hi_y, x1_hi_xy])
    x2_all = np.vstack([x2_reg, x2_hi_x, x2_hi_y, x2_hi_xy])
    y_all = np.vstack([y_reg, y_hi_x, y_hi_y, y_hi_xy])

    X_mat = np.hstack([np.ones_like(x1_all), x1_all, x2_all])

    lsq_coeff = np.linalg.lstsq(X_mat, y_all)[0]

    leverage = np.diag((X_mat.dot(np.linalg.inv((X_mat.T).dot(X_mat)))).dot(X_mat.T))
    top_lev = np.argsort(leverage)[-5:]


    axes[c] = fig.add_subplot(1, 4, c+1, projection='3d')

    axes[c].scatter(x1_reg, x2_reg, y_reg, label = "regular")
    axes[c].scatter(x1_hi_x, x2_hi_x, y_hi_x, c = "red", label = "high X var")
    axes[c].scatter(x1_hi_y, x2_hi_y, y_hi_y, c = "turquoise", label = "high Y var")
    axes[c].scatter(x1_hi_xy,x2_hi_xy, y_hi_xy, c = "goldenrod", label = "high X & Y var")

    axes[c].scatter(x1_all[top_lev],x2_all[top_lev], y_all[top_lev], s=150, marker="*", c = "orange", alpha = 1, label='leverage point')


    g1, g2 = np.meshgrid(np.linspace(x1_all.min(), x1_all.max(), 10),
                             np.linspace(x2_all.min(), x2_all.max(), 10))
    beta_hat = np.linalg.lstsq(X_mat, y_all, rcond=None)[0]
    g_y = beta_hat[0] + beta_hat[1] * g1 + beta_hat[2] * g2
    axes[c].plot_surface(g1, g2, g_y, alpha=0.25, color='grey')

    axes[c].set_xlim(-7,7)
    axes[c].set_ylim(-10,27)
    axes[c].set_zlim(-50,60)
    axes[c].set_title(f'$µ = {mean}, σ^2$ = {sigma*sigma:.2f}',size=12)

plt.legend(fontsize=8, loc = "lower right")    
plt.show() 

fig, axes = plt.subplots(1, len(variance), figsize=(16,4),constrained_layout=True)

for c, sigma in enumerate(variance):
    mean = mu[1]

    x1_reg = np.random.normal(0, 1, size=(100,1))
    x2_reg = np.random.normal(0, 1, size=(100,1))
    y_reg = a*x1_reg + b*x2_reg + c + np.random.normal(mean, sigma, size = (100,1))

    x1_hi_x = np.random.normal(7, 1, size=(10,1))
    x2_hi_x = np.random.normal(7, 1, size=(10,1))
    y_hi_x = a*x1_hi_x + b*x2_hi_x  + c + np.random.normal(mean, sigma, size = (10,1))

    x1_hi_y = np.random.normal(0, 1, size=(10,1))
    x2_hi_y = np.random.normal(0, 1, size=(10,1))
    y_hi_y = a * x1_hi_y + b*x2_hi_y + c + np.random.normal(mean + 9, sigma, size=(10,1))

    x1_hi_xy = np.random.normal(-3, 1, size=(10,1))
    x2_hi_xy = np.random.normal(-3, 1, size=(10,1))
    y_hi_xy = a * x1_hi_xy + b*x2_hi_xy + c + np.random.normal(mean - 9, sigma, size=(10,1))

    x1_all = np.vstack([x1_reg, x1_hi_x, x1_hi_y, x1_hi_xy])
    x2_all = np.vstack([x2_reg, x2_hi_x, x2_hi_y, x2_hi_xy])
    y_all = np.vstack([y_reg, y_hi_x, y_hi_y, y_hi_xy])

    X_mat = np.hstack([np.ones_like(x1_all), x1_all, x2_all])

    lsq_coeff = np.linalg.lstsq(X_mat, y_all)[0]

    leverage = np.diag((X_mat.dot(np.linalg.inv((X_mat.T).dot(X_mat)))).dot(X_mat.T))
    top_lev = np.argsort(leverage)[-5:]


    axes[c] = fig.add_subplot(1, 4, c+1, projection='3d')

    axes[c].scatter(x1_reg, x2_reg, y_reg, label = "regular")
    axes[c].scatter(x1_hi_x, x2_hi_x, y_hi_x, c = "red", label = "high X var")
    axes[c].scatter(x1_hi_y, x2_hi_y, y_hi_y, c = "turquoise", label = "high Y var")
    axes[c].scatter(x1_hi_xy,x2_hi_xy, y_hi_xy, c = "goldenrod", label = "high X & Y var")

    axes[c].scatter(x1_all[top_lev],x2_all[top_lev], y_all[top_lev], s=150, marker="*", c = "orange", alpha = 1, label='leverage point')


    g1, g2 = np.meshgrid(np.linspace(x1_all.min(), x1_all.max(), 10),
                             np.linspace(x2_all.min(), x2_all.max(), 10))
    beta_hat = np.linalg.lstsq(X_mat, y_all, rcond=None)[0]
    g_y = beta_hat[0] + beta_hat[1] * g1 + beta_hat[2] * g2
    axes[c].plot_surface(g1, g2, g_y, alpha=0.25, color='grey')

    axes[c].set_xlim(-7,7)
    axes[c].set_ylim(-10,27)
    axes[c].set_zlim(-50,60)
    axes[c].set_title(f'$µ = {mean}, σ^2$ = {sigma*sigma:.2f}',size=12)

plt.legend(fontsize=8, loc = "lower right")    
plt.show() 


fig, axes = plt.subplots(1, len(variance), figsize=(16,4),constrained_layout=True)

for c, sigma in enumerate(variance):
    mean = mu[2]

    x1_reg = np.random.normal(0, 1, size=(100,1))
    x2_reg = np.random.normal(0, 1, size=(100,1))
    y_reg = a*x1_reg + b*x2_reg + c + np.random.normal(mean, sigma, size = (100,1))

    x1_hi_x = np.random.normal(7, 1, size=(10,1))
    x2_hi_x = np.random.normal(7, 1, size=(10,1))
    y_hi_x = a*x1_hi_x + b*x2_hi_x  + c + np.random.normal(mean, sigma, size = (10,1))

    x1_hi_y = np.random.normal(0, 1, size=(10,1))
    x2_hi_y = np.random.normal(0, 1, size=(10,1))
    y_hi_y = a * x1_hi_y + b*x2_hi_y + c + np.random.normal(mean + 9, sigma, size=(10,1))

    x1_hi_xy = np.random.normal(-3, 1, size=(10,1))
    x2_hi_xy = np.random.normal(-3, 1, size=(10,1))
    y_hi_xy = a * x1_hi_xy + b*x2_hi_xy + c + np.random.normal(mean - 9, sigma, size=(10,1))

    x1_all = np.vstack([x1_reg, x1_hi_x, x1_hi_y, x1_hi_xy])
    x2_all = np.vstack([x2_reg, x2_hi_x, x2_hi_y, x2_hi_xy])
    y_all = np.vstack([y_reg, y_hi_x, y_hi_y, y_hi_xy])

    X_mat = np.hstack([np.ones_like(x1_all), x1_all, x2_all])

    lsq_coeff = np.linalg.lstsq(X_mat, y_all)[0]

    leverage = np.diag((X_mat.dot(np.linalg.inv((X_mat.T).dot(X_mat)))).dot(X_mat.T))
    top_lev = np.argsort(leverage)[-5:]


    axes[c] = fig.add_subplot(1, 4, c+1, projection='3d')

    axes[c].scatter(x1_reg, x2_reg, y_reg, label = "regular")
    axes[c].scatter(x1_hi_x, x2_hi_x, y_hi_x, c = "red", label = "high X var")
    axes[c].scatter(x1_hi_y, x2_hi_y, y_hi_y, c = "turquoise", label = "high Y var")
    axes[c].scatter(x1_hi_xy,x2_hi_xy, y_hi_xy, c = "goldenrod", label = "high X & Y var")

    axes[c].scatter(x1_all[top_lev],x2_all[top_lev], y_all[top_lev], s=150, marker="*", c = "orange", alpha = 1, label='leverage point')


    g1, g2 = np.meshgrid(np.linspace(x1_all.min(), x1_all.max(), 10),
                             np.linspace(x2_all.min(), x2_all.max(), 10))
    beta_hat = np.linalg.lstsq(X_mat, y_all, rcond=None)[0]
    g_y = beta_hat[0] + beta_hat[1] * g1 + beta_hat[2] * g2
    axes[c].plot_surface(g1, g2, g_y, alpha=0.25, color='grey')

    axes[c].set_xlim(-7,7)
    axes[c].set_ylim(-10,27)
    axes[c].set_zlim(-50,60)
    axes[c].set_title(f'$µ = {mean}, σ^2$ = {sigma*sigma:.2f}',size=12)

plt.legend(fontsize=8, loc = "lower right")    
plt.show() 


# ### Ex. 2
# Using the function `generate_data_clusters` generate a 2-dimensional dataset with 400 train samples and 200 test samples that are organized in 2 clusters, with 0.1 contamination. Train a KNN model from `pyod.models.knn`. Use 4 subplots in order to display using different colors (for inliers and outliers):
# 
# • Ground truth labels for training data 
# 
# • Predicted labels for training data 
# 
# • Ground truth labels for test data 
# 
# • Predicted labels for test data 
# 
# Use different values for the `n_neighbors` parameter and observe how this affects the detection of small clusters of anomalies. Also compute the balanced accuracy for each parameter.

# In[120]:


X_train, X_test, y_train, y_test = pyod.utils.data.generate_data_clusters(n_train=400, n_test=200, n_clusters=2, n_features=2, contamination=0.1, random_state=10)

from pyod.utils.utility import standardizer
X_train_norm, X_test_norm = standardizer(X_train, X_test)


# In[121]:


from pyod.models.knn import KNN 

from sklearn.metrics import balanced_accuracy_score

from matplotlib.colors import ListedColormap

cmap = ListedColormap(["#e584d0", "#14699a"])



clf_knn = KNN(contamination=0.1, n_neighbors = 5)

clf_knn.fit(X_train_norm)
y_train_pred = clf_knn.labels_
y_test_pred = clf_knn.predict(X_test_norm)

fig = plt.figure(figsize=plt.figaspect(1))
fig.set_figheight(7)
fig.set_figwidth(7)

ax = fig.add_subplot(2, 2, 1)
scatter = ax.scatter(X_train_norm[:, 0],X_train_norm[:, 1], c = y_train, cmap = cmap)
ax.set_title('Training, ground truth')

ax = fig.add_subplot(2, 2, 2)
ax.scatter(X_train_norm[:, 0],X_train_norm[:, 1], c = y_train_pred, cmap=cmap)
ax.set_title('Training, predictions')

ax = fig.add_subplot(2, 2, 3)
ax.scatter(X_test_norm[:, 0],X_test_norm[:, 1], c = y_test, cmap = cmap)
ax.set_title('Testing, ground truth')

ax = fig.add_subplot(2, 2, 4)
ax.scatter(X_test_norm[:, 0],X_test_norm[:, 1], c = y_test_pred, cmap = cmap)
ax.set_title('Testing, predictions')

fig.suptitle('KNN, n_neighbors = 5', fontsize=15)
plt.show()

print(f'BA, training data: {balanced_accuracy_score(y_train, y_train_pred):.3f}')
print(f'BA, test data: {balanced_accuracy_score(y_test, y_test_pred):.3f}')


# In[122]:


from pyod.utils.example import visualize

n_neighbors = [1, 2, 3, 10]

for k in n_neighbors:
    clf_knn = KNN(contamination=0.1, n_neighbors=k)
    clf_knn.fit(X_train_norm)

    y_train_pred = clf_knn.labels_
    y_test_pred = clf_knn.predict(X_test_norm)

    visualize(clf_knn, X_train_norm, y_train, X_test_norm, y_test, clf_knn.labels_, clf_knn.predict(X_test_norm), show_figure=True, save_figure=False)

    print(f'Balanced accuracy, training data, n_neighbors = {n_neighbors}: {balanced_accuracy_score(y_train, y_train_pred):.3f}')
    print(f'Balanced accuracy, test data, n_neighbors = {n_neighbors}: {balanced_accuracy_score(y_test, y_test_pred):.3f}')


# On this specific synthetic cluster, by the time n_neighbors = 5, the classifier seems to "stabilise" in the sense it mostly correctly classifies the training set (with one outlier point classified as inlier), while on test set it achieves perfect classification.

# ### Ex. 3
# In this exercise we will see the limitations of distance based algorithms like KNN. Specifically, we will observe how KNN behaves when our data clusters have different densities and how `pyod.models.lof.LOF` solves the problem by considering the variations of the local densities of the datapoints. 
# 
# First, generate 2 clusters (200 and 100 samples respectively) with 2-dimensional samples using (-10,-10) and (10, 10) as centers, 2 and 6 as standard deviations using `sklearn.datasets.make blobs()` function. 
# 
# Then, fit KNN and LOF with the generated data using a small contamination rate (0.07) and find the predicted labels. 
# 
# Use 2 subplots to plot (using different colors for inliers and outliers) the 2 clusters and observe how the 2 models behave for different `n_neighbors`.

# In[123]:


from sklearn.datasets import make_blobs

X, y = make_blobs(n_samples=[200,100], centers=[(-10,-10),(10,10)], cluster_std = [2,6], n_features=2, random_state=2)

X_norm = standardizer(X)
cmap = ListedColormap(["#e584d0", "#14699a"])

plt.scatter(X_norm[:, 0],X_norm[:, 1], c = "darkmagenta")
plt.title("2 clusters of differing density")
plt.show()


# In[124]:


from pyod.models.lof import LOF

n_neighbors = [1, 2, 3, 4, 5, 10]

for k in n_neighbors:

    clf_knn = KNN(contamination=0.07, n_neighbors=k)
    clf_lof = LOF(contamination=0.07, n_neighbors=k)

    clf_knn.fit(X_norm)
    clf_lof.fit(X_norm)

    y_pred_knn = clf_knn.labels_
    y_pred_lof= clf_lof.labels_

    plot_specs = [(0, X_norm, y_pred_knn, "KNN, predictions"),
                  (1, X_norm, y_pred_lof, "LOF, predictions")]

    mapping = {"KNN, predictions": y_pred_knn,
                "LOF, predictions": y_pred_lof}

    fig, axes = plt.subplots(1, 2, figsize=(10,5))

    for col, prediction, identity, subtitle in plot_specs:
        color_data = mapping.get(subtitle, identity)
        axes[col].scatter(prediction[:, 0], prediction[:, 1], c=color_data, cmap=cmap)
        axes[col].set_title(subtitle)

    fig.suptitle(f"KNN vs LOF performance (n_neighbors={k})", fontsize=14)
    plt.show()


# ### Ex. 4
# 
# For this exercise we will need the cardio dataset from ODDS (https://odds.cs.stonybrook.edu/cardiotocography-dataset/). Load the data using `scipy.io.loadmat()` and use `train_test_split()` to split it into train and test subsets. Normalize your data accordingly. 
# 
# You will use an ensemble of classifiers of the same type (KNN or LOF) in order to create an average/maximization strategy (average/maximum score will be returned). 
# 
# Create 10 KNN/LOF models for which you vary parameter `n_neighbors` from 30 to 120 (here you can use other intervals/steps if you observe that they produce better results). 
# 
# Fit each model, print the balanced accuracy (BA) for train/test data and store both the train and test scores in order to use them later. 
# 
# Normalize both scores using `pyod.utils.utility.standardizer()`and use `pyod.models.combination.average()` and `pyod.models.combination.maximization()` to find the final scores for the 2 strategies. 
# 
# For each of them find the threshold used for classification (using `numpy.quantile()` with the known contamination rate of the dataset), compute the predictions and print the balanced accuracy (BA).

# In[125]:


import scipy.io as sio
import os
cardio = sio.loadmat('cardio.mat')

remove = ["__header__", "__globals__", "__version__"]

for key in remove:
    cardio.pop(key, None)

# print(cardio)

values = list(cardio.values())

data = np.array(np.hstack((values[0],values[1].astype(int))))


# In[126]:


from sklearn.model_selection import train_test_split


X_train, X_test = train_test_split(data, test_size=0.30, random_state=42)

y_train = X_train[:,-1].astype(int)
y_test = X_test[:,-1].astype(int)

X_train = X_train[:, 0:-1]
X_test = X_test[:, 0:-1]


X_train_norm, X_test_norm = standardizer(X_train, X_test)


# In[127]:


neighbors = [30, 40, 50, 60, 70, 80, 90, 100, 110, 200]

# most of the following is directly lifted from: https://pyod.readthedocs.io/en/latest/examples/combination.html


n_clf = len(neighbors) 

train_scores_knn = np.zeros([X_train.shape[0], n_clf])
test_scores_knn = np.zeros([X_test.shape[0], n_clf])

for i in range(n_clf):
    k = neighbors[i]
    clf_knn = KNN(n_neighbors=k)
    clf_knn.fit(X_train_norm)

    y_train_pred = clf_knn.labels_
    y_test_pred = clf_knn.predict(X_test_norm)

    print(f'BA, training, KNN | n_neighbors = {k}: {balanced_accuracy_score(y_train, y_train_pred):.3f}')
    print(f'BA, test, KNN | n_neighbors = {k}: {balanced_accuracy_score(y_test, y_test_pred):.3f}')

    train_scores_knn[:, i] = clf_knn.decision_scores_
    test_scores_knn[:, i] = clf_knn.decision_function(X_test_norm)



# In[128]:


train_scores_lof = np.zeros([X_train.shape[0], n_clf])
test_scores_lof = np.zeros([X_test.shape[0], n_clf])

for i in range(n_clf):
    k = neighbors[i]
    clf_lof = LOF(n_neighbors=k)
    clf_lof.fit(X_train_norm)

    y_train_pred = clf_lof.labels_
    y_test_pred = clf_lof.predict(X_test_norm)

    print(f'BA, training, LOF | n_neighbors = {k}: {balanced_accuracy_score(y_train, y_train_pred):.3f}')
    print(f'BA, test, LOF | n_neighbors = {k}: {balanced_accuracy_score(y_test, y_test_pred):.3f}')

    train_scores_lof[:, i] = clf_lof.decision_scores_
    test_scores_lof[:, i] = clf_lof.decision_function(X_test_norm)


# In[129]:


# normalizing the scores with standardizer()

train_scores_knn_norm, test_scores_knn_norm = standardizer(train_scores_knn, test_scores_knn)

train_scores_lof_norm, test_scores_lof_norm = standardizer(train_scores_lof, test_scores_lof)


# In[131]:


# combine the scores for the models 

from pyod.models.combination import average, maximization

comb_by_average_knn = average(test_scores_knn_norm)
comb_by_maximization_knn = maximization(test_scores_knn_norm)

comb_by_average_lof = average(test_scores_lof_norm)
comb_by_maximization_lof = maximization(test_scores_lof_norm)


# In[132]:


# take np.quantile from the TRAINING combined scores with 0.9 bcz knwon contam rate is 10% = 0.1
# this gives the threshold to comapre the TESTING combined scroes against

pred_average_knn = (comb_by_average_knn > np.quantile(average(train_scores_knn_norm), q=0.90)).astype(int)
pred_max_knn = (comb_by_maximization_knn > np.quantile(maximization(train_scores_knn_norm), q=0.90)).astype(int)

ba_average_knn = balanced_accuracy_score(y_test, pred_average_knn)
ba_max_knn = balanced_accuracy_score(y_test, pred_max_knn)

print(f"KNN - Average - threshold: {np.quantile(average(train_scores_knn_norm), q=0.9):.3f} - BA (test): {ba_average_knn:.3f}")
print(f"KNN - Maximization - threshold: {np.quantile(maximization(train_scores_knn_norm), q=0.9):.3f} - BA (test): {ba_max_knn:.3f}")


# In[133]:


# and here's LOF, it does worse than KNN

pred_average_lof = (comb_by_average_lof > np.quantile(average(train_scores_lof_norm), q=0.90)).astype(int)
pred_max_lof = (comb_by_maximization_lof > np.quantile(maximization(train_scores_lof_norm), q=0.90)).astype(int)

ba_average_lof = balanced_accuracy_score(y_test, pred_average_lof)
ba_max_lof = balanced_accuracy_score(y_test, pred_max_lof)

print(f"LOF - Average - threshold: {np.quantile(average(train_scores_lof_norm), q=0.9):.3f} - BA (test): {ba_average_lof:.3f}")
print(f"LOF - Maximization - threshold: {np.quantile(maximization(train_scores_lof_norm), q=0.9):.3f} - BA (test): {ba_max_lof:.3f}")

