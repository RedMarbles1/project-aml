import argparse
import os
import pickle

#AI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

#Metrics are different
from sklearn.metrics import balanced_accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

#Import Data from other files
from main import df


#Load Data returns a dictionary

#CLean
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier

#This has to be done three times. - one for each held out modal
#AFter I expect all the results to be added to a file
held_out_modal = ['clipping','asymmetric','distortion']


#What exact data do we need?
#scaling the features
K_VALUES = [1, 3, 5, 9, 15, 25, 51]

#Fit the data:
StandardScaler().fit(X_train)

model = KNeighborsClassifier(n_neighbors=k, weights=weights, n_jobs=-1)
model.fit(X_train_scaled, y_train)

#Is there a label map?
#Feature extraction has done the label_list (y) and the label_map(Dictionary), and X (Massive matrix, where each column is a feature)



#Take X and Y arrays and split into the different cells using train_test_split(). First split.
X_train, X_middleman, y_train, y_middleman = sklearn.model_selection.train_test_split(X, y, test_size = 0.30, stratify = y, random_state = 42)

#Second Split
X_val, X_test, y_val, y_test = sklearn.model_selection.train_test_split(X_middleman, y_middleman, test_size = 0.50, stratify= y_middleman, random_state = 42)


#Fitting the random scalar:
scalar = sklearn.preprocessing.StandardScaler()
scalar.fit(X_train) #Fitting scalar on the training subset

X_train_sc = scalar.transform(X_train)  #Transformed Data sets
X_val_sc = scalar.transform(X_val)
X_test_sc = scalar.transform(X_test)

""""
#Plotting the graph
plt.figure()
plt.scatter(X_train[:, 0], X_train[:, 2], c=y_train)
plt.title('Training data: ZCR vs RMS (unscaled)')
plt.xlabel('RMS')
plt.ylabel('ZCR')

plt.figure()
plt.scatter(X_train_sc[:, 0], X_train_sc[:, 2], c=y_train)
plt.title('Training data: ZCR vs RMS (scaled)')
plt.xlabel('ZCR (standardised)')
plt.ylabel('RMS (standardised)')
plt.show()
#Set up, to improve readability.
"""

##NEEDS TESTING - Checks everything scaled right
#-------------------------
feature_names = [f"f{i}" for i in range(X_train.shape[1])]
df_unscaled = pd.DataFrame(X_train, columns=feature_names)
df_scaled = pd.DataFrame(X_train_sc, columns=feature_names)

# 1. Scale check across all 14 features
fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
df_unscaled.boxplot(ax=axes[0], rot=45)
axes[0].set_title("Unscaled feature distributions")

df_scaled.boxplot(ax=axes[1], rot=45)
axes[1].set_title("Standardised feature distributions")
plt.tight_layout()
plt.show()
#-----------------------------

#Pretend everything has scaled right

#Model
#k-NN sweep
k_values = [1, 3, 5, 9, 15, 21] #k values to test.
knn_models = {} #
knn_validation_accs = {}



for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k) #Initilise the modal object.
    knn.fit(X_train_sc, y_train) #Train the object on the data
    validation_predicition = knn.predict(X_val_sc) #predict th
    #Modele models
    knn_models[k] = knn #Saving each fitted model with it's respective k value
    knn_validation_accs[k] = accuracy_score(y_val, validation_predicition) #CHecks the model's prediction against the y_val (correct answers)
    train_acc = accuracy_score(y_train, knn.predict(X_train_sc)) # One time training accuracy score, for transparency.
    print(f'k={k}  Training acc: {train_acc}')
    print(f'Validation acc: {knn_validation_accs[k]}') #Display

best_k = max(knn_validation_accs, key=knn_validation_accs.get) #Finds the k with it's corresponding value the highest.
best_knn = knn_models[best_k] #retrives the best k model
best_knn_validation_acc = knn_validation_accs[best_k] #Stores the highest accuracy value
best_knn_train_acc = accuracy_score(y_train, best_knn.predict(X_train_sc)) #Stores the best k's training accuracy.
print(f'Best k = {best_k}')
print(f'(validation acc {best_knn_validation_acc:})') #Displays results

# Compare LR to kNN
if best_knn_validation_acc > lr_validation_acc:
    best_model, best_name = best_knn, f"k-NN (k={best_k})"
else:
    best_model, best_name = Log_Reg, "Logistic Regression"
print('The best modal for the data is:', best_name)

# Put the test set thru the chosen model
test_pred = best_model.predict(X_test_sc)
test_acc = accuracy_score(y_test, test_pred)
print('Test accuracy:', test_acc )

#Use confusion matrix to get a more accurate picture of whats happening
con_mat = confusion_matrix(y_test, test_pred) #Testing for accuracy
print(label_map)
print(con_mat)

# performance accross the different classes.
Class_acc_mat = con_mat.diagonal() / con_mat.sum(axis=1)
print('Per-class accuracy:', Class_acc_mat)
#Print graph 
#Models
#Evaluation
