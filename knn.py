import sklearn
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt


def run_knn(X_train, y_train, X_val, y_val):


    #Fitting the random scalar:
    scalar = sklearn.preprocessing.StandardScaler()
    scalar.fit(X_train) #Fitting scalar on the training subset

    X_train_sc = scalar.transform(X_train)  #Transformed Data sets
    X_val_sc = scalar.transform(X_val)


    #Model
    #k-NN sweep
    k_values = [1, 3, 5, 9, 15, 21] #k values to test.
    knn_models = {} #
    knn_train_accs = {}
    knn_validation_accs = {}



    for k in k_values:
        knn = KNeighborsClassifier(n_neighbors=k) #Initilise the modal object.
        knn.fit(X_train_sc, y_train) #Train the object on the data
        validation_predicition = knn.predict(X_val_sc) #predict th
        #Modele models
        knn_models[k] = knn #Saving each fitted model with it's respective k value
        knn_validation_accs[k] = balanced_accuracy_score(y_val, validation_predicition) #Checks the model's prediction against the y_val (correct answers)
        knn_train_accs[k] = balanced_accuracy_score(y_train, knn.predict(X_train_sc)) # One time training accuracy score, for transparency.
        print(f'k={k}  Training acc: {knn_train_accs[k]}')
        print(f'Validation balanced acc: {knn_validation_accs[k]}') #Display


    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(list(knn_validation_accs), list(knn_validation_accs.values()), marker="o", label="validation")
    ax.plot(list(knn_train_accs), list(knn_train_accs.values()), marker="o", label="train")
    ax.set_xlabel("k"); ax.set_ylabel("balanced accuracy"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("results/knn_k_sweep.png", dpi=300)
    plt.close(fig)

    best_k = max(knn_validation_accs, key=knn_validation_accs.get) #Finds the k with it's corresponding value the highest.
    best_knn = knn_models[best_k] #retrives the best k model
    best_knn_validation_acc = knn_validation_accs[best_k] #Stores the highest accuracy value
    best_knn_train_acc = accuracy_score(y_train, best_knn.predict(X_train_sc)) #Stores the best k's training accuracy.
    print(f'Best k = {best_k}')
    print(f'(validation acc {best_knn_validation_acc:})') #Displays results

    return best_knn, scalar, best_k, best_knn_validation_acc