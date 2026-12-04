import sklearn
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score


def dummy_classifier(X_train, y_train, X_val, y_val):

    scaler = sklearn.preprocessing.StandardScaler()
    scaler.fit(X_train)
    X_train_sc = scaler.transform(X_train)
    X_val_sc = scaler.transform(X_val)
    
    # Dummy classifier
    dummy_clf = DummyClassifier(strategy="most_frequent")
    dummy_clf.fit(X_train_sc, y_train)
    
    y_val_pred = dummy_clf.predict(X_val_sc)
    val_score = dummy_clf.score(X_val_sc, y_val)
    val_bal_score = balanced_accuracy_score(y_val,y_val_pred)
    
    print(f"Validation accuracy with dummy classifier: {100*round(val_score, 2)}%")
    print(f"Validation balanced accuracy with dummy classifier: {100*round(val_bal_score, 2)}")
    print()

    return dummy_clf, scaler, "most_frequent", val_bal_score

