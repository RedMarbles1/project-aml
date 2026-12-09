import sklearn
import sklearn.metrics
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score

# Logistic regression 
def run_LR(X_train, y_train, X_val, y_val):
    from sklearn.linear_model import LogisticRegression
    # Scale using the training data only
    scaler = StandardScaler()
    scaler.fit(X_train)
    X_train_sc = scaler.transform(X_train)
    X_val_sc = scaler.transform(X_val)
    


    # Get accuracies on train test and val
    
    def print_accuracy(X_sc, y, split, c_value):
        lr_pred = lr_model.predict(X_sc)
        lr_acc = 100*round(sklearn.metrics.balanced_accuracy_score(y, lr_pred), 2)
        print(f"{split} balanced accuracy with logistic regression: {lr_acc}% for C: {c_value} ")

    # Fit the logistic regression model
    best_c = 0
    best_model = None
    best_val_score = 0
    for c_value in [0.01, 0.1, 1, 10]:
        lr_model = sklearn.linear_model.LogisticRegression(C=c_value,class_weight="balanced", max_iter=5000, penalty="l2")
        lr_model.fit(X_train_sc, y_train)
        print_accuracy(X_train_sc, y_train, "Train", c_value)
        print_accuracy(X_val_sc, y_val, "Validation", c_value)
        val_score = balanced_accuracy_score(y_val, lr_model.predict(X_val_sc))
        if val_score > best_val_score:
            best_c = c_value
            best_model = lr_model
            best_val_score = val_score
    
    


    return lr_model, scaler, "C=1 (default)", val_score

