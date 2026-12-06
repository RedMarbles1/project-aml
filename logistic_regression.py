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
    
    # Fit the logistic regression model
    
    lr_model = sklearn.linear_model.LogisticRegression(class_weight="balanced", max_iter = 5000)
    lr_model.fit(X_train_sc, y_train)
    
    # Get accuracies on train test and val
    
    def print_accuracy(X_sc, y, split):
        lr_pred = lr_model.predict(X_sc)
        lr_acc = 100*round(sklearn.metrics.accuracy_score(y, lr_pred), 2)
        lr_cm = sklearn.metrics.confusion_matrix(y, lr_pred)
        print(f"{split} accuracy with logistic regression: {lr_acc}%")
        print(f"The confusion matrix for {split} is \n {lr_cm} \n")
    
    print_accuracy(X_train_sc, y_train, "Train")
    
    print_accuracy(X_val_sc, y_val, "Validation")
    
    
    
    # Use this for further invesetigation on efficiency of model
    lr_val_prob = lr_model.predict_proba(X_val_sc)
    val_score = balanced_accuracy_score(y_val, lr_model.predict(X_val_sc))
    return lr_model, scaler, "C=1 (default)", val_score

