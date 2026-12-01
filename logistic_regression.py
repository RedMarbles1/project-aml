
# Logistic regression 
def run_LR():
    from sklearn.linear_model import LogisticRegression
    # Fit the logistic regression model
    
    lr_model = sklearn.linear_model.LogisticRegression()
    lr_model.fit(X_train_sc, y_train)
    
    # Get accuracies on train test and val
    
    def print_accuracy(X_sc, y, split):
        lr_pred = lr_model.predict(X_sc)
        lr_acc = 100*round(sklearn.metrics.accuracy_score(y, lr_pred), 2)
        lr_cm = sklearn.metrics.confusion_matrix(y, lr_pred)
        print(f"{split} accuracy with logistic regression: {lr_acc}%")
        print(f"The confusion matrix for {split} is \n {lr_cm} \n")
    
    print_accuracy(X_train_sc, y_train, "Train")
    
    print_accuracy(X_test_sc, y_test, "Test")
    
    print_accuracy(X_val_sc, y_val, "Validation")
    
    
    
    # Use this for further invesetigation on efficiency of model
    lr_val_prob = lr_model.predict_proba(X_val_sc)

    return null

