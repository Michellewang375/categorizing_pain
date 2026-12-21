import numpy as np
import joblib # save model
from sklearn.svm import SVC # sklearn - traditional machine learning, SVC - a model of SVM that does classification
from sklearn.model_selection import train_test_split # sk model selection - training data and test data
import pandas as pd

# loadata
testdata = np.load('/Users/michellewang/Desktop/t1/Code/painlevel.npy',allow_pickle=True)

def model_train():
    # load files
    datasets,labels = np.load('/Users/michellewang/Desktop/t1/Code/painlevel.npy', allow_pickle=True), np.load('/Users/michellewang/Desktop/t1/Code/levellab.npy', allow_pickle=True)
    # because of difference in model, need to allow pickle to be true in order to load data

    # test, train, split
    X_train, X_test, y_train, y_test = train_test_split(datasets, labels, test_size = 0.2, random_state = 0)
    # x is database, y is labels, testsize takes 20% of data not in random order. test needs label, train doesnt need label
    y_train, y_test = y_train.flatten(),y_test.flatten()

    # model building and training
    clf = SVC(C = 0.0000002, kernel = 'linear', probability = True, decision_function_shape = "ovo")
    # C(error term 容错率) kernel(function) probability(可能性）decision(ovo[one vs one] ovr[one vs rest])
    print("[INFO] Successfully initialize a new model!")
    print("[INFO] Training the model ...")
    clt = clf.fit(X_train, y_train)
    # starts training model
    print('[INFO] The Model Has Been Trained.')
    joblib.dump(clt, "svm_1.pk1")
    # save model and save it to pk(pickle)
    print('[INFO] The Model Has Been Saved.')
    acc = clt.score(X_test, y_test)
    # clt.score(same as model.score) finding out the accuracy percentage
    print('[INFO] The accuracy of the model is,', acc)
    print (clt)
if __name__ == "__main__":
    model_train()
    # use def function
