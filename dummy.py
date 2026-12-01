import soundfile as sf
import IPython
import numpy as np
import matplotlib.pyplot as plt
from glob import glob
import pickle
import pandas as pd
import sklearn
import torch
import torchcodec
from datasets import load_dataset
from datasets import Audio
from os.path import join
import os
from tqdm import tqdm
from pedalboard import Pedalboard, Distortion, Clipping, Bitcrush
from pedalboard.io import AudioFile
import librosa
import random
from sklearn.dummy import DummyClassifier


def dummy_classifier():

    scaler = sklearn.preprocessing.StandardScaler()
    scaler.fit(X_train)
    X_train_sc = scaler.transform(X_train)
    X_test_sc = scaler.transform(X_test)
    X_val_sc = scaler.transform(X_val)
    
    # Dummy classifier
    dummy_clf = DummyClassifier(strategy="most_frequent")
    dummy_clf.fit(X_train_sc, y_train)
    
    y_val_pred = dummy_clf.predict(X_val_sc)
    val_score = dummy_clf.score(X_val_sc, y_val)
    
    y_test_pred = dummy_clf.predict(X_test_sc)
    test_score = dummy_clf.score(X_test_sc, y_test)
    
    print(f"Validation accuracy with dummy classifier: {100*round(val_score, 2)}%")
    print(f"Test accuracy with dummy classifier: {100*round(test_score, 2)}%")
    print()

    return null

