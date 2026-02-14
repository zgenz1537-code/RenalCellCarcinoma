if True:
    from reset_random import reset_random

    reset_random()
import os
import shutil

import numpy as np
import pandas as pd
from keras.callbacks import ModelCheckpoint
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle
from model import buildENN
from utils import CLASSES, TrainingCallback, plot
from matplotlib import pyplot as plt
from keras.utils import to_categorical

plt.rcParams["font.family"] = "IBM Plex Mono"


ACC_PLOT = plt.figure(num=1)
LOSS_PLOT = plt.figure(num=2)

RESULTS_PLOT = {
    "80:20": {
        "Train": {
            "CONF_MAT": plt.figure(num=3),
            "PR_CURVE": plt.figure(num=4),
            "ROC_CURVE": plt.figure(num=5),
        },
        "Test": {
            "CONF_MAT": plt.figure(num=6),
            "PR_CURVE": plt.figure(num=7),
            "ROC_CURVE": plt.figure(num=8),
        },
    },
    "70:30": {
        "Train": {
            "CONF_MAT": plt.figure(num=9),
            "PR_CURVE": plt.figure(num=10),
            "ROC_CURVE": plt.figure(num=11),
        },
        "Test": {
            "CONF_MAT": plt.figure(num=12),
            "PR_CURVE": plt.figure(num=13),
            "ROC_CURVE": plt.figure(num=14),
        },
    },
}


def get_data():
    print("[INFO] Loading Data")
    f_path = "Data/features/features.npy"
    l_path = "Data/features/labels.npy"
    return np.load(f_path), np.load(l_path)


def train():
    x, y = get_data()

    print("[INFO] Scaling Data Using Standard Scaler")
    ss = StandardScaler()
    x = ss.fit_transform(x)
    with open("Data/ss.pkl", "wb") as f:
        pickle.dump(ss, f)

    print("[INFO] Splitting Train|Test Data")
    train_x, test_x, train_y, test_y = train_test_split(
        x, y, test_size=0.3, shuffle=True, random_state=1
    )

    x = np.expand_dims(x, axis=1)
    train_x = np.expand_dims(train_x, axis=1)
    test_x = np.expand_dims(test_x, axis=1)

    y = to_categorical(y, num_classes=len(CLASSES))
    train_y = to_categorical(train_y, num_classes=len(CLASSES))
    test_y = to_categorical(test_y, num_classes=len(CLASSES))

    print("[INFO] Train X Shape :: {0}".format(train_x.shape))
    print("[INFO] Train Y Shape :: {0}".format(train_y.shape))
    print("[INFO] Test X Shape :: {0}".format(test_x.shape))
    print("[INFO] Test Y Shape :: {0}".format(test_y.shape))

    model_dir = "model"
    if os.path.isdir(model_dir):
        shutil.rmtree(model_dir)
    os.makedirs(model_dir, exist_ok=True)

    acc_loss_csv_path = os.path.join(model_dir, "acc_loss.csv")
    model_path = os.path.join(model_dir, "model.h5")
    training_cb = TrainingCallback(acc_loss_csv_path, ACC_PLOT, LOSS_PLOT)
    checkpoint = ModelCheckpoint(
        model_path,
        save_best_only=True,
        save_weights_only=True,
        monitor="val_accuracy",
        mode="max",
        verbose=False,
    )

    model = buildENN(train_x.shape[1:], len(CLASSES))

    initial_epoch = 0
    if os.path.isfile(model_path) and os.path.isfile(acc_loss_csv_path):
        print("[INFO] Loading Pre-Trained Model :: {0}".format(model_path))
        model.load_weights(model_path)
        initial_epoch = len(pd.read_csv(acc_loss_csv_path))

    print("[INFO] Fitting Data")
    model.fit(
        x,
        y,
        validation_data=(test_x, test_y),
        epochs=50,
        batch_size=100,
        initial_epoch=initial_epoch,
        callbacks=[training_cb, checkpoint],
        verbose=False,
    )

    model.load_weights(model_path)

    splits = {
        "80:20": 0.2,
        "70:30": 0.3,
    }

    for split in splits:
        print("[INFO] Evaluating Training|Testing ==> {0}".format(split))
        train_x, test_x, train_y, test_y = train_test_split(
            x, y, test_size=splits[split], shuffle=True, random_state=1
        )

        train_prob = model.predict(train_x, verbose=False)
        train_pred = np.argmax(train_prob, axis=1)
        plot(
            np.argmax(train_y, axis=1),
            train_pred,
            train_prob,
            RESULTS_PLOT[split],
            "results/{0}/Train".format(split.replace(":", "-")),
            split.split(":")[0],
            split,
        )

        test_prob = model.predict(test_x, verbose=False)
        test_pred = np.argmax(test_prob, axis=1)
        plot(
            np.argmax(test_y, axis=1),
            test_pred,
            test_prob,
            RESULTS_PLOT[split],
            "results/{0}/Test".format(split.replace(":", "-")),
            split.split(":")[1],
            split,
        )


if __name__ == "__main__":
    train()
