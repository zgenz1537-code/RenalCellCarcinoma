if True:
    from reset_random import reset_random

    reset_random()
import glob
import os
import time

import cmapy
import cv2
import numpy as np
import tqdm
from keras.models import Model
from keras.applications.densenet import DenseNet169, preprocess_input
from keras_preprocessing.image import load_img, img_to_array

from utils import CLASSES

SHAPE = (224, 224, 3)


def get_densenet_169_model():
    model = DenseNet169(input_shape=SHAPE, weights="imagenet", include_top=False)
    return model


def get_feature_map_model(model):
    layer_outputs = [layer.output for layer in model.layers[1:]]
    feature_map_model = Model(model.input, layer_outputs)
    return feature_map_model


def get_image_to_predict(im_path):
    img = load_img(im_path, target_size=SHAPE)
    x = img_to_array(img)
    x = np.expand_dims(x, axis=0)
    return preprocess_input(x)


def get_feature(img, model):
    feature = model.predict(img, verbose=False)
    feature = feature.mean(axis=1).mean(axis=1).ravel()
    return feature


def get_feature_image(img, model):
    feature_map = model.predict(img, verbose=False)[3]
    feature_image = feature_map[0, :, :, -1]
    feature_image -= feature_image.mean()
    feature_image /= feature_image.std()
    feature_image *= 64
    feature_image += 128
    feature_image = np.clip(feature_image, 0, 255).astype(np.uint8)
    return feature_image


if __name__ == "__main__":
    DATA_DIR = "Data/preprocessed"
    SAVE_DIR = "Data/features"

    mnetv2_m = get_densenet_169_model()

    mnetv2_fmm = get_feature_map_model(mnetv2_m)

    features = []
    labels = []
    for c in CLASSES:
        sd = os.path.join(SAVE_DIR, c)
        os.makedirs(sd, exist_ok=True)
        images_list = sorted(glob.glob(os.path.join(DATA_DIR, c, "*.jpg")))
        for img_path in tqdm.tqdm(
            images_list, desc="[INFO] Extracting Features For Class :: {0}".format(c)
        ):
            im_name = os.path.basename(img_path)
            im_save_path = os.path.join(sd, im_name)
            mnetv2_im = get_image_to_predict(img_path)
            mnetv2_fe = get_feature(mnetv2_im, mnetv2_m)
            features.append(mnetv2_fe)
            labels.append(CLASSES.index(c))
            mnetv2_im = get_feature_image(mnetv2_im, mnetv2_fmm)
            mnetv2_im = cv2.resize(mnetv2_im, SHAPE[:-1])
            mnetv2_im = cv2.applyColorMap(mnetv2_im, cmapy.cmap("viridis"))
            cv2.imwrite(im_save_path, mnetv2_im)
        time.sleep(0.1)
    features = np.array(features, ndmin=2)
    print("[INFO] Features Shape :: {0}".format(features.shape))
    print("[INFO] Saving Features and Labels")
    f_path = os.path.join(SAVE_DIR, "features.npy")
    np.save(f_path, features)
    labels = np.array(labels)
    l_path = os.path.join(SAVE_DIR, "labels.npy")
    np.save(l_path, labels)
