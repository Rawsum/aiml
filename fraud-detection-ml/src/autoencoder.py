import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from src.config import AUTOENCODER_EPOCHS, AUTOENCODER_BATCH, ENCODING_DIM

def build_autoencoder(input_dim, encoding_dim=ENCODING_DIM):
    inp = layers.Input(shape=(input_dim,))
    x = layers.Dense(64, activation="relu")(inp)
    x = layers.Dense(32, activation="relu")(x)
    encoded = layers.Dense(encoding_dim, activation="relu")(x)
    x = layers.Dense(32, activation="relu")(encoded)
    x = layers.Dense(64, activation="relu")(x)
    decoded = layers.Dense(input_dim, activation="linear")(x)
    autoencoder = models.Model(inputs=inp, outputs=decoded)
    autoencoder.compile(optimizer="adam", loss="mse")
    return autoencoder

def train_autoencoder(autoencoder, X_train_normal, epochs=AUTOENCODER_EPOCHS, batch_size=AUTOENCODER_BATCH):
    es = callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    history = autoencoder.fit(
        X_train_normal, X_train_normal,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        shuffle=True,
        callbacks=[es],
        verbose=2
    )
    return history

def compute_reconstruction_error(autoencoder, X):
    recon = autoencoder.predict(X)
    mse = np.mean(np.square(recon - X), axis=1)
    return mse
