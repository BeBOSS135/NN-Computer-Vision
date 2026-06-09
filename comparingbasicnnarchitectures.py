import os
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")         
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras import layers, models, mixed_precision
from tensorflow.keras.datasets import mnist
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Reproducibility
SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)

# Enable TF32 and mixed precision for max GPU throughput
tf.config.experimental.enable_tensor_float_32_execution(True)
mixed_precision.set_global_policy('mixed_float16')

os.makedirs("figures", exist_ok=True) 

start_time = time.time()

# Data Loading & Normalization
# Values Divided By 255.0 (Grayscale) for Faster Calculations
(X_train_full, y_train_full), (X_test, y_test) = mnist.load_data()

X_train_full = X_train_full / 255.0    # scale pixels to [0, 1]
X_test       = X_test       / 255.0

print(f"Train set : {X_train_full.shape}")
print(f"Test  set : {X_test.shape}")

# Model Factories
# 2D to 1D Input of 784 pixels
# Dropout to Avoid Overfitiing
# Float 32 for Mixed Precision
def create_dnn() -> models.Sequential:
    model = models.Sequential([
        layers.Flatten(input_shape=(28, 28)),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(64,  activation="relu"),
        layers.Dense(10,  activation="softmax", dtype="float32"),
    ], name="DNN")
    
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
        jit_compile=True  # XLA
    )
    return model

# 32, 64, 128 Filters to Perfectly Align WWith GPU Memory Register(maximize proccesing speed)
# 3x3 Grids to Maximize Efficiency
# Shrinking Image Dimensions and Doubling Depth(grids)
# Heavy Dropout Before the Final Dense Layer to Avoid Overfitiing
def create_cnn() -> models.Sequential:
    model = models.Sequential([
        layers.Reshape((28, 28, 1), input_shape=(28, 28)),
        layers.Conv2D(32,  (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64,  (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(10,  activation="softmax", dtype="float32"),
    ], name="CNN")
    
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
        jit_compile=False  # XLA Disabled for CNN
    )
    return model

# Helper Functions
def get_metrics(y_true: np.ndarray, y_pred_probs: np.ndarray) -> tuple:
    y_pred = np.argmax(y_pred_probs, axis=1)
    acc  = accuracy_score (y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec  = recall_score   (y_true, y_pred, average="macro", zero_division=0)
    f1   = f1_score       (y_true, y_pred, average="macro", zero_division=0)
    return acc, prec, rec, f1


def save_loss_curve(history, model_name: str, fold: int) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history.history["loss"],     label="Train loss")
    ax.plot(history.history["val_loss"], label="Validation loss")
    ax.set_title(f"{model_name} – Fold {fold} | Loss curves")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    fig.tight_layout()
    path = f"figures/{model_name}_fold{fold}_loss.png"
    fig.savefig(path, dpi=120)
    plt.show()
    plt.close(fig)
    print(f"  Loss curve saved → {path}")

# Training configuration
# 256 Batch Size for GPU Optimization
# Reverts to Lowest val_loss Epoch
EPOCHS   = 50 
PATIENCE = 7 
BATCH_SIZE = 256 

EARLY_STOP_KWARGS = dict(
    monitor="val_loss",
    patience=PATIENCE,
    restore_best_weights=True,
)

# K-Fold Cross-Validation
# Stratified To Ensure an Even Split Between Classes
# EarlyStopping to Avoid Overfitting/Save time
# Restores The Best Weight
# Saving Only The Best Models
skf = StratifiedKFold(n_splits=6, shuffle=True, random_state=SEED)

results_list: list[list] = []
best_dnn_acc,   best_cnn_acc   = 0.0, 0.0
best_dnn_model, best_cnn_model = None, None

for fold_no, (train_idx, val_idx) in enumerate(
        skf.split(X_train_full, y_train_full), start=1):

    print(f"\n{'='*50}\n  Fold {fold_no} / 6\n{'='*50}")

    X_tr,  X_val = X_train_full[train_idx], X_train_full[val_idx]
    y_tr,  y_val = y_train_full[train_idx], y_train_full[val_idx]

    # DNN
    print("  Training DNN …")
    dnn      = create_dnn()
    dnn_hist = dnn.fit(
        X_tr, y_tr,
        batch_size      = BATCH_SIZE,
        epochs          = EPOCHS,
        validation_data = (X_val, y_val),
        callbacks       = [EarlyStopping(**EARLY_STOP_KWARGS)],
        verbose         = 2,
    )
    save_loss_curve(dnn_hist, "DNN", fold_no)

    dnn_tr_metrics = get_metrics(y_tr,   dnn.predict(X_tr,   batch_size=BATCH_SIZE, verbose=0))
    dnn_te_metrics = get_metrics(y_test, dnn.predict(X_test, batch_size=BATCH_SIZE, verbose=0))

    results_list.append(["DNN", "Train", fold_no, *dnn_tr_metrics])
    results_list.append(["DNN", "Test",  fold_no, *dnn_te_metrics])

    # Best DNN
    if dnn_te_metrics[0] > best_dnn_acc:
        best_dnn_acc   = dnn_te_metrics[0]
        best_dnn_model = dnn

    # CNN
    print("  Training CNN …")
    cnn      = create_cnn()
    cnn_hist = cnn.fit(
        X_tr, y_tr,
        batch_size      = BATCH_SIZE,
        epochs          = EPOCHS,
        validation_data = (X_val, y_val),
        callbacks       = [EarlyStopping(**EARLY_STOP_KWARGS)],
        verbose         = 2,
    )
    save_loss_curve(cnn_hist, "CNN", fold_no)

    cnn_tr_metrics = get_metrics(y_tr,   cnn.predict(X_tr,   batch_size=BATCH_SIZE, verbose=0))
    cnn_te_metrics = get_metrics(y_test, cnn.predict(X_test, batch_size=BATCH_SIZE, verbose=0))

    results_list.append(["CNN", "Train", fold_no, *cnn_tr_metrics])
    results_list.append(["CNN", "Test",  fold_no, *cnn_te_metrics])

    # Best CNN
    if cnn_te_metrics[0] > best_cnn_acc:
        best_cnn_acc   = cnn_te_metrics[0]
        best_cnn_model = cnn

print("\nAll folds complete.")

# Results DataFrame & Save
COLUMNS = ["Technique name", "Set", "Fold number",
           "Accuracy", "Precision", "Recall", "F1 score"]

df_erotima1 = pd.DataFrame(results_list, columns=COLUMNS)
df_erotima1.to_csv("erotima1.csv", index=False)

print(f"\nSaved erotima1.csv  ({len(df_erotima1)} rows)")
print(df_erotima1.to_string(index=False))

best_dnn_model.save("best_dnn.h5")
best_cnn_model.save("best_cnn.h5")

print(f"\nBest DNN test accuracy : {best_dnn_acc:.4f}  → best_dnn.h5")
print(f"Best CNN test accuracy : {best_cnn_acc:.4f}  → best_cnn.h5")

y_pred_best = np.argmax(best_cnn_model.predict(X_test, batch_size=BATCH_SIZE, verbose=0), axis=1)
cm = confusion_matrix(y_test, y_pred_best)

fig, ax = plt.subplots(figsize=(9, 8))
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                               display_labels=np.arange(10))
disp.plot(ax=ax, colorbar=True, cmap='Blues')
ax.set_title('Confusion Matrix – Best CNN (MNIST Test Set)', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('figures/CNN_confusion_matrix.png', dpi=150)
plt.show()
print("Confusion matrix saved.")

elapsed = time.time() - start_time
print(f"\nTotal execution time: {elapsed / 60:.2f} minutes")