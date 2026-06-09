import os, time, random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras import layers, models, backend as K, mixed_precision
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.datasets import fashion_mnist
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Reproducibility
SEED = 42
np.random.seed(SEED)
random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

# Enable TF32 and mixed precision for max GPU throughput
tf.config.experimental.enable_tensor_float_32_execution(True)
mixed_precision.set_global_policy('mixed_float16')

# Training configuration
# 256 Batch Size for GPU Optimization
N_FOLDS          = 6
BATCH_SIZE       = 256      
EPOCHS_SCRATCH   = 150 
EPOCHS_FREEZE    = 40 
EPOCHS_FINETUNE  = 20

LR_SCRATCH       = 1e-3
LR_FREEZE        = 1e-3
LR_FINETUNE      = 1e-5     

CLASS_NAMES = ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

# h5 Files MUST Be in /content Direcory
BASE_DIR    = './'
DNN_H5_PATH = os.path.join(BASE_DIR, 'best_dnn.h5')
CNN_H5_PATH = os.path.join(BASE_DIR, 'best_cnn.h5')

os.makedirs("figures", exist_ok=True)

# Data Loading & Normalization
# Values Divided By 255.0 (Grayscale) for Faster Calculations
print("=" * 65)
print("Loading Fashion-MNIST ...")
print("=" * 65)

(X_train_full, y_train_full), (X_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()

# Normalize to [0, 1] 
X_train_full = X_train_full.astype('float32') / 255.0
X_test       = X_test.astype('float32')       / 255.0

print(f"  Train full : {X_train_full.shape}  |  Test : {X_test.shape}")

# Model Factories
# 2D to 1D Input of 784 pixels
# Dropout to Avoid Overfitiing
# Float 32 for Mixed Precision
def build_dnn(name='DNN', lr=LR_SCRATCH):
    model = models.Sequential([
        layers.Flatten(input_shape=(28, 28)),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(64,  activation="relu"),
        layers.Dense(10,  activation="softmax", dtype="float32"),
    ], name=name)
    model.compile(optimizer=Adam(learning_rate=lr), loss="sparse_categorical_crossentropy", metrics=['accuracy'], jit_compile=True)
    return model

# 32, 64, 128 Filters to Perfectly Align WWith GPU Memory Register(maximize proccesing speed)
# 3x3 Grids to Maximize Efficiency
# Shrinking Image Dimensions and Doubling Depth(grids)
# Heavy Dropout Before the Final Dense Layer to Avoid Overfitiing
def build_cnn(name='CNN', lr=LR_SCRATCH):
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
    ], name=name)
    model.compile(optimizer=Adam(learning_rate=lr), loss="sparse_categorical_crossentropy", metrics=['accuracy'], jit_compile=False)
    return model

# Helper Functions
def get_metrics(model, X, y):
    y_pred = np.argmax(model.predict(X, batch_size=BATCH_SIZE, verbose=0), axis=1)
    acc  = accuracy_score(y, y_pred)
    prec = precision_score(y, y_pred, average='macro', zero_division=0)
    rec  = recall_score(y, y_pred, average='macro', zero_division=0)
    f1   = f1_score(y, y_pred, average='macro', zero_division=0)
    return acc, prec, rec, f1

results_rows = []
def record(technique, set_name, fold, acc, prec, rec, f1):
    results_rows.append({
        'Technique name [DNN/CNN from_scratch or _transfer]': technique, 
        'Set [Train/Test]': set_name, 
        'Fold number': fold,
        'Accuracy': round(acc, 4), 'Precision': round(prec, 4),
        'Recall': round(rec, 4), 'F1 score': round(f1, 4),
    })

# K-Fold Cross-Validation
# Stratified To Ensure an Even Split Between Classes
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
fold_indices = list(skf.split(X_train_full, y_train_full))

histories_scratch = {'DNN_from_scratch': [], 'CNN_from_scratch': []}
histories_transfer = {'DNN_transfer': [], 'CNN_transfer': []}

start_time = time.time()

# From Scratch Training
# Train 150 epochs, no early stopping, no checkpoints
print("\n" + "=" * 65)
print(f"Training from scratch ({EPOCHS_SCRATCH} epochs)")
print("=" * 65)

for fold, (tr_idx, va_idx) in enumerate(fold_indices, 1):
    print(f"\n{'─' * 60}\n  Fold {fold}/{N_FOLDS}\n{'─' * 60}")
    X_tr, y_tr = X_train_full[tr_idx], y_train_full[tr_idx]
    X_va, y_va = X_train_full[va_idx], y_train_full[va_idx]

    for arch_name, builder in [('DNN_from_scratch', build_dnn), ('CNN_from_scratch', build_cnn)]:
        K.clear_session()
        model = builder(name=arch_name, lr=LR_SCRATCH)

        hist = model.fit(
            X_tr, y_tr, batch_size=BATCH_SIZE, epochs=EPOCHS_SCRATCH,
            validation_data=(X_va, y_va), verbose=0
        )
        histories_scratch[arch_name].append(hist)

        for set_name, X_eval, y_eval in [('Train', X_tr, y_tr), ('Test', X_test, y_test)]:
            acc, prec, rec, f1 = get_metrics(model, X_eval, y_eval)
            record(arch_name, set_name, fold, acc, prec, rec, f1)
            print(f"    {arch_name} | {set_name} | Fold {fold} → Acc={acc:.4f}  Prec={prec:.4f}  Rec={rec:.4f}  F1={f1:.4f}")
        

# Transfer Learning Training
# [:-1]: layer.trainable = False , Freezes All Layers Except the Final Output Layer
# The Network Doesnt Actually Train On the Images, It Just Learns to Categorize them Into the New Classes
# layer.trainable = True , Unfreezes and Uses a Minuscule Learning Rate (Adam(1e-5)) to Prevent Catastrophic Forgetting
# The Network Now Learns to Refine Features Throughout the Entire Architecture
print("\n" + "=" * 65)
print(f"Transfer learning (freeze {EPOCHS_FREEZE}ep + fine-tune {EPOCHS_FINETUNE}ep)")
print("=" * 65)

for fold, (tr_idx, va_idx) in enumerate(fold_indices, 1):
    print(f"\n{'─' * 60}\n  Fold {fold}/{N_FOLDS}\n{'─' * 60}")
    X_tr, y_tr = X_train_full[tr_idx], y_train_full[tr_idx]
    X_va, y_va = X_train_full[va_idx], y_train_full[va_idx]

    for arch_name, h5_path, use_xla in [('DNN_transfer', DNN_H5_PATH, True), ('CNN_transfer', CNN_H5_PATH, False)]:
        K.clear_session()
        model = tf.keras.models.load_model(h5_path, compile=False)
        model._name = arch_name

        # Freeze (40 Epochs)
        for layer in model.layers[:-1]: layer.trainable = False
        model.compile(optimizer=Adam(learning_rate=LR_FREEZE), loss="sparse_categorical_crossentropy", metrics=['accuracy'], jit_compile=use_xla)
        
        hist_freeze = model.fit(X_tr, y_tr, batch_size=BATCH_SIZE, epochs=EPOCHS_FREEZE, validation_data=(X_va, y_va), verbose=0)

        # Fine-tune (20 Epochs)
        for layer in model.layers: layer.trainable = True
        model.compile(optimizer=Adam(learning_rate=LR_FINETUNE), loss="sparse_categorical_crossentropy", metrics=['accuracy'], jit_compile=use_xla)

        hist_finetune = model.fit(X_tr, y_tr, batch_size=BATCH_SIZE, epochs=EPOCHS_FINETUNE, validation_data=(X_va, y_va), verbose=0)
        
        # Merge histories
        for k in hist_freeze.history.keys():
            if k in hist_finetune.history:
                hist_finetune.history[k] = hist_freeze.history[k] + hist_finetune.history[k]
            
        histories_transfer[arch_name].append(hist_finetune)

        for set_name, X_eval, y_eval in [('Train', X_tr, y_tr), ('Test', X_test, y_test)]:
            acc, prec, rec, f1 = get_metrics(model, X_eval, y_eval)
            record(arch_name, set_name, fold, acc, prec, rec, f1)
            print(f"    {arch_name} | {set_name} | Fold {fold} → Acc={acc:.4f}  Prec={prec:.4f}  Rec={rec:.4f}  F1={f1:.4f}")
        

# Results DataFrame & Save
columns_req = ['Technique name [DNN/CNN from_scratch or _transfer]', 'Set [Train/Test]', 'Fold number', 'Accuracy', 'Precision', 'Recall', 'F1 score']
df = pd.DataFrame(results_rows, columns=columns_req)
csv_path = os.path.join(BASE_DIR, 'erotima2.csv')
df.to_csv(csv_path, index=False)
print(f"\nResults saved → {csv_path}")

elapsed = time.time() - start_time
print(f"Total execution time: {elapsed / 60:.2f} minutes")


print("\nGenerating Test Accuracy Bar Chart ...")

df_test = df[df['Set [Train/Test]'] == 'Test']
grouped = df_test.groupby('Technique name [DNN/CNN from_scratch or _transfer]')['Accuracy']
means = grouped.mean()
stds = grouped.std()

techniques = means.index.tolist()
x_pos = np.arange(len(techniques))
COLORS = {'DNN_from_scratch': '#4c72b0', 'CNN_from_scratch': '#dd8452', 'DNN_transfer': '#55a868', 'CNN_transfer': '#c44e52'}
bar_colors = [COLORS.get(t, '#333333') for t in techniques]

fig, ax = plt.subplots(figsize=(9, 6))
bars = ax.bar(x_pos, means, yerr=stds, capsize=5, color=bar_colors, alpha=0.85, edgecolor='black')

ax.set_ylabel('Mean Test Accuracy (6 Folds)', fontsize=12)
ax.set_title('Test Accuracy Comparison: From Scratch vs Transfer Learning', fontsize=14, fontweight='bold')
ax.set_xticks(x_pos)
ax.set_xticklabels(techniques, rotation=15, fontsize=11)
ax.set_ylim([0.0, 1.05]) 
ax.grid(axis='y', linestyle='--', alpha=0.7)

for bar in bars:
    yval = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, yval + 0.02, f"{yval:.4f}", ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig('figures/Test_Accuracy_BarChart.png', dpi=150)
plt.show()
plt.close()

print("Test Accuracy Bar Chart saved in 'figures' folder.")

print("\nGenerating comparison plots ...")
COLORS = {'DNN_from_scratch': '#4c72b0', 'CNN_from_scratch': '#dd8452', 'DNN_transfer': '#55a868', 'CNN_transfer': '#c44e52'}

def plot_loss_curves(hist_dict, title_prefix, vline_epoch=None):
    fig, axes = plt.subplots(1, len(hist_dict), figsize=(7 * len(hist_dict), 4))
    if len(hist_dict) == 1: axes = [axes]
    
    for ax, (name, hists) in zip(axes, hist_dict.items()):
        val_losses = np.array([h.history['val_loss'] for h in hists])
        tr_losses  = np.array([h.history['loss']     for h in hists])
        epochs_len = val_losses.shape[1]
        epochs_x = np.arange(1, epochs_len + 1)
        
        ax.plot(epochs_x, tr_losses.mean(0),  color=COLORS[name], lw=1.8, label='Train loss')
        ax.fill_between(epochs_x, tr_losses.mean(0) - tr_losses.std(0), tr_losses.mean(0) + tr_losses.std(0), alpha=0.2, color=COLORS[name])
        ax.plot(epochs_x, val_losses.mean(0), color=COLORS[name], lw=1.8, ls='--', label='Val loss')
        
        if vline_epoch is not None:
            ax.axvline(x=vline_epoch, color='red', linestyle=':', lw=2, label='Unfreeze Layers')
            
        ax.set_title(f'{name}', fontsize=11)
        ax.set_xlabel('Epoch'); ax.set_ylabel('Loss'); ax.legend()
        
    plt.suptitle(f'{title_prefix} – Mean Loss Curves ({N_FOLDS} folds)', fontsize=13)
    plt.tight_layout()
    plt.savefig(f'figures/{title_prefix.replace(" ", "_")}_Loss.png')
    plt.show()

# Plot From Scratch
plot_loss_curves(histories_scratch, 'From Scratch', vline_epoch=None)

# Plot Transfer Learning
plot_loss_curves(histories_transfer, 'Transfer Learning', vline_epoch=EPOCHS_FREEZE)

print("\nAll plots generated and saved in the 'figures' folder.")