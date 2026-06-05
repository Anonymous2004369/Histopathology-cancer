import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

print("TensorFlow:", tf.__version__)

# ── Paths ──────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR   = os.path.join(BASE_DIR, "dataset", "train")
LABELS_CSV  = os.path.join(BASE_DIR, "dataset", "train_labels.csv")
FIGURES_DIR = os.path.join(BASE_DIR, "figures")
MODELS_DIR  = os.path.join(BASE_DIR, "models")

os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(MODELS_DIR,  exist_ok=True)

# ── Load labels ────────────────────────────────────
df = pd.read_csv(LABELS_CSV)
df['id'] = df['id'] + '.tif'
print("Total images:", len(df))
print(df['label'].value_counts())

# Use a subset of 40,000 images (balanced)
df_pos = df[df['label'] == 1].sample(20000, random_state=42)
df_neg = df[df['label'] == 0].sample(20000, random_state=42)
df = pd.concat([df_pos, df_neg]).sample(frac=1, random_state=42).reset_index(drop=True)
df['label'] = df['label'].astype(str)
print("Subset size:", len(df))

# ── Class distribution chart ───────────────────────
counts = df['label'].value_counts()
plt.figure(figsize=(6, 4))
plt.bar(['Non-Cancerous (0)', 'Cancerous (1)'], counts.values,
        color=['#2980b9', '#e74c3c'], edgecolor='black', linewidth=0.8)
plt.title('Class Distribution')
plt.ylabel('Number of Images')
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'class_distribution.png'), dpi=150)


# ── Train/val/test split ───────────────────────────
train_df, test_df   = train_test_split(df, test_size=0.15, random_state=42, stratify=df['label'])
train_df, val_df    = train_test_split(train_df, test_size=0.15, random_state=42, stratify=train_df['label'])

print("Train:", len(train_df), "| Val:", len(val_df), "| Test:", len(test_df))

# ── Data generators ────────────────────────────────
IMG_SIZE   = (96, 96)
BATCH_SIZE = 32

train_gen = ImageDataGenerator(
    rescale=1./255,
    horizontal_flip=True,
    vertical_flip=True,
    rotation_range=20,
    zoom_range=0.1
)
val_test_gen = ImageDataGenerator(rescale=1./255)

train_generator = train_gen.flow_from_dataframe(
    train_df, directory=TRAIN_DIR, x_col='id', y_col='label',
    target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='binary'
)
val_generator = val_test_gen.flow_from_dataframe(
    val_df, directory=TRAIN_DIR, x_col='id', y_col='label',
    target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='binary', shuffle=False
)
test_generator = val_test_gen.flow_from_dataframe(
    test_df, directory=TRAIN_DIR, x_col='id', y_col='label',
    target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='binary', shuffle=False
)

# ── Sample images ──────────────────────────────────
from tensorflow.keras.preprocessing import image as keras_image

fig, axes = plt.subplots(2, 6, figsize=(18, 6))
fig.suptitle('Sample Images — Cancerous vs Non-Cancerous')

cancerous     = train_df[train_df['label'] == '1']['id'].values[:6]
non_cancerous = train_df[train_df['label'] == '0']['id'].values[:6]

for i in range(6):
    img = keras_image.load_img(os.path.join(TRAIN_DIR, cancerous[i]), target_size=IMG_SIZE)
    axes[0][i].imshow(img)
    axes[0][i].axis('off')
    if i == 0: axes[0][i].set_title('Cancerous', fontsize=9)

    img = keras_image.load_img(os.path.join(TRAIN_DIR, non_cancerous[i]), target_size=IMG_SIZE)
    axes[1][i].imshow(img)
    axes[1][i].axis('off')
    if i == 0: axes[1][i].set_title('Non-Cancerous', fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'sample_images.png'), dpi=150)


# ── Build custom CNN ───────────────────────────────
def build_cnn():
    model = models.Sequential([
        layers.Conv2D(32, (3,3), activation='relu', padding='same', input_shape=(96, 96, 3)),
        layers.MaxPooling2D(2, 2),

        layers.Conv2D(64, (3,3), activation='relu', padding='same'),
        layers.MaxPooling2D(2, 2),

        layers.Conv2D(128, (3,3), activation='relu', padding='same'),
        layers.MaxPooling2D(2, 2),

        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

cnn_model = build_cnn()
cnn_model.summary()

# ── Train custom CNN ───────────────────────────────
early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
checkpoint = ModelCheckpoint(os.path.join(MODELS_DIR, 'best_cnn.keras'),
                             monitor='val_accuracy', save_best_only=True)

print("\nTraining Custom CNN...")
cnn_history = cnn_model.fit(
    train_generator, epochs=20,
    validation_data=val_generator,
    callbacks=[early_stop, checkpoint],
    verbose=1
)

# ── Plot training curves ───────────────────────────
def plot_history(history, model_name):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f'{model_name} - Training Curves')

    axes[0].plot(history.history['accuracy'],     label='Train', color='#27ae60', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Val',   color='#e74c3c', linewidth=2)
    axes[0].set_title('Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history.history['loss'],     label='Train', color='#27ae60', linewidth=2)
    axes[1].plot(history.history['val_loss'], label='Val',   color='#e74c3c', linewidth=2)
    axes[1].set_title('Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, f"{model_name.replace(' ', '_')}_curves.png"), dpi=150)
    

plot_history(cnn_history, 'Custom CNN')

# ── Evaluate model ─────────────────────────────────
def evaluate_model(model, test_gen, model_name):
    test_gen.reset()
    y_pred = (model.predict(test_gen, verbose=1) > 0.5).astype(int).flatten()
    y_true = test_gen.classes

    test_loss, test_acc = model.evaluate(test_gen, verbose=0)
    print(f'\n{model_name} — Accuracy: {test_acc*100:.2f}% | Loss: {test_loss:.4f}')
    print('\nClassification Report:')
    print(classification_report(y_true, y_pred, target_names=['Non-Cancerous', 'Cancerous']))

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Non-Cancerous', 'Cancerous'],
                yticklabels=['Non-Cancerous', 'Cancerous'])
    plt.title(f'Confusion Matrix - {model_name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, f"confusion_matrix_{model_name.replace(' ', '_')}.png"), dpi=150)
    

    return test_acc, test_loss

cnn_acc, cnn_loss = evaluate_model(cnn_model, test_generator, 'Custom CNN')

# ── Build MobileNetV2 ──────────────────────────────
base_model = MobileNetV2(input_shape=(96, 96, 3), include_top=False, weights='imagenet')
base_model.trainable = False

mobilenet_model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(1, activation='sigmoid')
])
mobilenet_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
mobilenet_model.summary()

# ── Train MobileNetV2 ──────────────────────────────
early_stop2 = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
checkpoint2 = ModelCheckpoint(os.path.join(MODELS_DIR, 'best_mobilenet.keras'),
                              monitor='val_accuracy', save_best_only=True)

print("\nTraining MobileNetV2...")
mobilenet_history = mobilenet_model.fit(
    train_generator, epochs=20,
    validation_data=val_generator,
    callbacks=[early_stop2, checkpoint2],
    verbose=1
)

# Fine-tuning
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

mobilenet_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("\nFine-tuning MobileNetV2...")
mobilenet_model.fit(
    train_generator, epochs=10,
    validation_data=val_generator,
    callbacks=[EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)],
    verbose=1
)

plot_history(mobilenet_history, 'MobileNetV2')

test_generator.reset()
mobilenet_acc, mobilenet_loss = evaluate_model(mobilenet_model, test_generator, 'MobileNetV2')

# ── Model comparison ───────────────────────────────
print('\nModel Comparison:')
df_results = pd.DataFrame({
    'Model'            : ['Custom CNN', 'MobileNetV2'],
    'Test Accuracy (%)': [round(cnn_acc*100, 2), round(mobilenet_acc*100, 2)],
    'Test Loss'        : [round(cnn_loss, 4),    round(mobilenet_loss, 4)]
})
print(df_results.to_string(index=False))

fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(['Custom CNN', 'MobileNetV2'],
              [cnn_acc*100, mobilenet_acc*100],
              color=['#3498db', '#e74c3c'], width=0.4, edgecolor='black')
ax.set_ylim(0, 110)
ax.set_title('Model Accuracy Comparison')
ax.set_ylabel('Test Accuracy (%)')
for bar, acc in zip(bars, [cnn_acc*100, mobilenet_acc*100]):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            f'{acc:.2f}%', ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'model_comparison.png'), dpi=150)


# ── Save models ────────────────────────────────────
cnn_model.save(os.path.join(MODELS_DIR, 'cnn_histopathology.keras'))
mobilenet_model.save(os.path.join(MODELS_DIR, 'mobilenet_histopathology.keras'))
print('\nDone! All figures saved to /figures and models saved to /models')
