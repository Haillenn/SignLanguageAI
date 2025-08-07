# train_model.py

import matplotlib.pyplot as plt
import pickle
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from tensorflow.keras.callbacks import Callback

class TestMetricsCallback(Callback):
    def __init__(self, test_generator):
        super().__init__()
        self.test_generator = test_generator
        self.test_acc = []
        self.test_loss = []

    def on_epoch_end(self, epoch, logs=None):
        loss, acc = self.model.evaluate(self.test_generator, verbose=0)
        self.test_acc.append(acc)
        self.test_loss.append(loss)
        print(f"Epoch {epoch + 1}: Test acc = {acc:.4f}, Test loss = {loss:.4f}")

# ======= CÀI ĐẶT =======
IMG_SIZE = (400, 400)
BATCH_SIZE = 16
EPOCHS = 50
DATA_DIR = 'AtoZ_3.1_split_clean'  # Thư mục đã được tách train/val/test

# ======= LOAD DỮ LIỆU =======
train_generator = ImageDataGenerator(rescale=1./255).flow_from_directory(
    f"{DATA_DIR}/train",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

val_generator = ImageDataGenerator(rescale=1./255).flow_from_directory(
    f"{DATA_DIR}/val",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

test_generator = ImageDataGenerator(rescale=1./255).flow_from_directory(
    f"{DATA_DIR}/test",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

# ======= CALLBACKS =======
early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=7,
    restore_best_weights=True,
    verbose=1
)

model_checkpoint = ModelCheckpoint(
    'best_model.h5',
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.2,
    patience=3,
    min_lr=1e-6,
    verbose=1
)

test_callback = TestMetricsCallback(test_generator)
callbacks = [early_stopping, model_checkpoint, reduce_lr, test_callback]


# ======= XÂY DỰNG MÔ HÌNH =======
model = Sequential()
model.add(Conv2D(32, (3,3), activation='relu', input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)))
model.add(MaxPooling2D(pool_size=(2,2)))

model.add(Conv2D(32, (3,3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2,2)))

model.add(Conv2D(16, (3,3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2,2)))

model.add(Conv2D(16, (3,3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2,2)))

model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dropout(0.5))

model.add(Dense(96, activation='relu'))
model.add(Dropout(0.5))

model.add(Dense(64, activation='relu'))
model.add(Dense(train_generator.num_classes, activation='softmax'))

model.compile(optimizer=Adam(), loss='categorical_crossentropy', metrics=['accuracy'])

# ======= TRAINING =======
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS,
    callbacks=callbacks
)

# ======= EVALUATE MODEL =======
print("\nEvaluating model on test set:")
test_loss, test_acc = model.evaluate(test_generator)
print(f"Test accuracy: {test_acc:.4f}")
print(f"Test loss: {test_loss:.4f}")

# Lấy dự đoán cho test set
y_pred = model.predict(test_generator)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = test_generator.classes

# Tính toán và in classification report
print("\nClassification Report:")
print(classification_report(y_true, y_pred_classes, target_names=test_generator.class_indices.keys()))

# Vẽ confusion matrix
plt.figure(figsize=(10,8))
cm = confusion_matrix(y_true, y_pred_classes)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.savefig("confusion_matrix.png", dpi=300)
plt.close()

# Lưu thêm các metrics
metrics = {
    'test_accuracy': test_acc,
    'test_loss': test_loss,
    'confusion_matrix': cm,
    'classification_report': classification_report(y_true, y_pred_classes, target_names=test_generator.class_indices.keys(), output_dict=True)
}

with open('../test_metrics.pkl', 'wb') as f:
    pickle.dump(metrics, f)

# ======= VẼ BIỂU ĐỒ TRAINING VÀ TEST =======
plt.figure(figsize=(12,5))

# Accuracy
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], 'b-', label='Train Acc', linewidth=2)
plt.plot(history.history['val_accuracy'], 'g-', label='Val Acc', linewidth=2)
plt.plot(test_callback.test_acc, 'r--', label='Test Acc', linewidth=2)
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()

# Loss
plt.subplot(1,2,2)
plt.plot(history.history['loss'], 'b-', label='Train Loss', linewidth=2)
plt.plot(history.history['val_loss'], 'g-', label='Val Loss', linewidth=2)
plt.plot(test_callback.test_loss, 'r--', label='Test Loss', linewidth=2)
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()

plt.tight_layout()
plt.savefig("training_and_test_curves.png", dpi=300)
plt.close()

