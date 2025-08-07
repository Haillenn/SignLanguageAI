import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import classification_report, confusion_matrix

# ==== CONFIG ====
IMG_SIZE = (400, 400)
BATCH_SIZE = 16
EPOCHS = 50
NUM_CLASSES = 8
DATA_DIR = "AtoZ_8groups_split"
MODEL_SAVE_PATH = "test_8_group_2.h5"
PLOT_SAVE_PATH = "train_val_test_accuracy_loss.png"

# ==== MODEL ====
model = Sequential([
    # lớp tích chập 2D, dùng để trích xuất đặc trưng không gian từ ảnh
    # 32 số lượng filter, kích thước bộ lọc (3,3)
    Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
    MaxPooling2D(2, 2),
    Conv2D(32, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Conv2D(16, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Conv2D(16, (3, 3), activation='relu'),
    # lấy max pooling trong vùng (2,2)
    MaxPooling2D(2, 2),
    #chuyển feature map 3D thành vector 1D
    Flatten(),
    # 128 neural xử lý dữ liệu flatten
    Dense(128, activation='relu'),
    #chống over fitting ngẫy nhiên vô hiệu hóa 30% neural ở tầng trước
    Dropout(0.3),
    Dense(96, activation='relu'),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dense(NUM_CLASSES, activation='softmax')
])

model.compile(optimizer=Adam(), loss='categorical_crossentropy', metrics=['accuracy'])

# ==== DATA ====
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=10,
    zoom_range=0.1,
    width_shift_range=0.1,
    height_shift_range=0.1
)
val_test_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    os.path.join(DATA_DIR, "train"),
    target_size=IMG_SIZE,
    class_mode="categorical",
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_gen = val_test_datagen.flow_from_directory(
    os.path.join(DATA_DIR, "val"),
    target_size=IMG_SIZE,
    class_mode="categorical",
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_gen = val_test_datagen.flow_from_directory(
    os.path.join(DATA_DIR, "test"),
    target_size=IMG_SIZE,
    class_mode="categorical",
    batch_size=BATCH_SIZE,
    shuffle=False
)

# ==== CALLBACKS ====
reduce_lr = ReduceLROnPlateau(monitor='val_loss', patience=3, factor=0.5)
checkpoint = ModelCheckpoint(MODEL_SAVE_PATH, monitor='val_accuracy', save_best_only=True)

# ==== REAL-TIME TRAINING WITH TEST MONITORING ====
train_acc_history = []
val_acc_history = []
test_acc_history = []

train_loss_history = []
val_loss_history = []
test_loss_history = []

for epoch in range(EPOCHS):
    print(f"\n📚 Epoch {epoch+1}/{EPOCHS}")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=1,
        callbacks=[reduce_lr, checkpoint],
        verbose=1
    )

    # Lưu lại Train/Val acc & loss
    train_acc_history.append(history.history["accuracy"][0])
    train_loss_history.append(history.history["loss"][0])
    val_acc_history.append(history.history["val_accuracy"][0])
    val_loss_history.append(history.history["val_loss"][0])

    # Đánh giá test real-time
    test_loss, test_acc = model.evaluate(test_gen, verbose=0)
    test_acc_history.append(test_acc)
    test_loss_history.append(test_loss)
    print(f"🎯 Test Accuracy: {test_acc*100:.2f}% | Test Loss: {test_loss:.4f}")

# ==== DỰ ĐOÁN ====
y_pred_probs = model.predict(test_gen)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = test_gen.classes
class_labels = list(test_gen.class_indices.keys())

print("\n📄 Classification Report:\n")
print(classification_report(y_true, y_pred, target_names=class_labels))

# ==== VẼ BIỂU ĐỒ ACCURACY / LOSS ====
plt.figure(figsize=(12, 5))

# Accuracy plot
plt.subplot(1, 2, 1)
plt.plot(train_acc_history, label="Train Acc", color='blue')
plt.plot(val_acc_history, label="Val Acc", color='green')
plt.plot(test_acc_history, label="Test Acc", color='red', linestyle='--')
plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

# Loss plot
plt.subplot(1, 2, 2)
plt.plot(train_loss_history, label="Train Loss", color='blue')
plt.plot(val_loss_history, label="Val Loss", color='green')
plt.plot(test_loss_history, label="Test Loss", color='red', linestyle='--')
plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.savefig(PLOT_SAVE_PATH)
plt.close()
import pandas as pd

history_df = pd.DataFrame({
    "epoch": np.arange(1, EPOCHS + 1),
    "train_accuracy": train_acc_history,
    "val_accuracy": val_acc_history,
    "test_accuracy": test_acc_history,
    "train_loss": train_loss_history,
    "val_loss": val_loss_history,
    "test_loss": test_loss_history,
})
history_df.to_csv("training_history.csv", index=False)
