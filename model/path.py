import os
import shutil
import random
import hashlib

# === Cấu hình ===
SOURCE_DIR = '../AtoZ_3.1'
TARGET_DIR = 'model_26/AtoZ_3.1_split_clean'
train_ratio = 0.7
val_ratio = 0.15
test_ratio = 0.15
SEED = 42
random.seed(SEED)

# === Hàm tính hash nội dung ảnh ===
def file_hash(filepath):
    with open(filepath, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()

# === Tạo thư mục đích ===
for split in ['train', 'val', 'test']:
    for label in os.listdir(SOURCE_DIR):
        os.makedirs(os.path.join(TARGET_DIR, split, label), exist_ok=True)

# === Chia ảnh từng lớp ===
for label in os.listdir(SOURCE_DIR):
    label_path = os.path.join(SOURCE_DIR, label)
    if not os.path.isdir(label_path):
        continue

    images = [img for img in os.listdir(label_path) if img.lower().endswith(('.jpg', '.png', '.jpeg'))]
    full_paths = [os.path.join(label_path, img) for img in images]

    # Shuffle và tính hash
    random.shuffle(full_paths)
    unique_images = []
    seen_hashes = set()

    for path in full_paths:
        h = file_hash(path)
        if h not in seen_hashes:
            seen_hashes.add(h)
            unique_images.append(path)

    # Chia dữ liệu
    n_total = len(unique_images)
    n_train = int(train_ratio * n_total)
    n_val = int(val_ratio * n_total)

    train_imgs = unique_images[:n_train]
    val_imgs = unique_images[n_train:n_train + n_val]
    test_imgs = unique_images[n_train + n_val:]

    def copy_images(img_list, split_name):
        for path in img_list:
            filename = os.path.basename(path)
            dest = os.path.join(TARGET_DIR, split_name, label, filename)
            shutil.copy(path, dest)

    copy_images(train_imgs, 'train')
    copy_images(val_imgs, 'val')
    copy_images(test_imgs, 'test')

    print(f"✅ {label}: {len(train_imgs)} train | {len(val_imgs)} val | {len(test_imgs)} test (unique: {n_total})")

print("\n🎉 Hoàn tất chia dữ liệu sạch (không trùng nội dung giữa train/val/test).")
