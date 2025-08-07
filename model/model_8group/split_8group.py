import os
import shutil
import random

SOURCE_DIR = "AtoZ_3.1"
OUTPUT_DIR = "AtoZ_8groups_split"

GROUPS = {
    "Group0": ["A", "E", "M", "N", "S", "T"],
    "Group1": ["B", "D", "F", "I", "K", "R", "U", "V", "W"],
    "Group2": ["C", "O"],
    "Group3": ["G", "H"],
    "Group4": ["L"],
    "Group5": ["P", "Q", "Z"],
    "Group6": ["X"],
    "Group7": ["Y", "J"]
}

# Xoá thư mục cũ
if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)

splits = ["train", "val", "test"]
for split in splits:
    for group in GROUPS:
        os.makedirs(os.path.join(OUTPUT_DIR, split, group), exist_ok=True)

def split_and_copy_images():
    for group, letters in GROUPS.items():
        for letter in letters:
            letter_folder = os.path.join(SOURCE_DIR, letter)
            if not os.path.exists(letter_folder):
                print(f"⚠️ Thư mục {letter_folder} không tồn tại.")
                continue
            image_files = [os.path.join(letter_folder, f) for f in os.listdir(letter_folder) if f.lower().endswith(('.jpg', '.png'))]
            random.shuffle(image_files)
            #chia dữ liệu 70 cho train, 15 cho val, 15 cho test
            total = len(image_files)
            train_split = int(0.7 * total)
            val_split = int(0.85 * total)

            split_map = {
                "train": image_files[:train_split],
                "val": image_files[train_split:val_split],
                "test": image_files[val_split:]
            }

            for split, files in split_map.items():
                for file_path in files:
                    filename = f"{letter}_{os.path.basename(file_path)}"  # tránh trùng tên ảnh
                    target_path = os.path.join(OUTPUT_DIR, split, group, filename)
                    shutil.copy(file_path, target_path)

split_and_copy_images()
print("✅ Đã chia dữ liệu đầy đủ và công bằng theo từng ký tự cho 8 nhóm.")
