import os
import random
import shutil

# Paths
base_dir = "ToothNumber_TaskDataset"
images_dir = os.path.join(base_dir, "images")
labels_dir = os.path.join(base_dir, "labels")

# Split ratios
train_ratio = 0.8
val_ratio = 0.1
test_ratio = 0.1

# Just a check
assert train_ratio + val_ratio + test_ratio == 1.0

# Create subdirectories
for split in ["train", "val", "test"]:
    os.makedirs(os.path.join(images_dir, split), exist_ok=True)
    os.makedirs(os.path.join(labels_dir, split), exist_ok=True)

image_files = [f for f in os.listdir(images_dir) if f.endswith(('.jpg',))]
random.shuffle(image_files)

# Split
n_total = len(image_files)
n_train = int(train_ratio * n_total)
n_val = int(val_ratio * n_total)

train_files = image_files[:n_train]
val_files = image_files[n_train:n_train+n_val]
test_files = image_files[n_train+n_val:]


def move_files(files, split):
    for img_file in files:
        
        src_img = os.path.join(images_dir, img_file)
        dst_img = os.path.join(images_dir, split, img_file)
        shutil.move(src_img, dst_img)

        
        label_file = os.path.splitext(img_file)[0] + ".txt"
        src_label = os.path.join(labels_dir, label_file)
        dst_label = os.path.join(labels_dir, split, label_file)
        if os.path.exists(src_label):
            shutil.move(src_label, dst_label)

# Move files
move_files(train_files, "train")
move_files(val_files, "val")
move_files(test_files, "test")

print(f"Split complete: {len(train_files)} train, {len(val_files)} val, {len(test_files)} test")