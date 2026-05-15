import os
import shutil

# Paths
source_dir = "data/raw/train"

cats_dir = "data/train/cats"
dogs_dir = "data/train/dogs"

# Get all files
files = os.listdir(source_dir)

# Copy images
for file in files:

    source_path = os.path.join(source_dir, file)

    # Cat images
    if file.startswith("cat"):

        destination_path = os.path.join(
            cats_dir,
            file
        )

        shutil.copy(source_path, destination_path)

    # Dog images
    elif file.startswith("dog"):

        destination_path = os.path.join(
            dogs_dir,
            file
        )

        shutil.copy(source_path, destination_path)

print("Dataset organized successfully!")