import os

def count_images(folder_path):
    files = os.listdir(folder_path)
    return len(files)

train_path = "datasets/slithering-serpents-image-classification-dataset/dataset/dataset/train"

target_species = [
    "Indian cobra",
    "King cobra",
    "Banded Krait",
    "Black rat snake",
    "Ball python",
    "Red sand boa"
]

for snake in target_species:
    folder = os.path.join(train_path, snake)
    total_images = count_images(folder)
    print(snake, "->", total_images)