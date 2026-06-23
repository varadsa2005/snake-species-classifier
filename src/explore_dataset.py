import os

train_path = "datasets/slithering-serpents-image-classification-dataset/dataset/dataset/train"

classes = os.listdir(train_path)

for snake in sorted(classes):
    print(snake)