import os

train_path = "datasets/slithering-serpents-image-classification-dataset/dataset/dataset/train"

class_names = sorted(
    [folder for folder in os.listdir(train_path)
     if os.path.isdir(os.path.join(train_path, folder))]
)

print("\nTotal Classes:", len(class_names))

print("\nFirst 20 Classes:\n")
for i, name in enumerate(class_names[:20]):
    print(i, "->", name)