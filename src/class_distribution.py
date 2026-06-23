import os

train_path = "datasets/slithering-serpents-image-classification-dataset/dataset/dataset/train"

classes = os.listdir(train_path)

image_counts = []

for snake in classes:
    count = len(
        os.listdir(
            os.path.join(train_path, snake)
        )
    )

    image_counts.append(count)

print("Total classes:", len(classes))
print("Max images:", max(image_counts))
print("Min images:", min(image_counts))
print("Average images:", sum(image_counts) / len(image_counts))

import matplotlib.pyplot as plt

plt.hist(image_counts)

plt.title("Distribution of Images per Snake Species")

plt.show()