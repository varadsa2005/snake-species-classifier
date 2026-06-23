import cv2

image_path = "datasets/slithering-serpents-image-classification-dataset/dataset/dataset/train/Indian cobra/Indian cobra__672.jpeg"

image = cv2.imread(image_path)

print("Original Shape:", image.shape)

resized = cv2.resize(image, (224, 224))

print("Resized Shape:", resized.shape)

normalized = resized / 255.0

print(normalized[0][0])