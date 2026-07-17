
import os

print("Current Folder:", os.getcwd())
print("Dataset exists:", os.path.exists("Dataset"))
print("with_mask exists:", os.path.exists("Dataset/with_mask"))
print("without_mask exists:", os.path.exists("Dataset/without_mask"))
print("with_mask files:", os.listdir("Dataset/with_mask"))
import cv2
import numpy as np
import matplotlib.pyplot as plt
import cv2
import numpy as np

data = []
labels = []


import os

base_path = os.path.dirname(os.path.abspath(__file__))

with_mask_path = os.path.join(base_path, "Dataset", "with_mask")
without_mask_path = os.path.join(base_path, "Dataset", "without_mask")

for img in os.listdir(with_mask_path):
    img_path = os.path.join(with_mask_path, img)

    print(img_path)

    image = cv2.imread(img_path)

    if image is None:
        print("Image not found:", img_path)
        continue

    image = cv2.resize(image, (100, 100))

    data.append(image)
    labels.append(1)
    
# Without Mask Images
without_mask_path = "Dataset/without_mask"

for img in os.listdir(without_mask_path):
    img_path = os.path.join(without_mask_path, img)

    print(img_path)
    image = cv2.imread(img_path)
    print(image)

    if image is None:
        print("Image not found:", img_path)
        continue

    image = cv2.resize(image, (100, 100))

    data.append(image)
    labels.append(0)


# Convert to NumPy Array
data = np.array(data)
labels = np.array(labels)

print("Images Loaded Successfully!")
print("Total Images:", len(data))
print("Labels:", labels.shape)

from sklearn.model_selection import train_test_split

# Normalize Images
data = data / 255.0

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    data,
    labels,
    test_size=0.2,
    random_state=42
)

print("Training Images:", len(X_train))
print("Testing Images:", len(X_test))

from sklearn.linear_model import LogisticRegression

# Images ko 1D array me convert karo
X_train = X_train.reshape(len(X_train), -1)
X_test = X_test.reshape(len(X_test), -1)

# Model
model = LogisticRegression(max_iter=1000)

# Train
model.fit(X_train, y_train)

print("Model Trained Successfully!")

from sklearn.metrics import accuracy_score, classification_report

# Prediction
y_pred = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Report
print(classification_report(y_test, y_pred))

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                              display_labels=["Without Mask", "With Mask"])

disp.plot(cmap="Blues")

plt.title("Mask Detection Confusion Matrix")

plt.savefig("IMAGES/confusion_matrix.png", dpi=300, bbox_inches="tight")

plt.show()

from sklearn.metrics import accuracy_score

print("Accuracy:", accuracy_score(y_test, y_pred))

