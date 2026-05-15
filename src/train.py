import os
import cv2
import pickle
import numpy as np

from skimage.feature import hog

from sklearn.svm import SVC

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from sklearn.model_selection import train_test_split

# Dataset Paths
cats_path = "data/train/cats"

dogs_path = "data/train/dogs"

# Dataset Lists
X = []

y = []

# Process Cat Images
cat_files = os.listdir(cats_path)[:1500]

for file in cat_files:

    img_path = os.path.join(cats_path, file)

    img = cv2.imread(img_path)

    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    img = cv2.resize(img, (128, 128))

    hog_features = hog(
        img,
        pixels_per_cell=(8,8),
        cells_per_block=(2,2)
    )

    X.append(hog_features)

    y.append(0)

# Process Dog Images
dog_files = os.listdir(dogs_path)[:1500]

for file in dog_files:

    img_path = os.path.join(dogs_path, file)

    img = cv2.imread(img_path)

    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    img = cv2.resize(img, (128, 128))

    hog_features = hog(
        img,
        pixels_per_cell=(8,8),
        cells_per_block=(2,2)
    )

    X.append(hog_features)

    y.append(1)

# Convert to Arrays
X = np.array(X)

y = np.array(y)

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train Model
model = SVC(
    kernel="rbf",
    C=1,
    gamma=0.01,
    probability=True
)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

print(classification_report(
    y_test,
    y_pred,
    target_names=["Cat", "Dog"]
))

cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix:")

print(cm)

# Save Model
with open("models/svm_model.pkl", "wb") as file:

    pickle.dump(model, file)

print("Model saved successfully!")