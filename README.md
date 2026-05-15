# 🐱🐶 Dogs vs Cats Image Classification using SVM

This project implements a classical machine learning pipeline to classify images of cats and dogs using:

- HOG (Histogram of Oriented Gradients)
- Support Vector Machine (SVM)
- Streamlit for deployment

The model predicts whether an uploaded image contains a cat or a dog and also displays prediction confidence scores.

---

# 📌 Project Workflow

## 1. Data Preparation

The Kaggle Dogs vs Cats dataset was organized into:

```plaintext
data/train/cats
data/train/dogs
```

using a preprocessing script.

---

## 2. Image Preprocessing

The following preprocessing steps were applied:

- Convert images to grayscale
- Resize images to `128 × 128`
- Extract HOG features

Example:

```python
img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

img = cv2.resize(img, (128, 128))

features = hog(
    img,
    pixels_per_cell=(8,8),
    cells_per_block=(2,2)
)
```

---

## 3. Model Training

A Support Vector Machine with an RBF kernel was used.

Final model:

```python
SVC(
    kernel="rbf",
    C=1,
    gamma=0.01,
    probability=True
)
```

GridSearchCV and cross-validation were used for hyperparameter tuning.

---

# 📊 Model Performance

| Approach | Accuracy |
|---|---|
| Raw Pixels + Linear SVM | ~57% |
| HOG + Linear SVM | ~66% |
| HOG + RBF SVM | ~72% |

---

# 🌐 Streamlit App

The project includes a Streamlit web app where users can:

- Upload cat or dog images
- View predictions
- See confidence scores

Run the app using:

```bash
streamlit run app.py
```

---

# 🛠️ Technologies Used

- Python
- OpenCV
- NumPy
- Scikit-learn
- Scikit-image
- Streamlit
- Matplotlib
- Pillow

---

# 📂 Project Structure

```plaintext
Task3_CatDogSVM/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│
├── models/
│   └── svm_model.pkl
│
├── notebooks/
│   └── eda.ipynb
│
└── src/
    ├── prepare_data.py
    └── train.py
```

---

# 🚀 How to Run

## Install Dependencies

```bash
pip install -r requirements.txt
```

## Train Model

```bash
python src/train.py
```

## Launch App

```bash
streamlit run app.py
```

---

# 📖 Learning Outcomes

This project helped in understanding:

- Image preprocessing
- HOG feature extraction
- Classical image classification
- SVM tuning
- Streamlit deployment