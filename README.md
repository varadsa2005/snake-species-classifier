# 🐍 AI Snake Species & Safety Assistant

An AI-powered web application that identifies snake species from images and provides safety information including venomous status, danger level, habitat details, and first-aid guidance.

---

## 🚀 Features

- Classifies **80 Snake Species**
- Built using **MobileNetV2 Transfer Learning**
- Real-time image upload and prediction
- Confidence score with progress bar
- Top-5 prediction results
- Venomous / Non-Venomous identification
- Danger level assessment
- Habitat information
- First-aid guidance
- Medical safety disclaimer
- Interactive Streamlit web interface

---

## 📊 Dataset

- Snake Species Image Dataset
- 80 Classes
- 53,823+ Training Images

---

## 🧠 Model Details

### MobileNetV2 Transfer Learning

- Input Size: 224 × 224 × 3
- Framework: TensorFlow / Keras
- Fine-Tuned on Snake Species Dataset

### Performance

| Metric | Value |
|----------|----------|
| Validation Accuracy | 68.6% |
| Test Accuracy | 61.0% |

---

## 🖼️ Application Screenshots

### Home Page

![Home Page](assets/home_page.png)

### Prediction Example

![Prediction Page](assets/prediction_page.png)

---

## 🛠️ Tech Stack

- Python
- TensorFlow
- Keras
- MobileNetV2
- NumPy
- Pandas
- Pillow
- Streamlit

---

## 📂 Project Structure

```text
Snake-Identifier
│
├── assets
│   ├── home_page.png
│   └── prediction_page.png
│
├── datasets
├── models
├── src
│   ├── app.py
│   ├── mobilenet_train.py
│   ├── mobilenet_finetune.py
│   └── predict.py
│
├── requirements.txt
└── README.md
```

## ▶️ Run Locally

```bash
git clone https://github.com/varadsa2005/snake-species-classifier.git

cd snake-species-classifier

pip install -r requirements.txt

streamlit run src/app.py
```

---

## 👨‍💻 Author

**Varad Arsude**

AI & Data Science  
IIIT Raichur

---