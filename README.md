# 🩸 Blood Group Prediction Using Fingerprint Images

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-DeepLearning-orange)
![OpenCV](https://img.shields.io/badge/OpenCV-ImageProcessing-green)
![Flask](https://img.shields.io/badge/Flask-WebApp-lightgrey)
![License](https://img.shields.io/badge/License-MIT-brightgreen)

---

## 📌 Project Overview
This project predicts a person's **blood group using fingerprint images** by applying **Deep Learning (CNN)** and **Computer Vision techniques**.  
A Flask web application is built for users to upload fingerprint images and receive a predicted blood group.

🎯 Output Classes:  
`A+`, `A−`, `B+`, `B−`, `AB+`, `AB−`, `O+`, `O−`

---

## ✅ Features

- CNN model for fingerprint classification  
- Image preprocessing using OpenCV  
- Flask-based web UI for uploading images  
- Real-time blood group prediction  
- Easy to run locally  

---

## 🧠 Tech Stack

| Component | Technology |
|----------|-----------|
| Language | Python |
| DL Framework | TensorFlow / Keras |
| Image Processing | OpenCV |
| Web Framework | Flask |
| Deployment | Localhost / Web server |

---

## 📂 Folder Structure

```bash
Blood-Group-Prediction-Using-Fingerprint/
│
├── apps/
│   ├── static/              # CSS, JS, images
│   ├── templates/           # HTML templates
│   ├── models1/             # Blood group CNN model (.h5)
│   ├── main.py              # Flask app
│   └── utils.py             # Helper functions
│
├── dataset/                 # Fingerprint images dataset
├── requirements.txt
├── README.md
└── .gitignore

```
## 📦 Installation & Setup

### 1️⃣ Clone Repo
```bash
git clone https://github.com/YashaswiRaiM/Blood-Group-Prediction-Using-Fingerprint.git
cd Blood-Group-Prediction-Using-Fingerprint

```
### 2️⃣ Create Virtual Environment
```bash
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate   # Mac/Linux
```

### 3️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

### 4️⃣ Run the Application
```bash
python app.py
```

### Open browser:

http://127.0.0.1:5000

---

## 📊 Model Details

| Parameter | Description |
|----------|------------|
| **Model Type** | CNN (Convolutional Neural Network) |
| **Input** | Fingerprint Image (128x128 or 224x224) |
| **Output Classes** | A+, A−, B+, B−, AB+, AB−, O+, O− |
| **Accuracy** | ~90% on test data *(depends on dataset & preprocessing)* |

---

## 🧩 Future Improvements

- ✅ Improve accuracy using deeper CNN or Transfer Learning (ResNet, VGG16, EfficientNet)
- ✅ Build secure API endpoint for hospital/lab usage
- ✅ Add mobile app support for real-time scanning
- ✅ Deploy to cloud (Render / AWS / HuggingFace Spaces)
- ✅ Enhance dataset with higher-resolution fingerprint samples

---

## 👩‍💻 Author

**Yashaswi Rai M**

Email: *raiyashaswi9@gmail.com*    

---

⭐ *If you found this project useful, please consider giving it a star!*
