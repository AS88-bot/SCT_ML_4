Hand Gesture Recognition using MobileNetV2
This project implements a hand gesture recognition system using the LeapGestRecog dataset and MobileNetV2. It includes scripts for training the model and running real-time gesture detection via a webcam.

📂 Project Structure
.
├── train.py         # Script for training MobileNetV2 on LeapGestRecog dataset
├── realtime.py      # Real-time gesture recognition using webcam
├── mobilenetv2_model.h5  # Trained model file (not uploaded due to size)
└── requirements.txt # Python dependencies
🚀 Features
Transfer Learning with MobileNetV2 for fast and efficient training

Real-Time Prediction using OpenCV and trained model

Supports multiple gesture classes from the LeapGestRecog dataset

📦 Installation
1. Clone the repository:
   git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name

2. Install dependencies:
   pip install -r requirements.txt
3. Download the LeapGestRecog dataset from Kaggle and place it in the project folder (not included in repo due to size).
   https://www.kaggle.com/datasets/gti-upm/leapgestrecog
4. 🏋️‍♂️ Training the Model
   python train.py
This will create mobilenetv2_model.h5 in your working directory.
Make sure mobilenetv2_model.h5 is present in the same folder.

📌 Notes
The model file (mobilenetv2_model.h5) is not uploaded due to GitHub size limits.

To test real-time prediction, train the model locally or download from a shared link if provided.

📜 License
This project is open-source and available under the MIT License.
