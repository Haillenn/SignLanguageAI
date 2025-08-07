# Sign-Language-To-Text-and-Speech-Conversion

## 🧠 Abstract

Sign language is one of the oldest and most natural forms of communication. This project introduces a real-time American Sign Language (ASL) recognition system using **Convolutional Neural Networks (CNN)**. The system captures hand gestures via webcam, processes them, and outputs the corresponding text and speech.

---

## 📌 Introduction

Deaf and mute individuals rely heavily on sign language to communicate. However, not everyone understands sign language, creating a communication barrier. This project aims to bridge that gap by converting ASL hand gestures into readable text and audible speech.

The model focuses on **fingerspelling-based gestures** (A-Z), forming words by recognizing one character at a time.

---

## 🎯 Objective

To create a computer vision model using CNN that:
- Detects hand gestures from live webcam input.
- Classifies the gestures into ASL alphabets.
- Converts the classification output into **text** and **speech**.

---

## 🔭 Scope

- Assists communication between people with hearing/speech disabilities and those unfamiliar with sign language.
- Supports real-time recognition.
- Outputs both **text** and **audio**, making it user-friendly and accessible.

---

## 🧩 Modules Overview

### 1. Data Acquisition
- Vision-based input using **webcam**.
- Hand detection and tracking using **MediaPipe**.
- Landmarks are drawn on blank images to overcome issues like lighting and complex backgrounds.

### 2. Data Preprocessing & Feature Extraction
- Image conversion to grayscale, blurring, thresholding using **OpenCV**.
- Conversion of raw images into landmark-skeleton representations for robust training.

### 3. Gesture Classification
- CNN model trained on skeleton images of hand gestures.
- Original 26 classes grouped into 8 similar classes to improve accuracy.
- Mathematical rules applied post-classification to refine character recognition.
- Achieved **97–99% accuracy** depending on environmental conditions.

### 4. Text-to-Speech (TTS)
- Converted text is vocalized using **pyttsx3** Python library to simulate human dialogue.

---

## 🧪 Technologies Used

- **Language**: Python 3.9
- **Libraries**: OpenCV, NumPy, Keras, TensorFlow, MediaPipe, pyttsx3
- **IDE**: PyCharm
- **Platform**: Windows 8 or above

---

## 💻 Hardware Requirements

- Webcam (for live gesture capture)

---

## 🧰 Software Requirements

- Python 3.9
- pip packages: `opencv-python`, `numpy`, `tensorflow`, `keras`, `mediapipe`, `pyttsx3`

Install dependencies:

```bash
pip install opencv-python numpy tensorflow keras mediapipe pyttsx3
