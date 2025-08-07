from flask import Flask, render_template, request, jsonify
import base64
import cv2
import numpy as np
from sign_predictor import SignPredictor

app = Flask(__name__)
predictor = SignPredictor()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    image_data = data['image'].split(',')[1]
    image_bytes = base64.b64decode(image_data)
    np_arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    result = predictor.process_frame(img)
    return jsonify(result)

@app.route('/reset', methods=['POST'])
def reset_predictor():
    global predictor
    predictor.str = ""
    predictor.word = ""
    predictor.prev_char = ""
    predictor.count = -1
    predictor.ten_prev_char = [" "] * 10
    return jsonify({"status": "cleared"})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
