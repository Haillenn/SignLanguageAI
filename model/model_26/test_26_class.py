import cv2
import numpy as np
from cvzone.HandTrackingModule import HandDetector
from tensorflow.keras.models import load_model
from PIL import Image, ImageTk
import tkinter as tk
import string

# ======== CẤU HÌNH ========
IMG_SIZE = (400, 400)
offset = 29
CLASSES = list(string.ascii_uppercase)
model = load_model("best_model.h5")

# ======== GUI ========
root = tk.Tk()
root.title("DEMO: Nhận diện ký hiệu A-Z")
root.geometry("900x650")

panel_webcam = tk.Label(root)
panel_webcam.place(x=50, y=20, width=400, height=400)

panel_skeleton = tk.Label(root)
panel_skeleton.place(x=480, y=20, width=400, height=400)

label_pred = tk.Label(root, text="Ký tự dự đoán:", font=("Courier", 24))
label_pred.place(x=250, y=450)

# ======== WEBCAM & DETECTOR ========
cap = cv2.VideoCapture(0)
detector = HandDetector(maxHands=1)
detector2 = HandDetector(maxHands=1)

# ======== HÀM DỰ ĐOÁN ========
def predict_image(img):
    img = img / 255.0
    img = img.reshape(1, *IMG_SIZE, 3)
    probs = model.predict(img)[0]
    idx = np.argmax(probs)
    return CLASSES[idx], probs[idx]

# ======== HÀM CHUẨN HÓA XƯƠNG TAY ========
def normalize_points_to_image(pts, size=(400, 400)):
    pts = np.array(pts, dtype=np.float32)
    min_x = np.min(pts[:, 0])
    max_x = np.max(pts[:, 0])
    min_y = np.min(pts[:, 1])
    max_y = np.max(pts[:, 1])

    width = max_x - min_x
    height = max_y - min_y

    scale = 350 / max(width, height)

    pts[:, 0] = (pts[:, 0] - min_x) * scale
    pts[:, 1] = (pts[:, 1] - min_y) * scale

    offset_x = (size[0] - np.max(pts[:, 0])) / 2
    offset_y = (size[1] - np.max(pts[:, 1])) / 2

    pts[:, 0] += offset_x
    pts[:, 1] += offset_y

    return pts.astype(int)


# ======== VÒNG LẶP WEBCAM ========
def video_loop():
    success, frame = cap.read()
    if not success:
        root.after(1, video_loop)
        return

    frame = cv2.flip(frame, 1)
    hands = detector.findHands(frame, draw=False, flipType=True)

    if hands[0]:
        hand = hands[0]
        x, y, w, h = hand[0]['bbox']
        crop = frame[y - offset:y + h + offset, x - offset:x + w + offset]

        if crop.any():
            hands2 = detector2.findHands(crop, draw=False, flipType=True)
            if hands2[0]:
                hand2 = hands2[0]
                pts = [pt[:2] for pt in hand2[0]['lmList']]

                # Normalize lại vị trí điểm vào ảnh trắng
                norm_pts = normalize_points_to_image(pts)
                white = np.ones((400, 400, 3), dtype=np.uint8) * 255

                # Vẽ các ngón tay
                finger_connections = [
                    (0, 1), (1, 2), (2, 3), (3, 4),  # ngón cái
                    (0, 5), (5, 6), (6, 7), (7, 8),  # ngón trỏ
                    (0, 9), (9, 10), (10, 11), (11, 12),  # ngón giữa
                    (0, 13), (13, 14), (14, 15), (15, 16),  # ngón áp út
                    (0, 17), (17, 18), (18, 19), (19, 20)  # ngón út
                ]

                for pt1, pt2 in finger_connections:
                    cv2.line(white, tuple(norm_pts[pt1]), tuple(norm_pts[pt2]), (0, 255, 0), 2)

                # Đánh dấu các điểm
                for i in range(21):
                    cv2.circle(white, tuple(norm_pts[i]), 2, (0, 0, 255), -1)

                pred_char, conf = predict_image(white)
                label_pred.config(text=f"Ký tự dự đoán: {pred_char} ({conf:.2f})")

                # Hiển thị ảnh khung xương
                imgtk2 = ImageTk.PhotoImage(image=Image.fromarray(cv2.cvtColor(white, cv2.COLOR_BGR2RGB)))
                panel_skeleton.imgtk = imgtk2
                panel_skeleton.config(image=imgtk2)

    # Hiển thị webcam
    imgtk_webcam = ImageTk.PhotoImage(image=Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    panel_webcam.imgtk = imgtk_webcam
    panel_webcam.config(image=imgtk_webcam)

    root.after(1, video_loop)

# ======== ĐÓNG ỨNG DỤNG ========
def on_close():
    cap.release()
    cv2.destroyAllWindows()
    root.destroy()

root.protocol("WM_DELETE_WINDOW", on_close)
video_loop()
root.mainloop()
