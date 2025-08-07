import cv2
from cvzone.HandTrackingModule import HandDetector
import numpy as np
import os as oss
import traceback

# --- Setup ---
capture = cv2.VideoCapture(0)
hd = HandDetector(maxHands=1)
hd2 = HandDetector(maxHands=1)

c_dir = 'Delete'
base_path = "/"
data_path = oss.path.join(base_path, "AtoZ_3.1")
letter_path = oss.path.join(data_path, c_dir)
oss.makedirs(letter_path, exist_ok=True)
count = len(oss.listdir(letter_path))

offset = 15
step = 1
flag = False
suv = 0

white = np.ones((400, 400), np.uint8) * 255
white_path = oss.path.join(base_path, "white.jpg")
cv2.imwrite(white_path, white)

# --- Main Loop ---
while True:
    try:
        success, frame = capture.read()
        if not success:
            continue

        frame = cv2.flip(frame, 1)
        hands, _ = hd.findHands(frame, draw=False, flipType=True)
        white = cv2.imread(white_path)

        if hands:
            hand = hands[0]
            x, y, w, h = hand['bbox']
            image = frame[y - offset:y + h + offset, x - offset:x + w + offset]

            handz, _ = hd2.findHands(image, draw=True, flipType=True)
            if handz:
                hand = handz[0]
                pts = hand['lmList']

                osx = ((400 - w) // 2) - 15
                osy = ((400 - h) // 2) - 15

                for t in range(0, 4):
                    cv2.line(white, (pts[t][0]+osx, pts[t][1]+osy), (pts[t+1][0]+osx, pts[t+1][1]+osy), (0, 255, 0), 3)
                for t in range(5, 8):
                    cv2.line(white, (pts[t][0]+osx, pts[t][1]+osy), (pts[t+1][0]+osx, pts[t+1][1]+osy), (0, 255, 0), 3)
                for t in range(9, 12):
                    cv2.line(white, (pts[t][0]+osx, pts[t][1]+osy), (pts[t+1][0]+osx, pts[t+1][1]+osy), (0, 255, 0), 3)
                for t in range(13, 16):
                    cv2.line(white, (pts[t][0]+osx, pts[t][1]+osy), (pts[t+1][0]+osx, pts[t+1][1]+osy), (0, 255, 0), 3)
                for t in range(17, 20):
                    cv2.line(white, (pts[t][0]+osx, pts[t][1]+osy), (pts[t+1][0]+osx, pts[t+1][1]+osy), (0, 255, 0), 3)

                # Palm connections
                cv2.line(white, (pts[5][0]+osx, pts[5][1]+osy), (pts[9][0]+osx, pts[9][1]+osy), (0, 255, 0), 3)
                cv2.line(white, (pts[9][0]+osx, pts[9][1]+osy), (pts[13][0]+osx, pts[13][1]+osy), (0, 255, 0), 3)
                cv2.line(white, (pts[13][0]+osx, pts[13][1]+osy), (pts[17][0]+osx, pts[17][1]+osy), (0, 255, 0), 3)
                cv2.line(white, (pts[0][0]+osx, pts[0][1]+osy), (pts[5][0]+osx, pts[5][1]+osy), (0, 255, 0), 3)
                cv2.line(white, (pts[0][0]+osx, pts[0][1]+osy), (pts[17][0]+osx, pts[17][1]+osy), (0, 255, 0), 3)

                for i in range(21):
                    cv2.circle(white, (pts[i][0]+osx, pts[i][1]+osy), 2, (0, 0, 255), 1)

                skeleton1 = np.array(white)
                cv2.imshow("Skeleton", skeleton1)

                # Show grayscale thresholded image
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                blur = cv2.GaussianBlur(gray, (5, 5), 0)
                thresholded = cv2.adaptiveThreshold(blur, 255,
                    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                    cv2.THRESH_BINARY_INV, 11, 2)
                cv2.imshow("Thresholded Hand", thresholded)

        frame = cv2.putText(frame, f"dir={c_dir}  count={count}", (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 1, cv2.LINE_AA)
        frame = cv2.putText(frame, "[a] Start/Pause | [n] Next Char | [s] Stop Saving", (10, 470),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow("Frame", frame)

        interrupt = cv2.waitKey(1)
        if interrupt & 0xFF == 27:
            break

        if interrupt & 0xFF == ord('n'):
            c_dir = chr(ord(c_dir)+1) if ord(c_dir) < ord('Z') else 'A'
            letter_path = oss.path.join(data_path, c_dir)
            oss.makedirs(letter_path, exist_ok=True)
            count = len(oss.listdir(letter_path))
            flag = False

        if interrupt & 0xFF == ord('a'):
            flag = not flag
            suv = 0

        if interrupt & 0xFF == ord('s'):
            flag = False
            print("🛑 Đã dừng lưu ảnh.")

        if flag and 'skeleton1' in locals():
            if suv == 180:
                flag = False
            if step % 3 == 0:
                filename = oss.path.join(letter_path, f"{count}.jpg")
                cv2.imwrite(filename, skeleton1)
                print(f"✔ Ảnh đã lưu: {filename}")
                count += 1
                suv += 1
            step += 1

    except Exception:
        print("==", traceback.format_exc())

capture.release()
cv2.destroyAllWindows()
