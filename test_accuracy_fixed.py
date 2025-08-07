import cv2
import numpy as np
import math
from tensorflow.keras.models import load_model
from cvzone.HandTrackingModule import HandDetector
from string import ascii_uppercase

# --- Tham số ---
WHITE_PATH = 'white.jpg'  # Ảnh trắng 400x400
MODEL_PATH = 'test_8_group_2.h5'
NUM_TESTS = 20
OFFSET = 29

# --- Load model và detector ---
model = load_model(MODEL_PATH)
hd = HandDetector(maxHands=1)
hd2 = HandDetector(maxHands=1)

# --- Hàm tính khoảng cách Euclid ---
def distance(x, y):
    return math.sqrt(((x[0] - y[0]) ** 2) + ((x[1] - y[1]) ** 2))

# --- Hàm lấy ảnh skeleton và landmark ---
def get_skeleton_and_pts(frame):
    hands = hd.findHands(frame, draw=False, flipType=True)
    if hands[0]:
        hand = hands[0][0]
        x, y, w, h = hand['bbox']
        # Kiểm tra crop không vượt biên
        h_img, w_img = frame.shape[:2]
        x1 = max(0, y - OFFSET)
        y1 = max(0, x - OFFSET)
        x2 = min(h_img, y + h + OFFSET)
        y2 = min(w_img, x + w + OFFSET)
        image = frame[x1:x2, y1:y2]
        white = cv2.imread(WHITE_PATH)
        if image is None or white is None:
            return None, None
        handz = hd2.findHands(image, draw=False, flipType=True)
        if handz[0]:
            handmap = handz[0][0]
            pts = handmap['lmList']
            osx = ((400 - w) // 2) - 15
            osy = ((400 - h) // 2) - 15
            # Vẽ xương tay lên white
            for t in range(0, 4):
                cv2.line(white, (pts[t][0] + osx, pts[t][1] + osy), (pts[t + 1][0] + osx, pts[t + 1][1] + osy), (0, 255, 0), 3)
            for t in range(5, 8):
                cv2.line(white, (pts[t][0] + osx, pts[t][1] + osy), (pts[t + 1][0] + osx, pts[t + 1][1] + osy), (0, 255, 0), 3)
            for t in range(9, 12):
                cv2.line(white, (pts[t][0] + osx, pts[t][1] + osy), (pts[t + 1][0] + osx, pts[t + 1][1] + osy), (0, 255, 0), 3)
            for t in range(13, 16):
                cv2.line(white, (pts[t][0] + osx, pts[t][1] + osy), (pts[t + 1][0] + osx, pts[t + 1][1] + osy), (0, 255, 0), 3)
            for t in range(17, 20):
                cv2.line(white, (pts[t][0] + osx, pts[t][1] + osy), (pts[t + 1][0] + osx, pts[t + 1][1] + osy), (0, 255, 0), 3)
            cv2.line(white, (pts[5][0] + osx, pts[5][1] + osy), (pts[9][0] + osx, pts[9][1] + osy), (0, 255, 0), 3)
            cv2.line(white, (pts[9][0] + osx, pts[9][1] + osy), (pts[13][0] + osx, pts[13][1] + osy), (0, 255, 0), 3)
            cv2.line(white, (pts[13][0] + osx, pts[13][1] + osy), (pts[17][0] + osx, pts[17][1] + osy), (0, 255, 0), 3)
            cv2.line(white, (pts[0][0] + osx, pts[0][1] + osy), (pts[5][0] + osx, pts[5][1] + osy), (0, 255, 0), 3)
            cv2.line(white, (pts[0][0] + osx, pts[0][1] + osy), (pts[17][0] + osx, pts[17][1] + osy), (0, 255, 0), 3)
            for i in range(21):
                cv2.circle(white, (pts[i][0] + osx, pts[i][1] + osy), 2, (0, 0, 255), 1)
            white = white / 255.0
            return white, pts
    return None, None

# --- Hàm predict với điều kiện hình học (từ final_pred.py) ---
def predict_with_condition(model, img, pts):
    white = img.reshape(1, 400, 400, 3)
    prob = np.array(model.predict(white)[0], dtype='float32')
    ch1 = np.argmax(prob, axis=0)
    prob[ch1] = 0
    ch2 = np.argmax(prob, axis=0)
    prob[ch2] = 0
    ch3 = np.argmax(prob, axis=0)
    prob[ch3] = 0

    # cặp dự đoán mạnh nhất, dùng để so sánh với các điều kiện hình học bên dưới
    pl = [ch1, ch2]

    # l là danh sách các cặp [ch1,ch2] tương ứng với các nhóm có thể bị nhầm lẫn

    # condition for [Aemnst]
    l = [[5, 2], [5, 3], [3, 5], [3, 6], [3, 0], [3, 2], [6, 4], [6, 1], [6, 2], [6, 6], [6, 7], [6, 0], [6, 5],
         [4, 1], [1, 0], [1, 1], [6, 3], [1, 6], [5, 6], [5, 1], [4, 5], [1, 4], [1, 5], [2, 0], [2, 6], [4, 6],
         [1, 0], [5, 7], [1, 6], [6, 1], [7, 6], [2, 5], [7, 1], [5, 4], [7, 0], [7, 5], [7, 2]]
    if pl in l:
        # kiểm tra độ cong các ngón tay -> rồi đưa ra dự đoán nhóm chính xác
        # pts[x][y] tọa độ điểm với x,y là tọa độ
        if ( pts[6][1] <  pts[8][1] and  pts[10][1] <  pts[12][1] and  pts[14][1] <  pts[16][
            1] and  pts[18][1] <  pts[20][
            1]):
            # nếu đúng thì xác nhận là 1 điểm trong nhóm
            ch1 = 0

    # condition for [o][s]
    l = [[2, 2], [2, 1]]
    if pl in l:
        if ( pts[5][0] <  pts[4][0]):
            ch1 = 0
            print("++++++++++++++++++")
            # print("00000")

    # condition for [c0][aemnst]
    l = [[0, 0], [0, 6], [0, 2], [0, 5], [0, 1], [0, 7], [5, 2], [7, 6], [7, 1]]
    pl = [ch1, ch2]
    if pl in l:
        if ( pts[0][0] >  pts[8][0] and  pts[0][0] >  pts[4][0] and  pts[0][0] >  pts[12][0] and
             pts[0][0] >  pts[16][
                0] and  pts[0][0] >  pts[20][0]) and  pts[5][0] >  pts[4][0]:
            ch1 = 2

    # condition for [c0][aemnst]
    l = [[6, 0], [6, 6], [6, 2]]
    pl = [ch1, ch2]
    if pl in l:
        if distance( pts[8],  pts[16]) < 52:
            ch1 = 2

    # condition for [gh][bdfikruvw]
    l = [[1, 4], [1, 5], [1, 6], [1, 3], [1, 0]]
    pl = [ch1, ch2]

    if pl in l:
        if  pts[6][1] >  pts[8][1] and  pts[14][1] <  pts[16][1] and  pts[18][1] <  pts[20][
            1] and  pts[0][0] <  pts[8][
            0] and  pts[0][0] <  pts[12][0] and  pts[0][0] <  pts[16][0] and  pts[0][0] < \
                 pts[20][0]:
            ch1 = 3

    # con for [gh][l]
    l = [[4, 6], [4, 1], [4, 5], [4, 3], [4, 7]]
    pl = [ch1, ch2]
    if pl in l:
        if  pts[4][0] >  pts[0][0]:
            ch1 = 3

    # con for [gh][pqz]
    l = [[5, 3], [5, 0], [5, 7], [5, 4], [5, 2], [5, 1], [5, 5]]
    pl = [ch1, ch2]
    if pl in l:
        if  pts[2][1] + 15 <  pts[16][1]:
            ch1 = 3

    # con for [l][x]
    l = [[6, 4], [6, 1], [6, 2]]
    pl = [ch1, ch2]
    if pl in l:
        if distance( pts[4],  pts[11]) > 55:
            ch1 = 4

    # con for [l][d]
    l = [[1, 4], [1, 6], [1, 1]]
    pl = [ch1, ch2]
    if pl in l:
        if (distance( pts[4],  pts[11]) > 50) and (
                 pts[6][1] >  pts[8][1] and  pts[10][1] <  pts[12][1] and  pts[14][1] <
                 pts[16][1] and  pts[18][1] <
                 pts[20][1]):
            ch1 = 4

    # con for [l][gh]
    l = [[3, 6], [3, 4]]
    pl = [ch1, ch2]
    if pl in l:
        if ( pts[4][0] <  pts[0][0]):
            ch1 = 4

    # con for [l][c0]
    l = [[2, 2], [2, 5], [2, 4]]
    pl = [ch1, ch2]
    if pl in l:
        if ( pts[1][0] <  pts[12][0]):
            ch1 = 4

    # con for [l][c0]
    l = [[2, 2], [2, 5], [2, 4]]
    pl = [ch1, ch2]
    if pl in l:
        if ( pts[1][0] <  pts[12][0]):
            ch1 = 4

    # con for [gh][z]
    l = [[3, 6], [3, 5], [3, 4]]
    pl = [ch1, ch2]
    if pl in l:
        if ( pts[6][1] >  pts[8][1] and  pts[10][1] <  pts[12][1] and  pts[14][1] <  pts[16][
            1] and  pts[18][1] <  pts[20][
                1]) and  pts[4][1] >  pts[10][1]:
            ch1 = 5

    # con for [gh][pq]
    l = [[3, 2], [3, 1], [3, 6]]
    pl = [ch1, ch2]
    if pl in l:
        if  pts[4][1] + 17 >  pts[8][1] and  pts[4][1] + 17 >  pts[12][1] and  pts[4][1] + 17 > \
                 pts[16][1] and  pts[4][
            1] + 17 >  pts[20][1]:
            ch1 = 5

    # con for [l][pqz]
    l = [[4, 4], [4, 5], [4, 2], [7, 5], [7, 6], [7, 0]]
    pl = [ch1, ch2]
    if pl in l:
        if  pts[4][0] >  pts[0][0]:
            ch1 = 5

    # con for [pqz][aemnst]
    l = [[0, 2], [0, 6], [0, 1], [0, 5], [0, 0], [0, 7], [0, 4], [0, 3], [2, 7]]
    pl = [ch1, ch2]
    if pl in l:
        if  pts[0][0] <  pts[8][0] and  pts[0][0] <  pts[12][0] and  pts[0][0] <  pts[16][0] and \
                 pts[0][0] <  pts[20][0]:
            ch1 = 5

    # con for [pqz][yj]
    l = [[5, 7], [5, 2], [5, 6]]
    pl = [ch1, ch2]
    if pl in l:
        if  pts[3][0] <  pts[0][0]:
            ch1 = 7

    # con for [l][yj]
    l = [[4, 6], [4, 2], [4, 4], [4, 1], [4, 5], [4, 7]]
    pl = [ch1, ch2]
    if pl in l:
        if  pts[6][1] <  pts[8][1]:
            ch1 = 7

    # con for [x][yj]
    l = [[6, 7], [0, 7], [0, 1], [0, 0], [6, 4], [6, 6], [6, 5], [6, 1]]
    pl = [ch1, ch2]
    if pl in l:
        if  pts[18][1] >  pts[20][1]:
            ch1 = 7

    # condition for [x][aemnst]
    l = [[0, 4], [0, 2], [0, 3], [0, 1], [0, 6]]
    pl = [ch1, ch2]
    if pl in l:
        if  pts[5][0] >  pts[16][0]:
            ch1 = 6

    # condition for [yj][x]
    print("2222  ch1=+++++++++++++++++", ch1, ",", ch2)
    l = [[7, 2]]
    pl = [ch1, ch2]
    if pl in l:
        if  pts[18][1] <  pts[20][1] and  pts[8][1] <  pts[10][1]:
            ch1 = 6

    # condition for [c0][x]
    l = [[2, 1], [2, 2], [2, 6], [2, 7], [2, 0]]
    pl = [ch1, ch2]
    if pl in l:
        if distance( pts[8],  pts[16]) > 50:
            ch1 = 6

    # con for [l][x]

    l = [[4, 6], [4, 2], [4, 1], [4, 4]]
    pl = [ch1, ch2]
    if pl in l:
        if distance( pts[4],  pts[11]) < 60:
            ch1 = 6

    # con for [x][d]
    l = [[1, 4], [1, 6], [1, 0], [1, 2]]
    pl = [ch1, ch2]
    if pl in l:
        if  pts[5][0] -  pts[4][0] - 15 > 0:
            ch1 = 6

    # con for [b][pqz]
    l = [[5, 0], [5, 1], [5, 4], [5, 5], [5, 6], [6, 1], [7, 6], [0, 2], [7, 1], [7, 4], [6, 6], [7, 2], [5, 0],
         [6, 3], [6, 4], [7, 5], [7, 2]]
    pl = [ch1, ch2]
    if pl in l:
        if ( pts[6][1] >  pts[8][1] and  pts[10][1] >  pts[12][1] and  pts[14][1] >  pts[16][
            1] and  pts[18][1] >  pts[20][
            1]):
            ch1 = 1

    # con for [f][pqz]
    l = [[6, 1], [6, 0], [0, 3], [6, 4], [2, 2], [0, 6], [6, 2], [7, 6], [4, 6], [4, 1], [4, 2], [0, 2], [7, 1],
         [7, 4], [6, 6], [7, 2], [7, 5], [7, 2]]
    pl = [ch1, ch2]
    if pl in l:
        if ( pts[6][1] <  pts[8][1] and  pts[10][1] >  pts[12][1] and  pts[14][1] >  pts[16][
            1] and
                 pts[18][1] >  pts[20][1]):
            ch1 = 1

    l = [[6, 1], [6, 0], [4, 2], [4, 1], [4, 6], [4, 4]]
    pl = [ch1, ch2]
    if pl in l:
        if ( pts[10][1] >  pts[12][1] and  pts[14][1] >  pts[16][1] and
                 pts[18][1] >  pts[20][1]):
            ch1 = 1

    # con for [d][pqz]
    fg = 19
    # print("_________________ch1=",ch1," ch2=",ch2)
    l = [[5, 0], [3, 4], [3, 0], [3, 1], [3, 5], [5, 5], [5, 4], [5, 1], [7, 6]]
    pl = [ch1, ch2]
    if pl in l:
        if (( pts[6][1] >  pts[8][1] and  pts[10][1] <  pts[12][1] and  pts[14][1] <  pts[16][
            1] and
              pts[18][1] <  pts[20][1]) and ( pts[2][0] <  pts[0][0]) and  pts[4][1] >  pts[14][
            1]):
            ch1 = 1

    l = [[4, 1], [4, 2], [4, 4]]
    pl = [ch1, ch2]
    if pl in l:
        if (distance( pts[4],  pts[11]) < 50) and (
                 pts[6][1] >  pts[8][1] and  pts[10][1] <  pts[12][1] and  pts[14][1] <
                 pts[16][1] and  pts[18][1] <
                 pts[20][1]):
            ch1 = 1

    l = [[3, 4], [3, 0], [3, 1], [3, 5], [3, 6]]
    pl = [ch1, ch2]
    if pl in l:
        if (( pts[6][1] >  pts[8][1] and  pts[10][1] <  pts[12][1] and  pts[14][1] <  pts[16][
            1] and
              pts[18][1] <  pts[20][1]) and ( pts[2][0] <  pts[0][0]) and  pts[14][1] <  pts[4][
            1]):
            ch1 = 1

    l = [[6, 6], [6, 4], [6, 1], [6, 2]]
    pl = [ch1, ch2]
    if pl in l:
        if  pts[5][0] -  pts[4][0] - 15 < 0:
            ch1 = 1

    # con for [i][pqz]
    l = [[5, 4], [5, 5], [5, 1], [0, 3], [0, 7], [5, 0], [0, 2], [6, 2], [7, 5], [7, 1], [7, 6], [7, 7]]
    pl = [ch1, ch2]
    if pl in l:
        if (
        ( pts[6][1] <  pts[8][1] and  pts[10][1] <  pts[12][1] and  pts[14][1] <  pts[16][1] and
          pts[18][1] >  pts[20][1])):
            ch1 = 1

    # con for [yj][bfdi]
    l = [[1, 5], [1, 7], [1, 1], [1, 6], [1, 3], [1, 0]]
    pl = [ch1, ch2]
    if pl in l:
        if ( pts[4][0] <  pts[5][0] + 15) and (
                ( pts[6][1] <  pts[8][1] and  pts[10][1] <  pts[12][1] and  pts[14][1] <
                  pts[16][1] and
                  pts[18][1] >  pts[20][1])):
            ch1 = 7

    # con for [uvr]
    l = [[5, 5], [5, 0], [5, 4], [5, 1], [4, 6], [4, 1], [7, 6], [3, 0], [3, 5]]
    pl = [ch1, ch2]
    if pl in l:
        if (
        ( pts[6][1] >  pts[8][1] and  pts[10][1] >  pts[12][1] and  pts[14][1] <  pts[16][1] and
          pts[18][1] <  pts[20][1])) and  pts[4][1] >  pts[14][1]:
            ch1 = 1

    # con for [w]
    fg = 13
    l = [[3, 5], [3, 0], [3, 6], [5, 1], [4, 1], [2, 0], [5, 0], [5, 5]]
    pl = [ch1, ch2]
    if pl in l:
        if not ( pts[0][0] + fg <  pts[8][0] and  pts[0][0] + fg <  pts[12][0] and  pts[0][0] + fg <
                 pts[16][0] and
                 pts[0][0] + fg <  pts[20][0]) and not (
                 pts[0][0] >  pts[8][0] and  pts[0][0] >  pts[12][0] and  pts[0][0] >  pts[16][
            0] and  pts[0][0] >  pts[20][
                    0]) and distance( pts[4],  pts[11]) < 50:
            ch1 = 1

    # con for [w]

    l = [[5, 0], [5, 5], [0, 1]]
    pl = [ch1, ch2]
    if pl in l:
        if  pts[6][1] >  pts[8][1] and  pts[10][1] >  pts[12][1] and  pts[14][1] >  pts[16][1]:
            ch1 = 1

    # -------------------------condn for 8 groups  ends

    # -------------------------condn for subgroups  starts
    # nếu ch1 = 0 thì là nhóm [S-A-T-E-M-N]
    # so sánh thông qua đầu ngón cái
    if ch1 == 0:
        ch1 = 'S'
        if  pts[4][0] <  pts[6][0] and  pts[4][0] <  pts[10][0] and  pts[4][0] <  pts[14][0] and \
                 pts[4][0] <  pts[18][0]:
            ch1 = 'A'
        if ( pts[4][0] >  pts[6][0] and  pts[4][0] <  pts[10][0] and  pts[4][0] <  pts[14][
            0] and  pts[4][0] <  pts[18][0]
                and  pts[4][1] <  pts[14][1]
                and  pts[4][1] <  pts[18][1]):
            ch1 = 'T'
        if  pts[4][1] >  pts[8][1] and  pts[4][1] >  pts[12][1] and  pts[4][1] >  pts[16][1] and \
                 pts[4][1] >  pts[20][1]:
            ch1 = 'E'
        if  pts[4][0] >  pts[6][0] and  pts[4][0] >  pts[10][0] and  pts[4][0] >  pts[14][0] and \
                 pts[4][1] <  pts[18][1]:
            ch1 = 'M'
        if  pts[4][0] >  pts[6][0] and  pts[4][0] >  pts[10][0] and  pts[4][1] <  pts[18][1] and \
                 pts[4][1] <  pts[14][1]:
            ch1 = 'N'

    # nhóm [C-O]
    if ch1 == 2:
        if distance( pts[12],  pts[4]) > 42:
            ch1 = 'C'
        else:
            ch1 = 'O'

    # nhóm [G-H]
    if ch1 == 3:
        if (distance( pts[8],  pts[12])) > 72:
            ch1 = 'G'
        else:
            ch1 = 'H'

    # nhóm [Y-J]
    if ch1 == 7:
        if distance( pts[8],  pts[4]) > 42:
            ch1 = 'Y'
        else:
            ch1 = 'J'

    # L
    if ch1 == 4:
        ch1 = 'L'
    # X
    if ch1 == 6:
        ch1 = 'X'

    # nhóm [Z-Q-P]
    if ch1 == 5:
        if  pts[4][0] >  pts[12][0] and  pts[4][0] >  pts[16][0] and  pts[4][0] >  pts[20][0]:
            if  pts[8][1] <  pts[5][1]:
                ch1 = 'Z'
            else:
                ch1 = 'Q'
        else:
            ch1 = 'P'

    # nhóm [B-D-F-I-K-U-V-W]
    if ch1 == 1:
        if ( pts[6][1] >  pts[8][1] and  pts[10][1] >  pts[12][1] and  pts[14][1] >  pts[16][
            1] and  pts[18][1] >  pts[20][
            1]):
            ch1 = 'B'
        if ( pts[6][1] >  pts[8][1] and  pts[10][1] <  pts[12][1] and  pts[14][1] <  pts[16][
            1] and  pts[18][1] <  pts[20][
            1]):
            ch1 = 'D'
        if ( pts[6][1] <  pts[8][1] and  pts[10][1] >  pts[12][1] and  pts[14][1] >  pts[16][
            1] and  pts[18][1] >  pts[20][
            1]):
            ch1 = 'F'
        if ( pts[6][1] <  pts[8][1] and  pts[10][1] <  pts[12][1] and  pts[14][1] <  pts[16][
            1] and  pts[18][1] >  pts[20][
            1]):
            ch1 = 'I'
        if ( pts[6][1] >  pts[8][1] and  pts[10][1] >  pts[12][1] and  pts[14][1] >  pts[16][
            1] and  pts[18][1] <  pts[20][
            1]):
            ch1 = 'W'
        if ( pts[6][1] >  pts[8][1] and  pts[10][1] >  pts[12][1] and  pts[14][1] <  pts[16][
            1] and  pts[18][1] <  pts[20][
                1]) and  pts[4][1] <  pts[9][1]:
            ch1 = 'K'
        if ((distance( pts[8],  pts[12]) - distance( pts[6],  pts[10])) < 8) and (
                 pts[6][1] >  pts[8][1] and  pts[10][1] >  pts[12][1] and  pts[14][1] <
                 pts[16][1] and  pts[18][1] <
                 pts[20][1]):
            ch1 = 'U'
        if ((distance( pts[8],  pts[12]) - distance( pts[6],  pts[10])) >= 8) and (
                 pts[6][1] >  pts[8][1] and  pts[10][1] >  pts[12][1] and  pts[14][1] <
                 pts[16][1] and  pts[18][1] <
                 pts[20][1]) and ( pts[4][1] >  pts[9][1]):
            ch1 = 'V'

        if ( pts[8][0] >  pts[12][0]) and (
                 pts[6][1] >  pts[8][1] and  pts[10][1] >  pts[12][1] and  pts[14][1] <
                 pts[16][1] and  pts[18][1] <
                 pts[20][1]):
            ch1 = 'R'

    if ch1 == 1 or ch1 == 'E' or ch1 == 'S' or ch1 == 'X' or ch1 == 'Y' or ch1 == 'B':
        if ( pts[6][1] >  pts[8][1] and  pts[10][1] <  pts[12][1] and  pts[14][1] <  pts[16][
            1] and  pts[18][1] >  pts[20][1]):
            ch1 = " "

    print( pts[4][0] <  pts[5][0])
    if ch1 == 'E' or ch1 == 'Y' or ch1 == 'B':
        if ( pts[4][0] <  pts[5][0]) and (
                 pts[6][1] >  pts[8][1] and  pts[10][1] >  pts[12][1] and  pts[14][1] >
                 pts[16][1] and  pts[18][1] >  pts[20][1]):
            ch1 = "next"

    if ch1 == 'Next' or 'B' or 'C' or 'H' or 'F' or 'X':
        if ( pts[0][0] >  pts[8][0] and  pts[0][0] >  pts[12][0] and  pts[0][0] >  pts[16][
            0] and  pts[0][0] >  pts[20][0]) and (
                 pts[4][1] <  pts[8][1] and  pts[4][1] <  pts[12][1] and  pts[4][1] <  pts[16][
            1] and  pts[4][1] <  pts[20][1]) and (
                 pts[4][1] <  pts[6][1] and  pts[4][1] <  pts[10][1] and  pts[4][1] <  pts[14][
            1] and  pts[4][1] <  pts[18][1]):
            ch1 = 'Backspace'

    if ch1 == "next" and pts.prev_char != "next":
        if pts.ten_prev_char[(pts.count - 2) % 10] != "next":
            if pts.ten_prev_char[(pts.count - 2) % 10] == "Backspace":
                pts.str = pts.str[0:-1]
            else:
                if pts.ten_prev_char[(pts.count - 2) % 10] != "Backspace":
                    pts.str = pts.str + pts.ten_prev_char[(pts.count - 2) % 10]
        else:
            if pts.ten_prev_char[(pts.count - 0) % 10] != "Backspace":
                pts.str = pts.str + pts.ten_prev_char[(pts.count - 0) % 10]


    return str(ch1)  # hoặc ký tự cuối cùng

# --- Script test ---
cap = cv2.VideoCapture(0)
results = {}
total_correct = 0
total_tests = 0
for idx, expected_char in enumerate(ascii_uppercase):
    print(f"\n=== Test ký tự: {expected_char} ===")
    correct = 0
    total = 0
    while total < NUM_TESTS:
        ret, frame = cap.read()
        if not ret:
            continue
        img, pts = get_skeleton_and_pts(frame)
        if img is None or pts is None:
            print("Không phát hiện được tay hoặc lỗi ảnh, thử lại...")
            cv2.imshow('Test ký tự', frame)
            if cv2.waitKey(1000) & 0xFF == ord('q'):
                break
            continue
        pred_char = predict_with_condition(model, img, pts)
        print(f"Test {total+1}/{NUM_TESTS} - Dự đoán: {pred_char}")
        if pred_char == expected_char:
            correct += 1
        total += 1
        cv2.putText(frame, f"Predict: {pred_char}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow('Test ký tự', frame)
        if cv2.waitKey(1000) & 0xFF == ord('q'):
            break
    acc = correct / total * 100 if total > 0 else 0
    results[expected_char] = acc
    total_correct += correct
    total_tests += total
    print(f"Ký tự {expected_char}: {correct}/{total} đúng, Độ chính xác: {acc:.2f}%")
print("\n===== KẾT QUẢ CUỐI CÙNG =====")
for c in results:
    print(f"{c}: {results[c]:.2f}%")
total_acc = total_correct / total_tests * 100 if total_tests > 0 else 0
print(f"\nTổng thể: {total_correct}/{total_tests} đúng, Độ chính xác trung bình: {total_acc:.2f}%")
cap.release()
cv2.destroyAllWindows()
