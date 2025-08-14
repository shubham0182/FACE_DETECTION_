import cv2
import mediapipe as mp
import pyautogui

# Initialize
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

screen_w, screen_h = pyautogui.size()
cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)  # Mirror camera
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_img)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            # Get tip of index finger (landmark 8)
            x_tip = hand_landmarks.landmark[8].x * screen_w
            y_tip = hand_landmarks.landmark[8].y * screen_h

            # Move mouse
            pyautogui.moveTo(x_tip, y_tip)

            # Get distance between index finger tip (8) and thumb tip (4)
            thumb_x = hand_landmarks.landmark[4].x * screen_w
            thumb_y = hand_landmarks.landmark[4].y * screen_h
            distance = ((x_tip - thumb_x) ** 2 + (y_tip - thumb_y) ** 2) ** 0.5

            # If distance is small => click
            if distance < 40:
                pyautogui.click()

    cv2.imshow("Finger Cursor", img)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()
