import cv2
import mediapipe as mp
import pyautogui
import math
import time

# ----------------- SETTINGS ----------------- #
pyautogui.FAILSAFE = False            # avoid exceptions at screen corners
SMOOTHING_ALPHA = 0.25                # 0..1 (higher = snappier)
PINCH_CLICK_THRESH = 40               # px threshold for pinch detect
MOVE_SEPARATION_THRESH = 45           # px: ensure index & middle are NOT pinched while moving
SCROLL_STEP = 180                     # base scroll units
CLICK_COOLDOWN = 0.28                 # seconds
RIGHT_CLICK_COOLDOWN = 0.35           # seconds
PINCH_HOLD_TIME = 0.1                 # seconds (hold pinch to confirm click)
MARGIN = 80                           # px margin for better edge handling
# -------------------------------------------- #

# Mediapipe hands
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# Screen size
screen_width, screen_height = pyautogui.size()
cap = cv2.VideoCapture(0)

# Smoothed cursor
prev_x, prev_y = None, None

# Toggle control
mouse_control = True  # START ON for convenience; press 'm' to toggle

# Click debouncers
last_left_click = 0.0
last_right_click = 0.0

# Pinch timers
pinch_start_index = None
pinch_start_middle = None


def fingers_up(hand_landmarks):
    """
    Return list of booleans [Thumb, Index, Middle, Ring, Pinky] = up?
    Uses tip vs PIP y for fingers (except thumb which we ignore for 'up' here).
    """
    lm = hand_landmarks.landmark
    up = [False]*5
    up[1] = lm[8].y < lm[6].y      # Index
    up[2] = lm[12].y < lm[10].y    # Middle
    up[3] = lm[16].y < lm[14].y    # Ring
    up[4] = lm[20].y < lm[18].y    # Pinky
    return up


while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    status_text = "Idle"

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            lm = hand_landmarks.landmark

            # Pixel coords
            ix, iy = int(lm[8].x * w), int(lm[8].y * h)     # Index tip
            mx, my = int(lm[12].x * w), int(lm[12].y * h)   # Middle tip
            tx, ty = int(lm[4].x * w), int(lm[4].y * h)     # Thumb tip

            # States & distances
            up = fingers_up(hand_landmarks)
            dist_thumb_index = math.hypot(tx - ix, ty - iy)
            dist_thumb_middle = math.hypot(tx - mx, ty - my)
            dist_index_middle = math.hypot(ix - mx, iy - my)

            # -------------------- MOVE --------------------
            can_move = up[1] and up[2] and (dist_index_middle > MOVE_SEPARATION_THRESH)

            if mouse_control and can_move:
                # Map index tip to full screen with edge margin compensation
                norm_x = (ix - MARGIN) / (w - 2*MARGIN)
                norm_y = (iy - MARGIN) / (h - 2*MARGIN)
                norm_x = min(max(norm_x, 0), 1)
                norm_y = min(max(norm_y, 0), 1)

                target_x = int(norm_x * screen_width)
                target_y = int(norm_y * screen_height)

                if prev_x is None or prev_y is None:
                    curr_x, curr_y = target_x, target_y
                else:
                    curr_x = int(prev_x + SMOOTHING_ALPHA * (target_x - prev_x))
                    curr_y = int(prev_y + SMOOTHING_ALPHA * (target_y - prev_y))

                pyautogui.moveTo(curr_x, curr_y)
                prev_x, prev_y = curr_x, curr_y
                status_text = "Move"

            # -------------------- LEFT CLICK --------------------
            now = time.time()
            if dist_thumb_index < PINCH_CLICK_THRESH:
                if pinch_start_index is None:
                    pinch_start_index = now
                elif (now - pinch_start_index) > PINCH_HOLD_TIME and (now - last_left_click) > CLICK_COOLDOWN:
                    pyautogui.click()
                    last_left_click = now
                    status_text = "Left Click"
            else:
                pinch_start_index = None

            # -------------------- RIGHT CLICK -------------------
            if dist_thumb_middle < PINCH_CLICK_THRESH:
                if pinch_start_middle is None:
                    pinch_start_middle = now
                elif (now - pinch_start_middle) > PINCH_HOLD_TIME and (now - last_right_click) > RIGHT_CLICK_COOLDOWN:
                    pyautogui.rightClick()
                    last_right_click = now
                    status_text = "Right Click"
            else:
                pinch_start_middle = None

            # -------------------- SCROLL ------------------------
            if up[1] and not up[2]:
                scroll_speed = int(((h/2 - iy) / (h/2)) * SCROLL_STEP)
                if abs(scroll_speed) > 10:  # deadzone
                    pyautogui.scroll(scroll_speed)
                    status_text = "Scroll"

            # Draw landmarks
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # UI overlays
    cv2.putText(
        frame,
        f"Mouse: {'ON' if mouse_control else 'OFF'}  |  {status_text}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0) if mouse_control else (0, 0, 255),
        2
    )
    cv2.putText(
        frame,
        "Move: Index+Middle UP (apart) | L-Click: Thumb+Index | R-Click: Thumb+Middle | Scroll: Index only",
        (10, h - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1
    )

    cv2.imshow("Virtual Mouse", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC
        break
    elif key == ord('m'):  # Toggle
        mouse_control = not mouse_control
    elif key == ord('r'):
        prev_x, prev_y = None, None

cap.release()
cv2.destroyAllWindows()
