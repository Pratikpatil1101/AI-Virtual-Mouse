import cv2
import mediapipe as mp
import pyautogui
import math

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================
# 1. LOAD MEDIAPIPE HAND LANDMARKER
# ==========================================

model_path = "models/hand_landmarker.task"

base_options = python.BaseOptions(
    model_asset_path=model_path
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7
)

detector = vision.HandLandmarker.create_from_options(options)


# ==========================================
# 2. OPEN WEBCAM
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not open camera")
    exit()

print("Camera opened successfully")


# ==========================================
# 3. SCREEN SIZE
# ==========================================

screen_width, screen_height = pyautogui.size()

print(
    f"Screen size: "
    f"{screen_width} x {screen_height}"
)


# ==========================================
# 4. SMOOTHING
# ==========================================

previous_x = 0
previous_y = 0

smooth_factor = 0.5


# ==========================================
# 5. CLICK STATE
# ==========================================

click_ready = True

pinch_threshold = 40


# ==========================================
# 6. MAIN LOOP
# ==========================================

while True:

    success, frame = cap.read()

    if not success:
        print("Could not read frame")
        break


    # --------------------------------------
    # Flip camera
    # --------------------------------------

    frame = cv2.flip(frame, 1)


    # --------------------------------------
    # Convert BGR → RGB
    # --------------------------------------

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    # --------------------------------------
    # Convert to MediaPipe Image
    # --------------------------------------

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )


    # --------------------------------------
    # Detect hand
    # --------------------------------------

    result = detector.detect(mp_image)


    # ======================================
    # 7. PROCESS HAND
    # ======================================

    if result.hand_landmarks:

        for hand_landmarks in result.hand_landmarks:

            height, width, _ = frame.shape


            # ----------------------------------
            # Draw landmarks
            # ----------------------------------

            for landmark in hand_landmarks:

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                cv2.circle(
                    frame,
                    (x, y),
                    5,
                    (0, 255, 0),
                    -1
                )


            # ==================================
            # INDEX FINGER
            # ==================================

            index_tip = hand_landmarks[8]

            index_x = int(index_tip.x * width)
            index_y = int(index_tip.y * height)


            # Highlight index

            cv2.circle(
                frame,
                (index_x, index_y),
                15,
                (0, 0, 255),
                3
            )


            # ==================================
            # THUMB
            # ==================================

            thumb_tip = hand_landmarks[4]

            thumb_x = int(thumb_tip.x * width)
            thumb_y = int(thumb_tip.y * height)


            # Highlight thumb

            cv2.circle(
                frame,
                (thumb_x, thumb_y),
                10,
                (255, 0, 0),
                3
            )


            # ==================================
            # 8. CONTROL REGION
            # ==================================

            control_left = 100
            control_right = width - 100

            control_top = 80
            control_bottom = height - 80


            cv2.rectangle(
                frame,
                (control_left, control_top),
                (control_right, control_bottom),
                (255, 255, 255),
                2
            )


            # ==================================
            # 9. MOVE MOUSE
            # ==================================

            if (
                control_left < index_x < control_right
                and
                control_top < index_y < control_bottom
            ):

                target_x = int(
                    (index_x - control_left)
                    / (control_right - control_left)
                    * screen_width
                )

                target_y = int(
                    (index_y - control_top)
                    / (control_bottom - control_top)
                    * screen_height
                )


                # Smooth movement

                smooth_x = (
                    previous_x
                    + (target_x - previous_x)
                    * smooth_factor
                )

                smooth_y = (
                    previous_y
                    + (target_y - previous_y)
                    * smooth_factor
                )


                previous_x = smooth_x
                previous_y = smooth_y


                pyautogui.moveTo(
                    int(smooth_x),
                    int(smooth_y)
                )


            # ==================================
            # 10. PINCH DETECTION
            # ==================================

            distance = math.sqrt(
                (index_x - thumb_x) ** 2
                +
                (index_y - thumb_y) ** 2
            )


            # Draw line between thumb and index

            cv2.line(
                frame,
                (thumb_x, thumb_y),
                (index_x, index_y),
                (255, 255, 255),
                2
            )


            # Display distance

            cv2.putText(
                frame,
                f"Pinch distance: {int(distance)}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )


            # ==================================
            # 11. LEFT CLICK
            # ==================================

            if distance < pinch_threshold:

                if click_ready:

                    pyautogui.click()

                    click_ready = False

                    print("LEFT CLICK")


                # Show PINCH

                cv2.putText(
                    frame,
                    "PINCH - LEFT CLICK",
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )


            else:

                # Fingers separated
                # Ready for next click

                click_ready = True


    # ==========================================
    # 12. DISPLAY
    # ==========================================

    cv2.imshow(
        "AI Virtual Mouse",
        frame
    )


    # ==========================================
    # 13. EXIT
    # ==========================================

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break


# ==========================================
# 14. CLEANUP
# ==========================================

cap.release()

cv2.destroyAllWindows()

detector.close()