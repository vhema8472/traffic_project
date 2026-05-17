from ultralytics import YOLO
import cv2
import time

# Load model
model = YOLO("yolov8n.pt")


# Load video (use 0 for webcam)
cap = cv2.VideoCapture("traffic.mp4")

# Timer setup
green_road = "A"
timer = 10
last_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    height, width, _ = frame.shape

    # Split into 2 roads
    left_frame = frame[:, :width//2]
    right_frame = frame[:, width//2:]

    # Detection
    results_left = model(left_frame)[0]
    results_right = model(right_frame)[0]

    count_left = 0
    count_right = 0

    # Count LEFT
    for box in results_left.boxes:
        if int(box.cls[0]) in [2,3,5,7]:
            count_left += 1

    # Count RIGHT
    for box in results_right.boxes:
        if int(box.cls[0]) in [2,3,5,7]:
            count_right += 1

    # Decide green road when timer resets
    if timer == 10:
        if count_left > count_right:
            green_road = "A"
        else:
            green_road = "B"

    # Timer countdown
    current_time = time.time()
    if current_time - last_time >= 1:
        timer -= 1
        last_time = current_time

    # Reset timer
    if timer <= 0:
        timer = 10

    # Assign signals
    if green_road == "A":
        signal_left = f"GREEN ({timer})"
        signal_right = "RED"
    else:
        signal_left = "RED"
        signal_right = f"GREEN ({timer})"

    # Draw detection
    left_frame = results_left.plot()
    right_frame = results_right.plot()

    frame[:, :width//2] = left_frame
    frame[:, width//2:] = right_frame

    # Display counts
    cv2.putText(frame, f"Road A: {count_left}", (50,50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.putText(frame, f"Road B: {count_right}", (width//2 + 50,50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    # Display signals TEXT
    cv2.putText(frame, f"A Signal: {signal_left}", (50,100),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

    cv2.putText(frame, f"B Signal: {signal_right}", (width//2 + 50,100),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

    # ---------------- SIGNAL LIGHTS ----------------

    # Positions
    xA, yA = 100, 150
    xB, yB = width//2 + 100, 150

    # Road A Lights
    if green_road == "A":
        cv2.circle(frame, (xA, yA), 20, (0,255,0), -1)   # Green ON
        cv2.circle(frame, (xA, yA+50), 20, (0,0,100), -1) # Red OFF
    else:
        cv2.circle(frame, (xA, yA), 20, (0,100,0), -1)   # Green OFF
        cv2.circle(frame, (xA, yA+50), 20, (0,0,255), -1) # Red ON

    # Road B Lights
    if green_road == "B":
        cv2.circle(frame, (xB, yB), 20, (0,255,0), -1)
        cv2.circle(frame, (xB, yB+50), 20, (0,0,100), -1)
    else:
        cv2.circle(frame, (xB, yB), 20, (0,100,0), -1)
        cv2.circle(frame, (xB, yB+50), 20, (0,0,255), -1)

    # Divider line
    cv2.line(frame, (width//2, 0), (width//2, height), (255,255,255), 2)

    # Show window
    cv2.imshow("Smart Traffic System", frame)

    # Exit on ESC
    if cv2.waitKey(1) == 27:
        break

    # Safety: if window closed manually
    if cv2.getWindowProperty("Smart Traffic System", cv2.WND_PROP_VISIBLE) < 1:
        break

# Release everything
cap.release()
cv2.destroyAllWindows()