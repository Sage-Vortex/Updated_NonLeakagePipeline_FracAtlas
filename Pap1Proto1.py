import cv2
import numpy as np

# Capture video from the webcam
cap = cv2.VideoCapture(0)

# Define the range of yellow color in HSV
lower_yellow = np.array([20, 100, 100])
upper_yellow = np.array([30, 255, 255])

while True:
    # Capture each frame
    ret, frame = cap.read()

    # Convert the frame from BGR to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Create a mask for the yellow color
    mask = cv2.inRange(hsv, lower_yellow, upper_yellow)

    # Perform bitwise AND between frame and mask to isolate the yellow object
    result = cv2.bitwise_and(frame, frame, mask=mask)

    # Display the original frame, mask, and the result
    cv2.imshow("Original Frame", frame)
    cv2.imshow("Yellow Mask", mask)
    cv2.imshow("Detected Object", result)

    # Break the loop if the user presses the 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the camera and close all windows
cap.release()
cv2.destroyAllWindows()
