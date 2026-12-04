"""Test the webcam and save one test image."""

import cv2

print("OpenCV version:", cv2.__version__)

camera = cv2.VideoCapture(0)
ok, frame = camera.read()
camera.release()

if ok:
    print("Camera works! Frame size:", frame.shape)
    print("Top-left pixel (Blue, Green, Red):", frame[0, 0])
    cv2.imwrite("test.jpg", frame)
    print("Saved test.jpg")
else:
    print("No picture from the camera. Try camera index 1.")
