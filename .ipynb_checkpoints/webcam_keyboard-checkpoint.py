import cv2
print("OpenCV version:", cv2.__version__)

# เช็คว่ากล้องเปิดได้ไหม
cap = cv2.VideoCapture(0)
print("Camera opened:", cap.isOpened())
cap.release()