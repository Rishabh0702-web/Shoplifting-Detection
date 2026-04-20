import cv2

print("Opening camera...")

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Camera not found!")
else:
    print("Camera connected! Check the display window.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("No frame received")
        break

    cv2.putText(frame, "Smart Intelligent Guard", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("SIG - Camera Test", frame)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Camera closed.")