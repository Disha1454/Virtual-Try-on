import cv2
import os
import math
from cvzone.PoseModule import PoseDetector
import cvzone

Right = 0
Left = 0
Speed = 10
imgNumber = 0

cap = cv2.VideoCapture(0)
detector = PoseDetector()

listShirts = os.listdir("resources/shirts")
print("Available shirts:", listShirts)

imgButton = cv2.imread(os.path.join("resources", "button.png"), cv2.IMREAD_UNCHANGED)
if imgButton is not None:
    button_scale_factor = 0.1
    new_width = int(imgButton.shape[1] * button_scale_factor)
    new_height = int(imgButton.shape[0] * button_scale_factor)
    imgButton = cv2.resize(imgButton, (new_width, new_height))
else:
    print("Error: imgButton could not be loaded.")
    exit()

imgButton2 = cv2.imread(os.path.join("resources", "button2.png"), cv2.IMREAD_UNCHANGED)
if imgButton2 is not None:
    imgButton2 = cv2.resize(imgButton2, (new_width, new_height))
else:
    print("Error: imgButton2 could not be loaded.")
    exit()

button_x_right = 500
button_y_right = 250
button_x_left = 50
button_y_left = 250

while True:
    success, img = cap.read()
    if not success:
        break

    img = detector.findPose(img)
    lmList, bboxInfo = detector.findPosition(img, bboxWithHands=False)

    if lmList and len(lmList) > 16:
        lm11 = lmList[11][0:3]
        lm12 = lmList[12][0:3]

        print("Right shoulder coordinates:", lm11)
        print("Left shoulder coordinates:", lm12)

        imgShirt = cv2.imread(os.path.join("resources/shirts", listShirts[imgNumber]), cv2.IMREAD_UNCHANGED)
        if imgShirt is not None:
            try:
                shoulder_distance = int(math.sqrt((lm12[0] - lm11[0]) ** 2 + (lm12[1] - lm11[1]) ** 2))
                print("Shoulder distance:", shoulder_distance)

                imgShirt = cv2.resize(imgShirt, (shoulder_distance * 2, int(shoulder_distance * 2.5)))
                midpoint_x = (lm11[0] + lm12[0]) // 2
                midpoint_y = (lm11[1] + lm12[1]) // 2
                shirt_x = midpoint_x - (imgShirt.shape[1] // 2)
                shirt_y = midpoint_y - int(shoulder_distance * 0.5) - 20

                print("Shirt position (x, y):", (shirt_x, shirt_y))

                img = cvzone.overlayPNG(img, imgShirt, [shirt_x, shirt_y])
            except Exception as e:
                print(f"Error during shirt overlay: {e}")
        else:
            print("Error: imgShirt could not be loaded.")

        img = cvzone.overlayPNG(img, imgButton, [button_x_right, button_y_right])
        img = cvzone.overlayPNG(img, imgButton2, [button_x_left, button_y_left])

        if lmList[15][1] < 300:
            Right += 1
            cv2.ellipse(img, (button_x_right + new_width // 2, button_y_right + new_height // 2),
                        (new_width // 2, new_height // 2), 0, 0, Right * Speed, (0, 255, 0), 10)
            if Right * Speed > 360:
                Right = 0
                imgNumber = (imgNumber + 1) % len(listShirts)
        else:
            Right = 0

        if lmList[16][1] < 300:
            Left += 1
            cv2.ellipse(img, (button_x_left + new_width // 2, button_y_left + new_height // 2),
                        (new_width // 2, new_height // 2), 0, 0, Left * Speed, (0, 255, 0), 10)
            if Left * Speed > 360:
                Left = 0
                imgNumber = (imgNumber - 1) % len(listShirts)
        else:
            Left = 0

    else:
        print("Pose not fully detected. Skipping shirt and button logic.")

    cv2.imshow("Pose Detection with Buttons", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
