import cv2
import pandas as pd
from datetime import datetime
import os
import time


recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer.yml")


face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)


cam = cv2.VideoCapture(0)

names = {
    1: "Manoj",
    2: "Chaitanya",
    3: "Narendra",
    4: "Karthikesh",
    5: "Koushik"
}


file_name = "attendance.csv"


if not os.path.exists(file_name):
    df = pd.DataFrame(columns=["ID", "Name", "Date", "Time"])
    df.to_csv(file_name, index=False)

print(" Camera started... Press ESC to exit")

while True:
    ret, img = cam.read()
    if not ret:
        break

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

  
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        id, confidence = recognizer.predict(gray[y:y+h, x:x+w])

        if confidence < 100:
            name = names.get(id, "Unknown")

            now = datetime.now()
            date = now.strftime("%Y-%m-%d")
            time_now = now.strftime("%H:%M:%S")

           
            df = pd.read_csv(file_name)

            
            already_marked = ((df["ID"] == id) & (df["Date"] == date)).any()

            if not already_marked:
                new_entry = pd.DataFrame([[id, name, date, time_now]],
                                         columns=["ID", "Name", "Date", "Time"])

                new_entry.to_csv(file_name, mode='a', header=False, index=False)

                print(f" Attendance marked for {name}")

                
                time.sleep(2)

            label = f"{name}"

        else:
            label = "Unknown"

       
        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)

        
        cv2.putText(img, label, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow("Face Recognition Attendance", img)

    if cv2.waitKey(1) == 27:
        break

cam.release()
cv2.destroyAllWindows()

print(" Attendance process completed")
