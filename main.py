import face_recognition 
import cv2
import os
import numpy as np
from PIL import Image, ImageOps


# Basic initialization
path = os.getcwd()
videoCap = 0 # Your video source, Example: 0 for webcam, also supports video files and http, rtsp etc. streams

# Proccessing faces database
known_face_encodings = []
dbfolders = os.listdir(os.path.join(path, "db"))
known_face_names = []
for dbfold in dbfolders:
    dbimgs_dir = os.path.join(path, 'db', dbfold)
    dbimgs = os.listdir(dbimgs_dir)
    for dbimg in dbimgs:
        image = Image.open(os.path.join(dbimgs_dir, dbimg))
        image = ImageOps.exif_transpose(image)
        image = np.array(image)
        face_locations = face_recognition.face_locations(image)
        if not face_locations:
            print(f"No faces found in the image: {dbimg}.")
            continue    
        encodings = face_recognition.face_encodings(image, face_locations)
        if not encodings:
            print(f"No faces found in the image: {dbimg}.")
            continue
        face_encoding = encodings[0]
        known_face_encodings.append(face_encoding)
        known_face_names.append(dbfold)
        
# Video stream
face_locations = []
face_encodings = []
face_names = []
cnt = 0 
video_capture = cv2.VideoCapture(videoCap)

while True:
    cnt += 1
    ret, frame = video_capture.read()
    if not ret:
        print("Failed reading from video source.")
        break
    face_locations = face_recognition.face_locations(frame)
    face_encodings = face_recognition.face_encodings(frame, face_locations)
    face_names = []
    # Processing video stream
    for face_encoding in face_encodings:
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
        name = "Unknown"
        if True in matches:
            first_match_index = matches.index(True)
            name = known_face_names[first_match_index]
        face_names.append(name)
    # Drawing areas around detected faces
    for (top,right,bottom,left), name in zip(face_locations,face_names):
        cv2.rectangle(frame,(left,top),(right,bottom),(0,0,255),2)
        cv2.putText(frame,name, (left,top-2), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0,255,0), 1)

    cv2.imshow("Output", frame)

    if cv2.waitKey(1) == ord('q'):
        break

video_capture.release()
cv2.destroyAllWindows()
