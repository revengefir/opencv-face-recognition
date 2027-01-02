import os
import face_recognition 
import cv2
from dbprocess import faceEncodings
from apihandler import DetectionSender


# Basic initialization
videoCap = os.environ.get("VIDEO_SOURCE", 0) # Your video source, Example: 0 for webcam, also supports video files and http, rtsp etc. streams

# Processing faces database
known_face_encodings, known_face_names = faceEncodings()

# Video stream
face_locations = []
face_encodings = []
face_names = []
cnt = 0 
video_capture = cv2.VideoCapture(videoCap)
sender = DetectionSender()

while True:
    cnt += 1
    ret, frame = video_capture.read()
    if not ret:
        print("Failed reading from the video source.")
        break
    #frame = cv2.resize(frame, (0, 0), fx=0.4, fy=0.4) # In case of low video resolution comment this line. 
    frameForRecognition = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    face_locations = face_recognition.face_locations(frameForRecognition)
    face_encodings = face_recognition.face_encodings(frameForRecognition, face_locations)
    face_names = []
    # Processing video stream
    for face_encoding in face_encodings:
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding, 0.6)
        name = "Unknown"
        if True in matches:
            first_match_index = matches.index(True)
            name = known_face_names[first_match_index]
        face_names.append(name)
    sender.update(face_names)
    # Drawing areas around detected faces
   # for (top,right,bottom,left), name in zip(face_locations,face_names):
   #     cv2.rectangle(frame,(left,top),(right,bottom),(0,0,255),2)
   #     cv2.putText(frame,name, (left,top-2), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0,255,0), 1)

  #  cv2.imshow("Output", frame)

 #   if cv2.waitKey(1) == ord('q'):
 #       break

video_capture.release()
#cv2.destroyAllWindows()
sender.close()
