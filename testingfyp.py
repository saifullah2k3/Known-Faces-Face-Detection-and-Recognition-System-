import cv2
import numpy as np
import face_recognition
import pickle
import os

# Load YOLO model
net = cv2.dnn.readNet(r"C:\Users\Saifullah\Downloads\yolov3.weights", r"C:\Users\Saifullah\Downloads\yolov3.cfg")
layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]

# Load class names
with open(r"C:\Users\Saifullah\Downloads\coco.names", "r") as f:
    classes = [line.strip() for line in f.readlines()]

# Load known face encodings and names from a file
with open(r'C:\Users\Saifullah\Desktop\known_faces\known_faces.pkl', 'rb') as f:
    known_face_encodings = pickle.load(f)
    known_face_names = pickle.load(f)

# Initialize some variables
recognized_faces = {}
clicked_name = None

def show_details(name):
    """Display details for the clicked name."""
    details = {
        "Safi \nSp22-Bcs-": "Name Safi\nSemester: 8-C\nReg_No: Sp22-Bcs-120\nCnic: \nPhone: ",
        "Barack Obama": "Name: Barack Obama\nTitle: Former President of the USA"
    }

    detail_text = details.get(name, "No details available")

    # Create a blank image for details
    detail_img = np.zeros((200, 400, 3), dtype=np.uint8)
    y0, dy = 30, 30

    for i, line in enumerate(detail_text.split('\n')):
        y = y0 + i * dy
        cv2.putText(detail_img, line, (10, y), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1)

    cv2.imshow("Details", detail_img)

def on_mouse_click(event, x, y, flags, param):
    global clicked_name
    if event == cv2.EVENT_LBUTTONDOWN:
        for name, (top, right, bottom, left) in recognized_faces.items():
            if left < x < right and top < y < bottom:
                clicked_name = name
                show_details(clicked_name)
                break

cv2.namedWindow('Security Frame')
cv2.setMouseCallback('Security Frame', on_mouse_click)

# Get a reference to webcam #0 (the default one)
video_capture = cv2.VideoCapture(0)

while True:
    # Grab a single frame of video
    ret, frame = video_capture.read()
    
    if not ret:
        print("Failed to grab frame")
        break

    height, width, channels = frame.shape

    # Temporary dictionary to store recognized faces in the current frame
    current_frame_faces = {}

    # Detecting objects with YOLO
    blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
    net.setInput(blob)
    outs = net.forward(output_layers)

    class_ids = []
    confidences = []
    boxes = []

    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > 0.5 and classes[class_id] == 'person':
                # Object detected
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)

                # Rectangle coordinates
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)

                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)

    for i in indexes.flatten():
        x, y, w, h = boxes[i]
        # Ensure the coordinates are within the image dimensions
        if y >= 0 and x >= 0 and y + h <= height and x + w <= width:
            # Extract the face region from the frame
            face_region = frame[y:y + h, x:x + w]
            rgb_face = cv2.cvtColor(face_region, cv2.COLOR_BGR2RGB)

            # Perform face recognition
            face_encodings = face_recognition.face_encodings(rgb_face)

            if face_encodings:
                face_encoding = face_encodings[0]
                matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
                name = "Unknown"

                if known_face_encodings:
                    face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
                    if face_distances.size > 0:
                        best_match_index = np.argmin(face_distances)
                        if matches[best_match_index]:
                            name = known_face_names[best_match_index]
                            current_frame_faces[name] = (y, x + w, y + h, x)  # Save the location

    # Update the recognized_faces dictionary with the faces from the current frame
    recognized_faces = current_frame_faces

    # Display the results
    for name, (top, right, bottom, left) in recognized_faces.items():
        # Draw a box around the face
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 205), 2)

        # Draw a label with a name below the face
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 0, 255), cv2.FILLED)
        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(frame, name, (left + 6, bottom - 6), font, 0.7, (255, 255, 255), 1)

    # Display the resulting image
    cv2.imshow('Security Frame', frame)

    # Hit 'q' on the keyboard to quit!
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release handle to the webcam and close windows
video_capture.release()
cv2.destroyAllWindows()