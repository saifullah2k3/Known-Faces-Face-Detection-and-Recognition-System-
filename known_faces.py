import face_recognition
import pickle
import os

# Define known face images and their names
face_images = {
    "Uneeb Ullah\nSp22-Bcs-120": r"C:\Users\UNEEB\Desktop\known_faces\uneeb.jpg",
    "Barack Obama": r"C:\Users\UNEEB\Desktop\known_faces\k.jpg",
    # Add more names and image paths as needed
}

def encode_faces(face_images):
    encodings = []
    names = []
    
    for name, image_path in face_images.items():
        if not os.path.isfile(image_path):
            print(f"File not found: {image_path}")
            continue
        
        image = face_recognition.load_image_file(image_path)
        encoding = face_recognition.face_encodings(image)
        
        if encoding:
            encodings.append(encoding[0])
            names.append(name)
        else:
            print(f"No faces found in image: {image_path}")
    
    return encodings, names

# Create encodings and names
known_face_encodings, known_face_names = encode_faces(face_images)

# Save the encodings and names to a .pkl file
with open(r'C:\Users\UNEEB\Desktop\known_faces.pkl', 'wb') as f:
    pickle.dump(known_face_encodings, f)
    pickle.dump(known_face_names, f)

print("Face encodings and names saved to known_faces.pkl")
