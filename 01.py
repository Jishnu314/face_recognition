import cv2
import face_recognition
import numpy as np
import os

# --- Constants ---
KNOWN_FACES_DIR = "known_faces"
TOLERANCE = 0.6 # How strict the face matching is. Lower is more strict.
FONT = cv2.FONT_HERSHEY_DUPLEX
MODEL = "hog" # or "cnn" for more accuracy but slower performance

# --- Setup ---
# Create the directory for known faces if it doesn't exist
print("Loading known faces...")
os.makedirs(KNOWN_FACES_DIR, exist_ok=True)

known_face_encodings = []
known_face_names = []

# Load known faces from the directory
for name in os.listdir(KNOWN_FACES_DIR):
    if name.endswith(".npy"):
        filepath = os.path.join(KNOWN_FACES_DIR, name)
        encoding = np.load(filepath)
        known_face_encodings.append(encoding)
        known_face_names.append(os.path.splitext(name)[0])

print(f"Loaded {len(known_face_names)} known faces.")

# --- Main Program ---
video_capture = cv2.VideoCapture(0) # Use 0 for the default webcam

while True:
    # Grab a single frame of video
    ret, frame = video_capture.read()
    if not ret:
        print("Error: Failed to capture frame.")
        break

    # Resize frame for faster processing
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    # Convert the image from BGR color (which OpenCV uses) to RGB color
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    # Find all the faces and face encodings in the current frame
    face_locations = face_recognition.face_locations(rgb_small_frame, model=MODEL)
    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

    # Loop through each face in this frame
    for face_encoding, face_location in zip(face_encodings, face_locations):
        # See if the face is a match for the known face(s)
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding, TOLERANCE)
        name = "Unknown"

        # Use the known face with the smallest distance to the new face
        face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
        if len(face_distances) > 0:
            best_match_index = np.argmin(face_distances)
            if matches[best_match_index]:
                name = known_face_names[best_match_index]
        
        # Scale back up face locations since the frame we detected in was scaled
        top, right, bottom, left = face_location
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4

        # Draw a box around the face
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        # Draw a label with a name below the face
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 255, 0), cv2.FILLED)
        cv2.putText(frame, name, (left + 6, bottom - 6), FONT, 1.0, (255, 255, 255), 1)

    # --- UI and Controls ---
    # Display instructions on the screen
    cv2.putText(frame, "'A' to Add a Face | 'Q' to Quit", (10, 30), FONT, 0.7, (255, 255, 255), 1, cv2.LINE_AA)

    # Display the resulting image
    cv2.imshow('Real-Time Face Recognition', frame)

    # Handle key presses
    key = cv2.waitKey(1) & 0xFF

    # Press 'q' to quit
    if key == ord('q'):
        break

    # Press 'a' to add a new face
    if key == ord('a'):
        # Check if a face is detected
        if len(face_encodings) > 0:
            # We'll use the first detected face's encoding
            new_face_encoding = face_encodings[0]
            
            # Prompt for a name in the console
            name = input("Enter the name for this face: ")
            
            if name: # Ensure a name was entered
                # Save the encoding to a .npy file
                filepath = os.path.join(KNOWN_FACES_DIR, f"{name}.npy")
                np.save(filepath, new_face_encoding)
                
                # Add the new face to our in-memory lists
                known_face_encodings.append(new_face_encoding)
                known_face_names.append(name)
                print(f"Face for '{name}' added successfully!")
            else:
                print("No name entered. Aborting.")
        else:
            print("No face detected in the frame. Please look at the camera.")

# --- Cleanup ---
video_capture.release()
cv2.destroyAllWindows()