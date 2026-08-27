import cv2
import os

# Folder containing extracted frames
input_folder = "frames"

# Folder where cropped faces will be saved
output_folder = "faces"

# Create output folder
os.makedirs(output_folder, exist_ok=True)

# Load OpenCV's pre-trained face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Count
frames_processed = 0
faces_found = 0

# Process every frame
for filename in sorted(os.listdir(input_folder)):

    if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    image_path = os.path.join(input_folder, filename)

    # Read image
    image = cv2.imread(image_path)

    if image is None:
        print("Could not read:", filename)
        continue

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(50, 50)
    )

    frames_processed += 1

    print(f"{filename}: {len(faces)} face(s) detected")

    # Save every detected face
    for face_number, (x, y, w, h) in enumerate(faces):

        face = image[y:y+h, x:x+w]

        output_name = (
            f"{os.path.splitext(filename)[0]}"
            f"_face_{face_number + 1}.jpg"
        )

        output_path = os.path.join(
            output_folder,
            output_name
        )

        cv2.imwrite(output_path, face)

        faces_found += 1

print()
print("Face detection completed!")
print("Frames processed:", frames_processed)
print("Faces detected:", faces_found)