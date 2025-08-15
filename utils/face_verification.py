import face_recognition

def verify_faces(img_path_1, img_path_2):
    try:
        img1 = face_recognition.load_image_file(img_path_1)
        img2 = face_recognition.load_image_file(img_path_2)

        enc1 = face_recognition.face_encodings(img1)[0]
        enc2 = face_recognition.face_encodings(img2)[0]

        results = face_recognition.compare_faces([enc1], enc2)
        return results[0]  # True if match, False if not
    except IndexError:
        return None  # No face detected
