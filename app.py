from flask import Flask, render_template, request, jsonify
import face_recognition
import numpy as np
import os
from werkzeug.utils import secure_filename

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/verify", methods=["POST"])
def verify():
    try:
        ref_image = request.files.get("refImage")
        live_image = request.files.get("liveImage")

        if not ref_image or not live_image:
            return jsonify({"error": "Both reference and live images are required"}), 400

        # Save reference image
        ref_filename = secure_filename(ref_image.filename)
        ref_path = os.path.join(app.config["UPLOAD_FOLDER"], ref_filename)
        ref_image.save(ref_path)

        # Save live image
        live_filename = secure_filename(live_image.filename)
        live_path = os.path.join(app.config["UPLOAD_FOLDER"], live_filename)
        live_image.save(live_path)

        # Load and encode reference image
        ref_img_data = face_recognition.load_image_file(ref_path)
        ref_encodings = face_recognition.face_encodings(ref_img_data)

        # Load and encode live image
        live_img_data = face_recognition.load_image_file(live_path)
        live_encodings = face_recognition.face_encodings(live_img_data)

        if len(ref_encodings) == 0 or len(live_encodings) == 0:
            return jsonify({"error": "No face detected in one or both images"}), 400

        # Compare faces
        results = face_recognition.compare_faces([ref_encodings[0]], live_encodings[0])
        match = results[0]

        return jsonify({"match": bool(match)})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)
