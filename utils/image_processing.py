import cv2
import os
from PIL import Image

def save_and_resize(image_file, save_path, width=300):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    img = Image.open(image_file)
    w_percent = (width / float(img.size[0]))
    h_size = int((float(img.size[1]) * float(w_percent)))
    img = img.resize((width, h_size), Image.Resampling.LANCZOS)
    img.save(save_path)
    return save_path
