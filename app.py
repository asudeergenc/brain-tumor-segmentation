import os
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
from PIL import Image
import numpy as np
import cv2

# TensorFlow/Keras import (model varsa)
try:
    from tensorflow.keras.models import load_model
    MODEL_AVAILABLE = True
except ImportError:
    MODEL_AVAILABLE = False

app = Flask(__name__)

# Upload klasörü
UPLOAD_FOLDER = os.path.join("static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'tif', 'tiff'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Model yükleme
model = None
if MODEL_AVAILABLE:
    try:
        print(">>> MODEL YÜKLENİYOR...")
        model = load_model("unet_model.h5")
        print(">>> MODEL YÜKLENDİ")
    except Exception as e:
        print(f"Model yüklenemedi: {e}")
        MODEL_AVAILABLE = False
else:
    print(">>> TensorFlow bulunamadı, demo modu aktif.")

# Görüntü ön işleme
def preprocess(img):
    img = cv2.resize(img, (128, 128))
    img = img / 255.0
    img = np.expand_dims(img, axis=-1)  # (128,128,1)
    img = np.expand_dims(img, axis=0)   # (1,128,128,1)
    return img

@app.route("/", methods=["GET", "POST"])
def index():
    uploaded_image = None
    segmented_image = None

    if request.method == "POST":
        file = request.files.get("file")

        if not file or file.filename == "":
            return "Lütfen bir dosya seçin.", 400

        if not allowed_file(file.filename):
            return "Sadece png/jpg/jpeg/tif/tiff dosyaları destekleniyor.", 400

        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)

        # TIF/TIFF ise PIL ile açıp PNG’ye çevir
        if filename.lower().endswith(('.tif', '.tiff')):
            img = Image.open(file).convert('L')
            filename = filename.rsplit('.', 1)[0] + '.png'
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            img.save(filepath)
            img = np.array(img)
        else:
            file.save(filepath)
            img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)

        if img is None:
            return "Görüntü okunamadı.", 400

        uploaded_image = f"uploads/{filename}"

        # Segmentasyon
        input_img = preprocess(img)

        if MODEL_AVAILABLE and model:
            pred = model.predict(input_img)[0, :, :, 0]
            mask = (pred > 0.7).astype(np.uint8) * 255
        else:
            # Demo maskesi: merkezde kırmızı daire
            mask = np.zeros((128, 128), dtype=np.uint8)
            cv2.circle(mask, (64, 64), 30, 255, -1)

        # Morph işlemleri
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # En büyük konturu al
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            mask_clean = np.zeros_like(mask)
            cv2.drawContours(mask_clean, [largest], -1, 255, -1)
            mask = mask_clean

        # Overlay
        img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        mask_resized = cv2.resize(mask, (img.shape[1], img.shape[0]))
        img_color[mask_resized == 255] = [0, 0, 255]  # kırmızı tümör

        result_name = "segmented_" + filename
        result_path = os.path.join(app.config["UPLOAD_FOLDER"], result_name)
        cv2.imwrite(result_path, img_color)

        segmented_image = f"uploads/{result_name}"

    return render_template(
        "index.html",
        uploaded_image=uploaded_image,
        segmented_image=segmented_image
    )

if __name__ == "__main__":
    print(">>> FLASK BAŞLATILIYOR")
    app.run(host="127.0.0.1", port=5000, debug=True, threaded=True)
