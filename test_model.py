import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

model = load_model("unet_model.h5")
print("✅ Model yüklendi")

img_path = r"C:\Users\ASUDE\Desktop\flask_app\static\kaggle_3m\TCGA_CS_4944_20010208\TCGA_CS_4944_20010208_11.tif"

img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

print(img is None)

# 1️⃣ Resmi UNet input boyutuna göre yeniden boyutlandır
img_resized = cv2.resize(img, (128, 128))  # UNet inputun 128x128 ise
img_resized = img_resized / 255.0          # normalize et
img_resized = np.expand_dims(img_resized, axis=-1)  # (128,128,1)
img_resized = np.expand_dims(img_resized, axis=0)   # (1,128,128,1) -> batch

# 2️⃣ Model ile tahmin
pred = model.predict(img_resized)

# 3️⃣ Tahmini maske olarak binarize et
pred_mask = (pred[0, :, :, 0] > 0.5).astype(np.uint8)

# 4️⃣ Görselleştir
plt.figure(figsize=(10,5))
plt.subplot(1,2,1)
plt.title("Original")
plt.imshow(img, cmap='gray')
plt.subplot(1,2,2)
plt.title("Predicted Mask")
plt.imshow(pred_mask, cmap='gray')
plt.show()

