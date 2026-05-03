import os
import cv2
import numpy as np

def load_dataset_kaggle(base_path, img_size=128):
    images = []
    masks = []

    for patient_folder in os.listdir(base_path):
        patient_path = os.path.join(base_path, patient_folder)

        if not os.path.isdir(patient_path):
            continue

        for file in os.listdir(patient_path):

            # 👉 .tif görüntüler
            if file.endswith(".tif") and "_mask" not in file:
                img_path = os.path.join(patient_path, file)
                mask_path = os.path.join(
                    patient_path,
                    file.replace(".tif", "_mask.tif")
                )

                if not os.path.exists(mask_path):
                    continue

                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

                if img is None or mask is None:
                    continue

                img = cv2.resize(img, (img_size, img_size))
                mask = cv2.resize(mask, (img_size, img_size))

                img = img / 255.0
                mask = (mask / 255.0 > 0.5).astype(np.float32)

                images.append(img)
                masks.append(mask)

    images = np.array(images).reshape(-1, img_size, img_size, 1)
    masks = np.array(masks).reshape(-1, img_size, img_size, 1)

    print("🔥 GERÇEK X:", len(images))
    print("🔥 GERÇEK y:", len(masks))

    return images, masks
