import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
from load_data import load_dataset_kaggle
from sklearn.model_selection import train_test_split

X, y = load_dataset_kaggle("static/kaggle_3m")

X = X.astype("float32")
y = y.astype("float32")

print("Toplam görüntü:", X.shape)
print("Toplam maske:", y.shape)

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("X_val:", X_val.shape)
print("y_val:", y_val.shape)



print("Eğitim görüntüleri:", X_train.shape)
print("Doğrulama görüntüleri:", X_val.shape)

def unet_model(input_size=(128, 128, 1)):
    inputs = layers.Input(input_size)

    # Encoder
    c1 = layers.Conv2D(16, (3,3), activation='relu', padding='same')(inputs)
    c1 = layers.Conv2D(16, (3,3), activation='relu', padding='same')(c1)
    p1 = layers.MaxPooling2D((2,2))(c1)

    c2 = layers.Conv2D(32, (3,3), activation='relu', padding='same')(p1)
    c2 = layers.Conv2D(32, (3,3), activation='relu', padding='same')(c2)
    p2 = layers.MaxPooling2D((2,2))(c2)

    c3 = layers.Conv2D(64, (3,3), activation='relu', padding='same')(p2)
    c3 = layers.Conv2D(64, (3,3), activation='relu', padding='same')(c3)
    p3 = layers.MaxPooling2D((2,2))(c3)

    c4 = layers.Conv2D(128, (3,3), activation='relu', padding='same')(p3)
    c4 = layers.Conv2D(128, (3,3), activation='relu', padding='same')(c4)
    p4 = layers.MaxPooling2D((2,2))(c4)

    # Bottleneck
    c5 = layers.Conv2D(256, (3,3), activation='relu', padding='same')(p4)
    c5 = layers.Conv2D(256, (3,3), activation='relu', padding='same')(c5)

    # Decoder
    u6 = layers.Conv2DTranspose(128, (2,2), strides=(2,2), padding='same')(c5)
    u6 = layers.concatenate([u6, c4])
    c6 = layers.Conv2D(128, (3,3), activation='relu', padding='same')(u6)
    c6 = layers.Conv2D(128, (3,3), activation='relu', padding='same')(c6)

    u7 = layers.Conv2DTranspose(64, (2,2), strides=(2,2), padding='same')(c6)
    u7 = layers.concatenate([u7, c3])
    c7 = layers.Conv2D(64, (3,3), activation='relu', padding='same')(u7)
    c7 = layers.Conv2D(64, (3,3), activation='relu', padding='same')(c7)

    u8 = layers.Conv2DTranspose(32, (2,2), strides=(2,2), padding='same')(c7)
    u8 = layers.concatenate([u8, c2])
    c8 = layers.Conv2D(32, (3,3), activation='relu', padding='same')(u8)
    c8 = layers.Conv2D(32, (3,3), activation='relu', padding='same')(c8)

    u9 = layers.Conv2DTranspose(16, (2,2), strides=(2,2), padding='same')(c8)
    u9 = layers.concatenate([u9, c1])
    c9 = layers.Conv2D(16, (3,3), activation='relu', padding='same')(u9)
    c9 = layers.Conv2D(16, (3,3), activation='relu', padding='same')(c9)

    # Output
    outputs = layers.Conv2D(1, (1,1), activation='sigmoid')(c9)

    model = models.Model(inputs=[inputs], outputs=[outputs])
    return model


model = unet_model()
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()  # Modelin yapısını ekranda görebilirsin


history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    batch_size=8,  # küçük dataset için uygundur
    epochs=20      # istersen daha fazla da yapabilirsin
)

# MODELI KAYDET
model.save("unet_model.h5")
print("✅ Model kaydedildi: unet_model.h5")


#CTRL S YAPTIM , TEKRAR ÇALIŞTIRICAKSIN VE EPOCHLARI TEKRAR İNDİRİCEK BURDA KALDIN UNUTMA.

