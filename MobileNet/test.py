import tensorflow as tf
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
# Importujemy gotową aplikację (model)
from tensorflow.keras.applications import MobileNetV2

def prepare_data_for_mobilenet():
    fm = tf.keras.datasets.fashion_mnist
    (train_images, train_labels), (test_images, test_labels) = fm.load_data()
    
    train_images = train_images.astype('float32') / 255.0
    test_images = test_images.astype('float32') / 255.0

    # Najpierw dodajemy wymiar kanału (28, 28, 1)
    train_images = train_images.reshape((-1, 28, 28, 1))
    test_images = test_images.reshape((-1, 28, 28, 1))
    
    # --- HACK NA KOLORY ---
    # MobileNet chce 3 kanałów. My mamy 1.
    # Kopiujemy ten jeden kanał 3 razy wzdłuż ostatniej osi.
    # Kształt zmienia się z (..., 28, 28, 1) na (..., 28, 28, 3)
    print("Konwertuję na fałszywe RGB...")
    train_images_rgb = np.repeat(train_images, 3, axis=-1)
    test_images_rgb = np.repeat(test_images, 3, axis=-1)
    print(f"Nowy kształt danych: {train_images_rgb.shape}")

    return train_images_rgb, test_images_rgb, train_labels, test_labels

def build_mobilenet_model():
    # 1. Definiujemy wejście - teraz to 3 kanały!
    inputs = keras.Input(shape=(28, 28, 3))

    # 2. --- HACK NA ROZMIAR ---
    # Powiększamy z 28x28 do 32x32 (minimum dla MobileNetV2)
    x = layers.Resizing(32, 32)(inputs)
    
    # 3. Ładujemy potwora (MobileNetV2)
    # include_top=False -> ODUNAMY GŁOWĘ. Wyrzucamy ostatnią warstwę, 
    # która klasyfikuje 1000 obiektów z ImageNet. Chcemy tylko "ciało" sieci.
    # weights='imagenet' -> Ładujemy wiedzę zdobytą na ImageNet.
    base_model = MobileNetV2(input_shape=(32, 32, 3),
                             include_top=False, 
                             weights='imagenet')
    
    # Opcjonalnie: "Zamrażamy" wiedzę MobileNeta.
    # Dzięki temu podczas treningu nie zepsujemy tego, czego nauczył się na ImageNet.
    base_model.trainable = True
    
    # Przepuszczamy nasze powiększone dane przez MobileNeta
    x = base_model(x, training=False)
    
    # 4. Dodajemy naszą własną "głowę" do klasyfikacji
    # GlobalAveragePooling2D to nowoczesny zamiennik Flatten
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)  # Trochę regularyzacji nie zaszkodzi
    
    # Nasza ostateczna warstwa dla 10 klas ubrań
    outputs = layers.Dense(10)(x)
    
    # Składamy to w całość
    model = keras.Model(inputs, outputs)

    model.compile(
        optimizer='adam',
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=['accuracy'],
    )
    return model

# --- Uruchomienie ---
# 1. Przygotuj dane (to chwilę potrwa przez kopiowanie kanałów)
X_train, X_test, y_train, y_test = prepare_data_for_mobilenet()

# 2. Zbuduj model
model = build_mobilenet_model()
model.summary() # Zobacz w konsoli, jaki to gigant!

# 3. Trenuj (wystarczy kilka epok, bo on już dużo umie)
print("\n--- Start treningu MobileNetV2 ---")
# Używamy mniejszego batch_size, bo model jest duży i zajmuje dużo VRAMu
history = model.fit(X_train, y_train, epochs=20, batch_size=32, validation_split=0.1)

# 4. Testuj
test_loss, test_acc = model.evaluate(X_test, y_test)
print(f'\nTest accuracy (MobileNetV2): {test_acc:.4f}')