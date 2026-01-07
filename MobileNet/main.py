from tensorflow.keras.applications import MobileNetV2
import kagglehub

# Download latest version
path = kagglehub.dataset_download("./ds")

print("Path to dataset files:", path)

def create_model():
        
    base_model = MobileNetV2(include_top=False, weights='imagenet')
    base_model.trainable = False 

    model = keras.Sequential([
        layers.Input(shape=(32, 32, 3)),   
        layers.Resizing(96, 96),           
        layers.Rescaling(1./127.5, offset=-1), 
        base_model,              
        layers.GlobalAveragePooling2D(),   
        layers.Dense(43)                    
    ])

    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    return model

def eval_model():
    model.fit(X_train, y_train)

