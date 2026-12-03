from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
from tensorflow.keras.utils import load_img, img_to_array

model = MobileNetV2(weights="imagenet")

img = img_to_array(load_img(input("Enter image path: "), target_size=(224, 224)))
p = model.predict(preprocess_input(img[None]), verbose=0)

print("Detected:", decode_predictions(p, 1)[0][0][1])
print("Result:", "Dog" if p[0, 151:269].sum() > p[0, 281:294].sum() else "Cat")
