import tensorflow as tf
n, u = tf.keras.applications.mobilenet_v2, tf.keras.utils

model = n.MobileNetV2(weights="imagenet")
img = u.img_to_array(u.load_img(input("Enter image path: "), target_size=(224, 224)))
p = model.predict(n.preprocess_input(img[None]), verbose=0)

print("Detected:", n.decode_predictions(p, 1)[0][0][1])
print("Result:", "Dog" if p[0, 151:269].sum() > p[0, 281:294].sum() else "Cat")
