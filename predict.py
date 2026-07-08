import numpy as np
from PIL import Image
import tf_keras as tk

# Load the model
model = tk.models.load_model("keras_model.h5", compile=False)

# Load labels
with open("labels.txt", "r") as f:
    labels = f.read().splitlines()

# Load test image
image = Image.open("test.jpg").convert("RGB")
image = image.resize((224, 224))

# Prepare image
image = np.asarray(image)
image = (image.astype(np.float32) / 127.5) - 1
image = np.expand_dims(image, axis=0)

# Prediction
prediction = model.predict(image)
index = np.argmax(prediction)

print("Prediction:", labels[index])
print("Confidence:", prediction[0][index])