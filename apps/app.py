from flask import Flask, render_template, request
import tensorflow as tf
from utils import preprocess_image
import os
import numpy as np

app = Flask(__name__)

# Load the trained model
model = tf.keras.models.load_model('apps/models1/blood_group_model.h5',compile=False)

# Define labels
labels = ('A+', 'A-', 'B+', 'B-', 'AB+', 'AB-', 'O+', 'O-')

# Ensure the upload directory exists
UPLOAD_FOLDER = "apps/static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/')
def index():
    """
    Render the main page.
    """
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    Handle image upload and prediction.
    """
    # Check if an image was uploaded
    if 'image' not in request.files:
        return render_template('index.html', error="No image uploaded")

    image = request.files['image']

    # Save the uploaded image
    imagepath = os.path.join(UPLOAD_FOLDER, image.filename)
    image.save(imagepath)

    # Preprocess the image
    processed_image = preprocess_image(imagepath)

     # If it's a list, convert to np.array
    if isinstance(processed_image, list):
        processed_image = np.array(processed_image)
    # Add batch dimension if missing
    if processed_image.ndim == 3:
        processed_image = np.expand_dims(processed_image, axis=0)

    # Make prediction
    prediction = model.predict(processed_image)
    blood_group = labels[prediction.argmax()]

    # Render the result
    return render_template('index.html', prediction=blood_group, image_path=imagepath,)

if __name__ == "__main__":
    app.run(debug=True)