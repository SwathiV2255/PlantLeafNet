
import streamlit as st
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import cv2
from PIL import Image

st.set_page_config(
    page_title="PlantLeafNet",
    page_icon="🌿",
    layout="wide"
)

# Load model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "models/efficientnetb0_final.keras",
        compile=False
    )

model = load_model()

# Class names
class_names = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry___healthy",
    "Cherry___Powdery_mildew",
    "Corn___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn___Common_rust",
    "Corn___healthy",
    "Corn___Northern_Leaf_Blight",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___healthy",
    "Potato___Late_blight",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy"
]

# Build Grad-CAM model
@st.cache_resource
def build_grad_model(_model):

    backbone = _model.get_layer("efficientnetb0")

    grad_model = tf.keras.Model(
        inputs=_model.input,
        outputs=[
            backbone.get_layer("top_conv").output,
            _model.output
        ]
    )

    return grad_model

grad_model = build_grad_model(model)


# Grad-CAM function
def generate_gradcam(image):

    image_batch = tf.expand_dims(image, axis=0)

    with tf.GradientTape() as tape:

        conv_features, predictions = grad_model(
            image_batch,
            training=False
        )

        predicted_class = tf.argmax(predictions[0])

        loss = predictions[:, predicted_class]

    gradients = tape.gradient(loss, conv_features)

    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    conv_features = conv_features[0]

    heatmap = tf.reduce_sum(
        conv_features * pooled_gradients,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + 1e-8
    )

    return heatmap.numpy()


# Application UI
st.title("🌿 PlantLeafNet")
st.subheader("Plant Disease Detection Using Deep Learning")

st.write(
    "Upload a plant leaf image to identify its possible disease "
    "using the EfficientNetB0 model."
)

threshold = st.slider(
    "Confidence Threshold",
    0.0,
    1.0,
    0.70,
    0.05
)

uploaded_file = st.file_uploader(
    "Upload a leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Leaf Image",
        width=350
    )

    if st.button("Predict Disease"):

        image_resized = image.resize((224, 224))

        image_array = np.array(
            image_resized,
            dtype=np.float32
        )

        image_batch = np.expand_dims(image_array, axis=0)

        predictions = model.predict(
            image_batch,
            verbose=0
        )[0]

        predicted_index = int(np.argmax(predictions))

        confidence = float(predictions[predicted_index])

        predicted_class = class_names[predicted_index]

        st.divider()
        st.subheader("Prediction Result")

        if confidence >= threshold:

            plant, disease = predicted_class.split("___", 1)

            st.success("Prediction completed!")

            st.write("**Plant:**", plant)
            st.write(
                "**Predicted Disease:**",
                disease.replace("_", " ")
            )

        else:

            st.warning(
                "Low confidence prediction. "
                "Please upload a clearer leaf image."
            )

        st.metric(
            "Confidence Score",
            f"{confidence * 100:.2f}%"
        )

        # Grad-CAM explanation
        st.divider()
        st.subheader("🔍 Grad-CAM Visual Explanation")

        heatmap = generate_gradcam(image_batch[0])

        heatmap = cv2.resize(
            heatmap,
            (224, 224)
        )

        original_array = np.array(image_resized)

        fig, ax = plt.subplots(figsize=(7, 6))

        ax.imshow(original_array)
        ax.imshow(
            heatmap,
            cmap="jet",
            alpha=0.4
        )

        ax.axis("off")
        ax.set_title("Grad-CAM Heatmap")

        st.pyplot(fig)
        plt.close(fig)

        st.info(
            "The heatmap highlights image regions that contributed "
            "to the model's prediction. It is a visual explanation, "
            "not a confirmation of the disease."
        )
