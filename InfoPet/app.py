import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet import preprocess_input
from PIL import Image
import numpy as np

@st.cache_resource
def load_my_model():
    return load_model("doc_coy_model.h5")

def InfoPet():
    col1, col2, col3 = st.columns([0.25, 1.75, 0.25])

    with col2:
        st.text("")
        st.text("")
        st.text("")
        test_image = st.file_uploader("Upload the photo of your pet here! 🐶🐱", type=["jpg", "jpeg", "png"])

        if test_image is not None:
            image = Image.open(test_image)
            st.image(image, caption="Uploaded Image", use_container_width=True)

            model = load_my_model()

            img = image.resize((128, 128))
            img_array = tf.keras.preprocessing.image.img_to_array(img)
            img_array = np.clip(img_array, 0.0, 255.0)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = preprocess_input(img_array)

            class_names = ['Cat', 'Dog']
            prediction = model.predict(img_array)
            predicted_class = class_names[np.argmax(prediction)]
            confidence = float(np.max(prediction) * 100)

            st.markdown(f"### Prediction: **{predicted_class}**")
            st.markdown(f"### 🐾 Predicted: **{predicted_class}** ({confidence:.2f}% confidence)")

    if st.button('Home'):
        st.session_state.page = 'Home'
        


def get_started():
    description = """
    <div style='text-align: center; font-size: 16px; line-height: 1.6;'>
        🐾 <strong>InfoPet – A Pet Information Companion</strong><br><br>
        InfoPet is a simple and interactive web app that provides quick and helpful information about pets.
        Whether you're a new pet owner or a lifelong animal lover, InfoPet offers an accessible way to learn about pet breeds, care tips, feeding guidelines, and more — all from a clean and fun interface.<br><br>
        Built using Python and Streamlit, this app is designed for speed, simplicity, and cuteness. 🐶🐱
    </div>
    """
    st.markdown(description, unsafe_allow_html=True)


    st.text(" ")
    st.text(" ")

    if st.button("Get Started"):
        st.session_state.page = 'InfoPet'


def main():
    if 'page' not in st.session_state:
        st.session_state.page = 'Home'


    st.markdown(
        """
        <div style='text-align: center;'>
            <h1 style='color: #FFFFFF; font-family: "Comic Sans MS", cursive, sans-serif;'>
                🐱 INFO<span style='color: #00FA9A;'>PET 🐶</span>
            </h1>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Inject CSS to center all Streamlit buttons
    st.markdown(
        """
        <style>
        div.stButton > button:first-child {
            display: block;
            margin: auto;
            background-color: #00FA9A;
            color: white;
            padding: 10px 20px;
            font-size: 16px;
            border: none;
            border-radius: 8px;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

    st.text(" ")
    st.text(" ")
    st.text(" ")

    if st.session_state.page == 'Home':
        get_started()
    elif st.session_state.page == 'InfoPet':
        InfoPet()

if __name__ == '__main__':
    main()
