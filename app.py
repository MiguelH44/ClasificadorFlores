
import streamlit as st
import joblib
import numpy as np

# Load the pre-trained model and label encoder
# Assuming these files are in the same directory as the Streamlit app
try:
    mlp_model = joblib.load('mlp_model.joblib')
except FileNotFoundError:
    st.error("Error: 'mlp_model.joblib' not found. Please ensure the model file is in the same directory.")
    st.stop()

st.title('Flower Species Predictor')
st.write('Enter the measurements of the flower to predict its species.')

# Input fields for the features
sepal_length = st.number_input('Sepal Length (cm)', min_value=0.0, max_value=10.0, value=5.0, step=0.1)
sepal_width = st.number_input('Sepal Width (cm)', min_value=0.0, max_value=10.0, value=3.0, step=0.1)
petal_length = st.number_input('Petal Length (cm)', min_value=0.0, max_value=10.0, value=4.0, step=0.1)
petal_width = st.number_input('Petal Width (cm)', min_value=0.0, max_value=10.0, value=1.5, step=0.1)

# Prediction button
if st.button('Predict Species'):
    # Prepare the input data for prediction
    flower_features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

    # Make a prediction
    predicted_species_name = mlp_model.predict(flower_features)

    st.success(f'The predicted flower species is: **{predicted_species_name[0]}**')

# Optional: Display a warning about feature names if applicable
# This warning was observed in the Colab notebook execution
st.markdown(
    """
    <small>_Note: A warning about feature names might appear in the console. 
    This is usually harmless for predictions as long as the feature order is consistent._</small>
    """, unsafe_allow_html=True
)
