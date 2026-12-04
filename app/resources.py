import streamlit as st

from src.model_loader import load_model, load_class_names, load_gradcam, validate_model

@st.cache_data
def get_class_names():
    return load_class_names()

@st.cache_resource(show_spinner=False)
def get_model():
   model = load_model()
   validate_model(model, get_class_names())
   return model


@st.cache_resource
def get_gradcam():
    return load_gradcam(get_model())