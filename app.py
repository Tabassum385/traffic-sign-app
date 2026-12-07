import streamlit as st

import views

st.set_page_config(page_title="Traffic Sign Recognition", page_icon="🚦", layout="wide")

# Session state used across pages
st.session_state.setdefault("result", None)
st.session_state.setdefault("history", [])
st.session_state.setdefault("reset_count", 0)

pages = [
    st.Page(views.home_page, title="Home", icon="🏠", default=True),
    st.Page(views.predict_page, title="Predict", icon="🔮"),
    st.Page(views.comparison_page, title="ML vs. DL Comparison", icon="⚖️"),
    st.Page(views.performance_page, title="Model Performance", icon="📊"),
    st.Page(views.gallery_page, title="Traffic Sign Gallery", icon="🖼️"),
    st.Page(views.about_page, title="About Project", icon="ℹ️"),
]

navigation = st.navigation(pages)
navigation.run()
