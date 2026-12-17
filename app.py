"""Run: streamlit run app.py"""
import streamlit as st
from src.router import load_model, predict_ticket

st.title("Support Ticket Router")
EXAMPLES = ["I was charged twice for my subscription.",
            "The password reset link keeps expiring.",
            "The app crashes every time I upload a photo."]
choice = st.selectbox("Example tickets", [""] + EXAMPLES)
text = st.text_area("Ticket text", value=choice, height=120)
if st.button("Route Ticket"):
    try:
        label, ranked = predict_ticket(load_model(), text)
        st.success(f"Suggested team: {label}")
        for name, p in ranked:
            st.write(f"{name}: {p:.1%}")
    except ValueError as e:
        st.warning(str(e))
