import streamlit as st

st.write(f"Streamlit version: {st.__version__}")

with st.expander("Test Expander"):
    st.write("Does this show keyboard_double_arrow_right?")

st.button("Test Button")