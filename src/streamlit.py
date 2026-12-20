import streamlit as st


def main():
    st.set_page_config(
        page_title="Dashboard Degradación de Fragata",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    page = st.navigation([
        st.Page("dashboard/exploracion.py", title="Exploración de datos", default=True),
        st.Page("dashboard/entrenamiento.py", title="Entrenamiento y evaluación de modelos"),
        st.Page("dashboard/inferencia.py", title="Inferencia del modelo"),
    ])
    page.run()


main()
