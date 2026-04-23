import streamlit as st
from transformers import pipeline, MarianMTModel, MarianTokenizer

st.set_page_config(page_title="Aplikacja NLP", page_icon="🌐", layout="centered")

st.title("🌐 Aplikacja NLP")
st.subheader("Narzędzia do przetwarzania języka naturalnego")

st.info(
    """
    **Instrukcja:**
    Wybierz jedną z dostępnych opcji z listy poniżej, wpisz tekst i kliknij przycisk,
    aby uzyskać wynik analizy.

    - **Wydźwięk emocjonalny** – analizuje, czy tekst jest pozytywny, czy negatywny *(tylko angielski)*
    - **Tłumaczenie EN → DE** – tłumaczy tekst z języka angielskiego na język niemiecki
    """
)

st.divider()

option = st.selectbox(
    "Wybierz opcję:",
    [
        "Wydźwięk emocjonalny tekstu (eng)",
        "Tłumaczenie: angielski → niemiecki",
    ],
)

if option == "Wydźwięk emocjonalny tekstu (eng)":
    st.subheader("Analiza wydźwięku emocjonalnego")
    text = st.text_area(
        "Wpisz tekst w języku angielskim:",
        placeholder="np. I love this product!",
    )

    if st.button("Analizuj"):
        if text.strip():
            with st.spinner("Analizuję tekst..."):
                try:
                    classifier = pipeline("sentiment-analysis")
                    answer = classifier(text)
                    label = answer[0]["label"]
                    score = answer[0]["score"]
                    if label == "POSITIVE":
                        st.success(f"Wydźwięk: POZYTYWNY (pewność: {score:.1%})")
                    else:
                        st.error(f"Wydźwięk: NEGATYWNY (pewność: {score:.1%})")
                except Exception as e:
                    st.error(f"Wystąpił błąd: {e}")
        else:
            st.warning("Proszę wpisać tekst przed analizą.")

elif option == "Tłumaczenie: angielski → niemiecki":
    st.subheader("Tłumaczenie EN → DE")
    text = st.text_area(
        "Wpisz tekst w języku angielskim:",
        placeholder="np. Hello, how are you?",
    )

    if st.button("Przetłumacz"):
        if text.strip():
            with st.spinner("Tłumaczę tekst..."):
                try:
                    model_name = "Helsinki-NLP/opus-mt-en-de"
                    tokenizer = MarianTokenizer.from_pretrained(model_name)
                    model = MarianMTModel.from_pretrained(model_name)
                    inputs = tokenizer(text, return_tensors="pt", padding=True)
                    translated_tokens = model.generate(**inputs)
                    translated = tokenizer.decode(translated_tokens[0], skip_special_tokens=True)
                    st.success("Tłumaczenie zakończone!")
                    st.write("**Wynik:**")
                    st.info(translated)
                except Exception as e:
                    st.error(f"Wystąpił błąd podczas tłumaczenia: {e}")
        else:
            st.warning("Proszę wpisać tekst przed tłumaczeniem.")

st.divider()
st.caption("Nr indeksu: s28486")
