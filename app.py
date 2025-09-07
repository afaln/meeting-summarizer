import streamlit as st
import whisper
from transformers import pipeline
import tempfile
import os
import base64

@st.cache_resource
def load_models():
    whisper_model = whisper.load_model("base")
    summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
    return whisper_model, summarizer

def get_download_link(text, filename):
    b64 = base64.b64encode(text.encode()).decode()  # encode to base64
    href = f'<a href="data:file/txt;base64,{b64}" download="{filename}">⬇️ Download {filename}</a>'
    return href

whisper_model, summarizer = load_models()

st.title("🧠 Meeting Summarizer")
st.write("Upload a meeting audio file, and get a clean, simple summary.")

uploaded_file = st.file_uploader("Upload your meeting audio file", type=["mp3", "wav", "m4a"])

summary_length = st.selectbox("Choose summary length", ["Short (~100 words)", "Medium (~300 words)", "Long (~600 words)"])
max_length_map = {
    "Short (~100 words)": 100,
    "Medium (~300 words)": 300,
    "Long (~600 words)": 600
}
max_length = max_length_map[summary_length]

if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_path = tmp_file.name

    st.info("Transcribing audio... This might take a bit.")
    result = whisper_model.transcribe(tmp_path)
    transcript = result["text"]

    st.success("Transcription done!")
    st.subheader("Full Transcript")
    st.text_area("Transcript", transcript, height=200)

    st.info("Summarizing transcript...")
    chunks = [transcript[i:i+1000] for i in range(0, len(transcript), 1000)]
    summary = ""
    for chunk in chunks:
        sum_chunk = summarizer(chunk, max_length=max_length, min_length=50, do_sample=False)[0]["summary_text"]
        summary += sum_chunk + " "

    st.success("Summary ready!")
    st.subheader("Meeting Summary")
    st.write(summary.strip())

    # Download buttons inside the upload block
    st.markdown(get_download_link(transcript, "transcript.txt"), unsafe_allow_html=True)
    st.markdown(get_download_link(summary.strip(), "summary.txt"), unsafe_allow_html=True)

    os.remove(tmp_path)
