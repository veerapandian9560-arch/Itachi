# -------------------
# Imports
# -------------------
import streamlit as st
import fitz  # PyMuPDF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# -------------------
# Config
# -------------------
st.set_page_config(page_title="StudyMate - Offline PDF Q&A", layout="wide")

# --- Custom CSS ---
st.markdown("""
<style>
.stApp { background-color: #CBC3E3; color: black; }
h1,h2,h3,h4,h5,h6,p,li,label,span,div { color: black !important; }
.stButton>button { width: 100%; background-color: #6f42c1; color: white; font-weight: bold; border-radius: 8px; height: 3em; }
.stButton>button:hover { background-color: #5a32a3; color: #fff; }
section[data-testid="stSidebar"] .stButton>button { color: white !important; }
</style>
""", unsafe_allow_html=True)

# -------------------
# Session state
# -------------------
if "users" not in st.session_state:
    st.session_state.users = {}
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.user = None
if "page" not in st.session_state:
    st.session_state.page = "index"
if "pdf_texts" not in st.session_state:
    st.session_state.pdf_texts = []
if "vectorizer" not in st.session_state:
    st.session_state.vectorizer = None
    st.session_state.tfidf_matrix = None

# -------------------
# Helpers
# -------------------
def extract_text_from_pdf(uploaded_file):
    text = ""
    doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    for page in doc:
        text += page.get_text("text") + "\n"
    return text

def split_text(text, chunk_size=500):
    """Split long text into smaller chunks for better search."""
    return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

def build_tfidf(chunks):
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(chunks)
    return vectorizer, tfidf_matrix

def search_pdf(question, vectorizer, tfidf_matrix, chunks, top_k=3):
    question_vec = vectorizer.transform([question])
    sims = cosine_similarity(question_vec, tfidf_matrix).flatten()
    top_indices = sims.argsort()[::-1][:top_k]
    results = [chunks[i] for i in top_indices]
    return results
# -------------------
# Pages
# -------------------
def signup_page():
    st.markdown("<h1 style='text-align:center;'>📝 Sign Up</h1>", unsafe_allow_html=True)
    with st.form("signup_form"):
        name = st.text_input("👤 Name")
        email = st.text_input("📧 Email")
        password = st.text_input("🔒 Password", type="password")
        submit = st.form_submit_button("Sign Up")
    if submit:
        if email in st.session_state.users:
            st.error("❌ Email already registered. Try logging in.")
        elif not email or not password:
            st.error("⚠️ Please fill all fields.")
        else:
            st.session_state.users[email] = {"password": password, "name": name}
            st.success("✅ Registration successful! Please log in.")
            st.session_state.page = "login"
            st.experimental_rerun()
    if st.button("⬅️ Back to Home"):
        st.session_state.page = "index"
        st.experimental_rerun()

def login_page():
    st.markdown("<h1 style='text-align:center;'>🔐 Login</h1>", unsafe_allow_html=True)
    with st.form("login_form"):
        email = st.text_input("📧 Email")
        password = st.text_input("🔒 Password", type="password")
        submit = st.form_submit_button("Login")
    if submit:
        if email in st.session_state.users and st.session_state.users[email]["password"] == password:
            st.session_state.logged_in = True
            st.session_state.user = st.session_state.users[email]["name"]
            st.session_state.page = "index"
            st.success(f"✅ Welcome, {st.session_state.user}!")
            st.experimental_rerun()
        else:
            st.error("❌ Invalid email or password")
    if st.button("⬅️ Back to Home"):
        st.session_state.page = "index"
        st.experimental_rerun()

def index_page():
    st.title("📘 StudyMate")
    st.markdown("Welcome to **StudyMate** — your offline PDF Q&A study buddy!")

    # Sidebar
    with st.sidebar:
        if st.session_state.logged_in:
            st.success(f"Logged in as: {st.session_state.user}")
            if st.button("🚪 Logout"):
                st.session_state.logged_in = False
                st.session_state.user = None
                st.experimental_rerun()
        else:
            if st.button("🔐 Login"):
                st.session_state.page = "login"
                st.experimental_rerun()
            if st.button("📝 Sign Up"):
                st.session_state.page = "signup"
                st.experimental_rerun()

    # Homepage sections
    st.header("🌟 Why StudyMate?")
    st.markdown("""
    - **Search PDFs offline**
    - **Understand content quickly**
    - **Organize your study materials**
    """)

    st.header("⚙️ How It Works")
    st.markdown("""
    1. Upload PDFs.
    2. StudyMate indexes the text.
    3. Ask questions and get relevant content.
    """)

    st.header("🚀 Try It Now")
    if st.session_state.logged_in:
        uploaded_files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
        if uploaded_files:
            texts = [extract_text_from_pdf(pdf) for pdf in uploaded_files]
            st.session_state.pdf_texts = texts
            st.session_state.vectorizer, st.session_state.tfidf_matrix = build_tfidf(texts)
            st.success("✅ PDFs processed!")

        if st.session_state.vectorizer and st.session_state.tfidf_matrix is not None:
            question = st.text_input("Ask a question about your PDFs")
            if st.button("Search") and question.strip():
                results = search_pdf(
                    question, st.session_state.vectorizer, st.session_state.tfidf_matrix, st.session_state.pdf_texts
                )
                st.subheader("💬 Search Results")
                for i, r in enumerate(results, 1):
                    st.write(f"**Result {i}:** {r[:500]}...")  # first 500 chars
    else:
        st.info("⚠️ Please login or sign up to upload PDFs and search.")

    # Testimonials
    st.header("💬 What Students Say")
    st.markdown("""
    > “StudyMate made revising my semester so much faster!” — Priya  
    > “Finally, a tool that reads my notes for me!” — Arjun
    """)


    # Contact
    st.header("📩 Contact")
    st.markdown("""
    📞 **Phone:** +91-98765-43210  
    📧 **Email:** [mukesh911@gmail.com](mailto:mukesh911@gmail.com)  
    🌐 **Follow Us:**  
    - [🌎 Website](https://www.studymate.com)  
    - [🐦 Twitter](https://twitter.com/studymate)  
    - [💼 LinkedIn](https://www.linkedin.com/company/studymate)  
    - [📘 Facebook](https://www.facebook.com/studymate)  
    - [📸 Instagram](https://www.instagram.com/studymate)  
    """)
    st.markdown("---")
    st.caption("© 2025 StudyMate. Built with ❤️ for students and professionals. | Version 1.0")
# -------------------
# Router
# -------------------
if st.session_state.page == "login":
    login_page()
elif st.session_state.page == "signup":
    signup_page()
else:
    index_page()
