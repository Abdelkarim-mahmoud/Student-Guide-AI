
import os
import streamlit as st

# Load API credentials
import os
import streamlit as st

for key in [
    "CLOUDFLARE_ACCOUNT_ID",
    "CLOUDFLARE_API_TOKEN",
    "GROQ_API_KEY"
]:
    if key in st.secrets:
        os.environ[key] = st.secrets[key]

import rag_backend

st.set_page_config(
    page_title="Student Guide AI",
    page_icon="🎓",
    layout="wide"
)

# ================= CUSTOM CSS =================

st.markdown("""
<style>
.stApp {
    background-color: #090909;
    color: #eeeeee;
}

[data-testid="stSidebar"] {
    background-color: #111111;
    border-right: 1px solid #b89535;
}

h1, h2, h3 {
    color: #f2c94c !important;
}

.hero {
    border: 1px solid #c5a13b;
    border-radius: 22px;
    padding: 35px;
    background: linear-gradient(120deg, #171717, #090909);
    margin-bottom: 35px;
}

.hero h1 {
    color: #f5c842;
    font-size: 36px;
}

.hero p {
    color: #dddddd;
    font-size: 16px;
}

.section-title {
    color: #f5c842;
    font-size: 27px;
    font-weight: bold;
    margin-bottom: 20px;
}

div.stButton > button {
    background-color: #242019;
    color: #f5c842;
    border: 1px solid #c5a13b;
    border-radius: 12px;
    min-height: 55px;
    font-weight: bold;
    width: 100%;
}

div.stButton > button:hover {
    background-color: #3a3020;
    color: #ffffff;
    border-color: #f5c842;
}

[data-testid="stChatMessage"] {
    background-color: #171717;
    border: 1px solid #393020;
    border-radius: 15px;
    padding: 15px;
}

[data-testid="stChatInput"] {
    border: 1px solid #c5a13b;
    border-radius: 12px;
}

hr {
    border-color: #49402c;
}

</style>
""", unsafe_allow_html=True)


# ================= SESSION STATE =================

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


# ================= SIDEBAR =================

with st.sidebar:

    st.markdown(
        "<h2>🎓 Student Guide AI</h2>",
        unsafe_allow_html=True
    )

    st.caption("Your intelligent university learning companion")

    st.markdown("---")

    if st.button("➕ New Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.pending_question = None
        st.rerun()

    st.markdown("---")

    st.markdown("### About")

    st.write(
        "An AI-powered educational assistant that answers "
        "questions using uploaded university materials."
    )

    st.markdown("---")

    st.markdown("### Model Information")

    st.write("**Model:** Llama 3.3 70B")
    st.write("**Provider:** Cloudflare Workers AI")
    st.write("**Framework:** LangChain")
    st.write("**Vector Database:** ChromaDB")
    st.write("**Retrieval:** Hybrid Search (Semantic + BM25)")
    st.write("**Interface:** Streamlit")

    st.markdown("---")

    st.caption("Powered by Student Guide AI")


# ================= MAIN HEADER =================

st.markdown("""
<div class="hero">
    <h1>🎓 Student Guide AI</h1>
    <p>
    Your AI assistant for university courses, learning,
    and academic materials.
    </p>
</div>
""", unsafe_allow_html=True)


# ================= TOPICS =================

if not st.session_state.chat_history:

    st.markdown(
        '<div class="section-title">💡 Explore Topics</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("🧠 Deep Learning"):
            st.session_state.pending_question = (
                "Explain the main concepts of Deep Learning."
            )
            st.rerun()

    with col2:
        if st.button("📊 Business Intelligence"):
            st.session_state.pending_question = (
                "What is Business Intelligence?"
            )
            st.rerun()

    with col3:
        if st.button("🔎 Information Retrieval"):
            st.session_state.pending_question = (
                "Explain Information Retrieval."
            )
            st.rerun()


# ================= CHAT HISTORY =================

for message in st.session_state.chat_history:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("📚 Sources"):
                for source in message["sources"]:
                    st.write(
                        f"**File:** {source['source']}  \n"
                        f"**Page:** {source['page']}"
                    )


# ================= CHAT INPUT =================

question = st.chat_input(
    "Ask me about your university materials..."
)

if question:
    st.session_state.pending_question = question


# ================= GENERATE ANSWER =================

if st.session_state.pending_question:

    question = st.session_state.pending_question
    st.session_state.pending_question = None

    st.session_state.chat_history.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Searching university materials..."):

            try:
                result = rag_backend.ask_university_assistant(
                    question,
                    st.session_state.chat_history[:-1]
                )

                answer = result["answer"]
                sources = result.get("sources", [])

                st.markdown(answer)

                if sources:
                    with st.expander("📚 Sources"):
                        for source in sources:
                            st.write(
                                f"**File:** {source['source']}  \n"
                                f"**Page:** {source['page']}"
                            )

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as e:
                st.error(f"An error occurred: {e}")

    st.rerun()
