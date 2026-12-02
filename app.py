import random
import os
import streamlit as st
from streamlit_pdf_viewer import pdf_viewer
from langchain_core.documents import Document
from rag import (
    get_vector_store,
    retrieve,
    generate_answer,
    generate_quiz_json,
    get_youtube_recommendations
)
from dashboard import render_dashboard
import re
from gtts import gTTS
import io

# ==========================================
# 1. Page Setup & Global State
# ==========================================
st.set_page_config(page_title="RAG Learning Assistant", layout="wide")

if "current_view" not in st.session_state:
    st.session_state.current_view = "dashboard"
if "saved_chats" not in st.session_state:
    st.session_state.saved_chats = [] 
if "active_chat" not in st.session_state:
    st.session_state.active_chat = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "quiz_data" not in st.session_state:
    st.session_state.quiz_data = None
if "quiz_submitted" not in st.session_state:
    st.session_state.quiz_submitted = False
if "quiz_score" not in st.session_state:
    st.session_state.quiz_score = 0

# NEW: State to track the PDF page and which tab is active
if "pdf_page" not in st.session_state:
    st.session_state.pdf_page = 1
if "active_tab" not in st.session_state:
    st.session_state.active_tab = "Chat Tutor"

# ==========================================
# 2. Global CSS
# ==========================================
st.markdown(
    """
    <style>
        [data-testid="stChatInput"] {
            position: fixed !important;
            bottom: 20px !important;
            left: calc(var(--sidebar-width, 21rem) + 3rem) !important; 
            right: 3rem !important;
            width: auto !important;
            z-index: 9999 !important;
        }
        [data-testid="collapsedControl"] ~ .main [data-testid="stChatInput"] {
            left: 3rem !important;
        }
        .main .block-container {
            padding-bottom: 100px !important;
        }
    </style>
    """,
    unsafe_allow_html=True
)

def generate_audio(text: str):
    """Cleans text and generates an audio bytes object."""
    # Remove citations like [1] or [1, 2] so the audio doesn't read them
    clean_text = re.sub(r'\[\d+(?:,\s*\d+)*\]', '', text)
    
    # Remove markdown formatting (like ** or *)
    clean_text = clean_text.replace('*', '').replace('#', '')
    
    # Generate audio
    tts = gTTS(text=clean_text, lang='en', slow=False)
    audio_bytes = io.BytesIO()
    tts.write_to_fp(audio_bytes)
    return audio_bytes.getvalue()

# ==========================================
# 3. Routing
# ==========================================
if st.session_state.current_view == "dashboard":
    render_dashboard()

elif st.session_state.current_view == "workspace" and st.session_state.active_chat is not None:
    chat = st.session_state.active_chat
    
    # Top bar
    col1, col2 = st.columns([1, 8])
    with col1:
        if st.button("← Back"):
            st.session_state.current_view = "dashboard"
            st.session_state.pdf_page = 1 # Reset page on back
            st.rerun()
    with col2:
        st.title(f"{chat['name']}")

    st.session_state.messages = chat["messages"]
    # Sidebar
    with st.sidebar:
        st.header("Session Info")
        new_name = st.text_input("Rename Session", value=chat["name"])
        if new_name != chat["name"]:
            if st.button("Save Name", type="primary", use_container_width=True):
                st.session_state.active_chat["name"] = new_name
                for i, c in enumerate(st.session_state.saved_chats):
                    if c["id"] == chat["id"]:
                        st.session_state.saved_chats[i]["name"] = new_name
                        break
                st.rerun()

        st.divider()
        st.header("Display Settings")
        font_size_option = st.selectbox(
            "Font Size",
            ["Small (14px)", "Normal (16px)", "Large (20px)", "Extra Large (24px)"],
            index=1
        )
        size_mapping = {
            "Small (14px)": "14px", "Normal (16px)": "16px", 
            "Large (20px)": "20px", "Extra Large (24px)": "24px"
        }
        selected_px = size_mapping[font_size_option]
        
        st.markdown(
            f"""
            <style>
                [data-testid="stChatMessageContent"] p, [data-testid="stChatMessageContent"] li,
                [data-testid="stMarkdownContainer"] p, .stRadio label p {{
                    font-size: {selected_px} !important;
                }}
            </style>
            """,
            unsafe_allow_html=True
        )

        st.divider()
        st.header("Chat Settings")
        level = st.selectbox("Explanation Level", ["Beginner", "Intermediate", "Expert"], index=1)
        socratic = st.toggle("Socratic Mode", value=False)

        st.divider()
        st.header("Quiz Generator")
        quiz_num = st.slider("Number of questions", 3, 10, 5)
        quiz_diff = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"], index=1)
        
        if st.button("Generate Quiz", type="secondary", use_container_width=True):
            with st.spinner("Generating quiz..."):
                vs = get_vector_store(chat['collection'])
                all_docs = vs.get() 
                
                if all_docs and 'documents' in all_docs:
                    sample_texts = random.sample(all_docs['documents'], min(quiz_num * 2, len(all_docs['documents'])))
                    fake_contexts = [(Document(page_content=text, metadata={}), 0.0) for text in sample_texts]
                    
                    st.session_state.quiz_data = generate_quiz_json(fake_contexts, quiz_num, quiz_diff)
                    st.session_state.quiz_submitted = False
                    st.session_state.quiz_score = 0
                    st.rerun()

        st.divider()
        if st.button("Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # ==========================================
    # Main Area (3 Tabs)
    # ==========================================
    tab1, tab2, tab3 = st.tabs(["Chat Tutor", "Quiz", "Source PDF"])

    with tab1:
        for idx, msg in enumerate(st.session_state.messages):
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

                if msg["role"] == "assistant":
                    if st.button("Listen to this", key=f"audio_hist_{idx}"):
                        with st.spinner("Generating audio..."):
                            audio_data = generate_audio(msg["content"])
                            st.audio(audio_data, format="audio/mp3")

                
                # If this is an assistant message and it has videos, render them
                if msg["role"] == "assistant" and "videos" in msg and msg["videos"]:
                    with st.expander("Watch Relevant Videos", expanded=False):
                        for vid in msg["videos"]:
                            col1, col2 = st.columns([1, 3])
                            with col1:
                                st.image(vid["thumbnail"], use_container_width=True)
                            with col2:
                                st.markdown(f"**[{vid['title']}]({vid['link']})**")
                                st.caption(f"Channel: {vid['channel']} | Duration: {vid['duration']}")
                            st.divider()

                # If this is an assistant message and it has contexts, render the sources
                if msg["role"] == "assistant" and "contexts" in msg:
                    with st.expander("Retrieved sources"):
                        for i, (doc, score) in enumerate(msg["contexts"], start=1):
                            page = doc.metadata.get("page", 0)
                            col_a, col_b = st.columns([1, 4])
                            with col_a:
                                if st.button(f"Go to Page {page + 1}", key=f"btn_{idx}_{i}"):
                                    st.session_state.pdf_page = page + 1
                                    st.rerun()
                            with col_b:
                                st.markdown(f"**[{i}]** - distance: `{round(score, 3)}`")
                            st.text(doc.page_content[:300])
                            st.divider()

        # 2. Handle new user input
        user_input = st.chat_input(f"Ask a question about {chat['name']}...")
        if user_input:
            # Display and save user message
            st.session_state.messages.append({"role": "user", "content": user_input})
            with st.chat_message("user"):
                st.markdown(user_input)

            # Generate and display assistant response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    vs = get_vector_store(chat['collection'])
                    contexts = retrieve(vs, user_input, k=4)
                    answer = generate_answer(
                        question=user_input, 
                        contexts=contexts, 
                        chat_history=st.session_state.messages, 
                        level=level, 
                        socratic=socratic
                    )
                    # NEW: Fetch YouTube videos
                    videos = get_youtube_recommendations(user_input)
                
                st.markdown(answer)

                if st.button("Listen to this", key="audio_new"):
                    with st.spinner("Generating audio..."):
                        audio_data = generate_audio(answer)
                        st.audio(audio_data, format="audio/mp3")

                # NEW: Display YouTube Videos (if any were found)
                if videos:
                    with st.expander("Watch Relevant Videos", expanded=False):
                        for vid in videos:
                            col1, col2 = st.columns([1, 3])
                            with col1:
                                st.image(vid["thumbnail"], use_container_width=True)
                            with col2:
                                st.markdown(f"**[{vid['title']}]({vid['link']})**")
                                st.caption(f"Channel: {vid['channel']} | Duration: {vid['duration']}")
                            st.divider()

                # Display sources
                with st.expander("Retrieved sources", expanded=True):
                    for i, (doc, score) in enumerate(contexts, start=1):
                        page = doc.metadata.get("page", 0)
                        col_a, col_b = st.columns([1, 4])
                        with col_a:
                            if st.button(f"Go to Page {page + 1}", key=f"new_btn_{i}"):
                                st.session_state.pdf_page = page + 1
                                st.rerun()
                        with col_b:
                            st.markdown(f"**[{i}]** - distance: `{round(score, 3)}`")
                        st.text(doc.page_content[:300])
                        st.divider()

            # Save assistant message, contexts, AND videos to history
            st.session_state.messages.append({
                "role": "assistant", 
                "content": answer,
                "contexts": contexts,
                "videos": videos # <--- Save videos to history
            })
            
            # Update the main saved_chats list
            for c in st.session_state.saved_chats:
                if c["id"] == chat["id"]:
                    c["messages"] = st.session_state.messages
                    break
                    
            st.rerun()
    # --- TAB 2: QUIZ ---
    with tab2:
        if not st.session_state.quiz_data:
            st.info("Use the sidebar to generate a quiz.")
        else:
            st.subheader("Knowledge Check")
            
            with st.form("quiz_form"):
                user_answers = []
                for i, q in enumerate(st.session_state.quiz_data):
                    st.markdown(f"**Q{i+1}: {q['question']}**")
                    choice = st.radio(
                        f"Select an answer for Q{i+1}:", 
                        options=q["options"], 
                        key=f"q_{i}",
                        index=None
                    )
                    user_answers.append(choice)
                    st.write("---")
                
                submitted = st.form_submit_button("Submit Answers", type="primary")

            if submitted:
                if None in user_answers:
                    st.warning("Please answer all questions before submitting.")
                else:
                    score = 0
                    for i, q in enumerate(st.session_state.quiz_data):
                        correct_idx = q["correct_answer_index"]
                        correct_text = q["options"][correct_idx]
                        if user_answers[i] == correct_text:
                            score += 1
                    
                    st.session_state.quiz_score = score
                    st.session_state.quiz_submitted = True
                    st.rerun()

            if st.session_state.quiz_submitted:
                st.success(f"You scored **{st.session_state.quiz_score} out of {len(st.session_state.quiz_data)}**!")
                
                with st.expander("Review Answers", expanded=True):
                    for i, q in enumerate(st.session_state.quiz_data):
                        correct_idx = q["correct_answer_index"]
                        correct_text = q["options"][correct_idx]
                        
                        st.markdown(f"**Q{i+1}: {q['question']}**")
                        st.markdown(f"Correct Answer: **{correct_text}**")
                        st.write("")
                
                if st.button("Take a New Quiz"):
                    st.session_state.quiz_data = None
                    st.session_state.quiz_submitted = False
                    st.rerun()

    # --- TAB 3: PDF VIEWER ---
    with tab3:
        # Use the saved PDF filename from the chat object
        pdf_path = chat["filename"]
        
        if os.path.exists(pdf_path):
            st.info(f"Viewing: {pdf_path} | Jumped to Page: {st.session_state.pdf_page}")
            
            # Render the PDF
            pdf_viewer(
                pdf_path,
                width=1000, # Adjust width as needed
                height=800, # Adjust height as needed
                scroll_to_page=st.session_state.pdf_page
            )
        else:
            st.error("PDF file not found in the local directory. It may have been moved or deleted.")