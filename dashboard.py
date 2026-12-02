import os
import random
import streamlit as st
from rag import load_and_chunk_pdf, build_vector_store

def render_dashboard():
    """Renders the home screen where users select or create chats."""
    st.title("My Learning Workspace")
    st.write("Welcome back! Select an existing study session or create a new one.")
    st.divider()

        # --- Create New Chat Section ---
    with st.expander("Create New Study Session", expanded=(len(st.session_state.saved_chats) == 0)):
        uploaded_file = st.file_uploader("Upload a PDF to start a new chat", type=["pdf"])
        
        if uploaded_file is not None:
            # NEW: Add a text input for the session name, defaulting to the filename
            default_name = uploaded_file.name.rsplit(".", 1)[0]
            session_name = st.text_input("Session Name", value=default_name)
            
            if st.button("Process & Create Chat", type="primary"):
                if not session_name.strip():
                    st.error("Please provide a name for the session.")
                else:
                    with st.spinner("Processing PDF and building knowledge base..."):
                        # Save PDF
                        save_path = os.path.join(".", uploaded_file.name)
                        with open(save_path, "wb") as f:
                            f.write(uploaded_file.getbuffer())
                        
                        # Process & Index
                        chunks = load_and_chunk_pdf(save_path)
                        collection_name = "doc_" + uploaded_file.name.replace(".", "_").replace(" ", "_")
                        build_vector_store(chunks, collection_name)
                        
                        # Create Chat Object (using session_name!)
                        new_chat = {
                            "id": str(random.randint(1000, 9999)),
                            "name": session_name,  # <-- Uses custom name
                            "collection": collection_name,
                            "filename": uploaded_file.name,
                            "chunk_count": len(chunks),
                            "messages": []
                        }
                        
                        # Save to state and switch view
                        st.session_state.saved_chats.append(new_chat)
                        st.session_state.active_chat = new_chat
                        st.session_state.messages = []
                        st.session_state.quiz_data = None
                        st.session_state.current_view = "workspace"
                        st.rerun()
    # --- Existing Chats List ---
    if st.session_state.saved_chats:
        st.subheader("Your Study Sessions")
        
        # Display as a grid of cards
        cols = st.columns(3)
        for idx, chat in enumerate(st.session_state.saved_chats):
            with cols[idx % 3]:
                with st.container(border=True):
                    st.markdown(f"### {chat['name']}")
                    st.caption(f"File: {chat['filename']}")
                    st.caption(f"Indexed Chunks: {chat['chunk_count']}")
                    
                    if st.button("Open Session", key=f"open_{chat['id']}", use_container_width=True, type="primary"):
                        st.session_state.active_chat = chat
                        st.session_state.messages = []
                        st.session_state.quiz_data = None
                        st.session_state.current_view = "workspace"
                        st.rerun()