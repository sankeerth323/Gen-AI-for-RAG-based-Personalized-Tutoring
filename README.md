# Gen AI for RAG-Based Personalized Tutoring

An intelligent, multi-modal Retrieval-Augmented Generation (RAG) assistant designed for personalized learning. Users can upload their own study materials (PDFs) and interact with an AI that adapts to their cognitive level, provides verified citations, generates quizzes, and suggests supplementary video content.

## Core Features
- Context-Aware Q&A: Answers are strictly grounded in the uploaded PDF, complete with inline citations (e.g., [1]).
- Adaptive Explanations: Toggle between Beginner, Intermediate, and Expert modes to change the tone and complexity of the AI's response.
- Socratic Mode: Instead of giving the answer directly, the AI guides the student with hints and questions.
- Interactive Quizzes: Auto-generates multiple-choice quizzes based on the text, with automatic grading.
- Multi-Modal Delivery: Includes text-to-speech (TTS) for audio learning and YouTube recommendations for video explanations.
- Source Verification: Embedded PDF viewer that jumps directly to the page cited in the chat.

## System Architecture
- Frontend: Streamlit (Multi-session dashboard, chat interface, quiz UI).
- Orchestration: LangChain.
- LLM: Google Gemini Flash.
- Embeddings: HuggingFace all-MiniLM-L6-v2.
- Vector Database: ChromaDB (Persistent local storage).
- External APIs: YouTube Data API v3, gTTS.

## How to Run Locally

1. Clone the repository:
   git clone https://github.com/YOUR-USERNAME/YOUR-REPO-NAME.git
   cd YOUR-REPO-NAME

2. Create a virtual environment and install dependencies:
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   pip install -r requirements.txt

3. Set up environment variables:
   Create a .env file in the root directory and add your API keys:
   GOOGLE_API_KEY=your_gemini_api_key
   YOUTUBE_API_KEY=your_youtube_data_api_key

4. Run the application:
   streamlit run app.py

## Author
[Your Name] - [Your University/Institution]
Implementation Paper: Generative AI for RAG-Based Personalized Learning
