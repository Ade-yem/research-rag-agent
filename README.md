# Research RAG Agent

A Retrieval-Augmented Generation (RAG) agent for research write-ups that allows you to upload multiple PDF files and search for sentences using semantic similarity. Built with Streamlit, LangChain, and LanceDB.

## Features

- 📤 **Multiple PDF Upload**: Upload and process multiple PDF files simultaneously
- 🔍 **Semantic Search**: Find which file(s) contain sentences similar to your query using embeddings
- 📄 **Page Tracking**: Results show the exact page number where matches are found
- 📚 **Context Display**: View the full context around matching sentences
- 🎯 **Similarity Scores**: See how closely each match relates to your query

## Setup

### Prerequisites

- Python 3.8 or higher
- pip

### Installation

1. Clone the repository:

```bash
git clone <repository-url>
cd research-rag-agent
```

2. Create a virtual environment (recommended):

```bash
python -m venv env
source env/bin/activate  # On Windows: env\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. (Optional) Set up environment variables:
   - Create a `.env` file in the root directory
   - Add your OpenAI API key if you want to use OpenAI embeddings:
     ```
     OPENAI_API_KEY=your_openai_api_key_here
     ```
   - If no OpenAI API key is provided, the system will automatically use HuggingFace sentence-transformers (all-MiniLM-L6-v2) as a fallback

## Usage

1. Start the Streamlit application:

```bash
streamlit run app.py
```

2. The application will open in your browser at `http://localhost:8501`

3. **Upload & Process Tab**:

   - Click "Choose PDF files" and select one or more PDF files
   - Adjust chunk size and overlap settings if needed (in the sidebar)
   - Click "Process Files" to extract text, create chunks, and generate embeddings
   - Wait for processing to complete

4. **Search Tab**:
   - Enter a sentence or phrase you want to find in your documents
   - Click "Search" or press Enter
   - View results grouped by file, showing:
     - Filename
     - Page number
     - Matching text with context
     - Similarity score

## Configuration

### Embedding Models

- **OpenAI** (default if API key provided): Uses `text-embedding-ada-002`
- **HuggingFace** (fallback): Uses `sentence-transformers/all-MiniLM-L6-v2`

### Chunking Settings

- **Chunk Size**: Default 1000 characters (adjustable in sidebar)
- **Chunk Overlap**: Default 200 characters (adjustable in sidebar)

### Search Settings

- **Top K Results**: Default 5 matches (adjustable in sidebar)

## Project Structure

```
research-rag-agent/
├── app.py                    # Main Streamlit application
├── src/
│   ├── __init__.py
│   ├── document_processor.py # PDF extraction and chunking
│   └── vector_store.py       # LanceDB integration and search
├── requirements.txt          # Python dependencies
├── .env                      # Environment variables (create this)
└── README.md                 # This file
```

## Technologies

- **Streamlit**: Web interface
- **LangChain**: Document processing and embeddings
- **LanceDB**: Vector database for storing embeddings
- **pypdf**: PDF text extraction
- **OpenAI / HuggingFace**: Embedding generation

## Notes

- The LanceDB database is stored in the `./lancedb` directory
- Processed documents persist across sessions
- Use the "Clear All Documents" button in the sidebar to reset the database
- The first run may take longer as it downloads the embedding model (if using HuggingFace)

## License

See LICENSE file for details.
