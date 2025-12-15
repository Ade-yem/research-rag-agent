"""Streamlit application for RAG agent with document search."""

import streamlit as st
import os
from src.document_processor import process_multiple_pdfs
from src.vector_store import VectorStore

# Page configuration
st.set_page_config(
    page_title="Research RAG Agent",
    page_icon="📚",
    layout="wide"
)

# Initialize session state
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "processed_files" not in st.session_state:
    st.session_state.processed_files = []


def initialize_vector_store():
    """Initialize or get the vector store."""
    if st.session_state.vector_store is None:
        st.session_state.vector_store = VectorStore(db_path="./lancedb")
    return st.session_state.vector_store


def main():
    """Main application function."""
    st.title("📚 Research RAG Agent")
    st.markdown("Upload PDF files and search for sentences using semantic similarity.")
    
    # Sidebar for settings
    with st.sidebar:
        st.header("Settings")
        chunk_size = st.slider("Chunk Size", min_value=500, max_value=2000, value=1000, step=100)
        chunk_overlap = st.slider("Chunk Overlap", min_value=0, max_value=500, value=200, step=50)
        top_k = st.slider("Search Results (Top K)", min_value=1, max_value=20, value=5, step=1)
        
        st.divider()
        
        if st.button("Clear All Documents", type="secondary"):
            vector_store = initialize_vector_store()
            vector_store.clear()
            st.session_state.processed_files = []
            st.success("All documents cleared!")
            st.rerun()
    
    # Main content area
    tab1, tab2 = st.tabs(["📤 Upload & Process", "🔍 Search"])
    
    with tab1:
        st.header("Upload PDF Files")
        st.markdown("Upload one or more PDF files to process and index.")
        
        uploaded_files = st.file_uploader(
            "Choose PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            help="Select one or more PDF files to upload"
        )
        
        if uploaded_files:
            st.info(f"Selected {len(uploaded_files)} file(s): {', '.join([f.name for f in uploaded_files])}")
            
            if st.button("Process Files", type="primary"):
                vector_store = initialize_vector_store()
                
                with st.spinner("Processing files..."):
                    try:
                        # Process all PDF files
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
                        all_documents = []
                        for i, pdf_file in enumerate(uploaded_files):
                            status_text.text(f"Processing {pdf_file.name}... ({i+1}/{len(uploaded_files)})")
                            
                            # Process PDF
                            documents = process_multiple_pdfs(
                                [pdf_file],
                                chunk_size=chunk_size,
                                chunk_overlap=chunk_overlap
                            )
                            all_documents.extend(documents)
                            
                            progress_bar.progress((i + 1) / len(uploaded_files))
                        
                        # Add to vector store
                        status_text.text("Adding documents to vector store...")
                        vector_store.add_documents(all_documents)
                        
                        # Update processed files list
                        new_files = [f.name for f in uploaded_files if f.name not in st.session_state.processed_files]
                        st.session_state.processed_files.extend(new_files)
                        
                        progress_bar.empty()
                        status_text.empty()
                        
                        st.success(f"Successfully processed {len(uploaded_files)} file(s)! "
                                 f"Total chunks: {len(all_documents)}")
                        
                        # Show summary
                        with st.expander("Processing Summary", expanded=False):
                            st.write(f"**Files processed:** {len(uploaded_files)}")
                            st.write(f"**Total chunks created:** {len(all_documents)}")
                            st.write(f"**Chunk size:** {chunk_size} characters")
                            st.write(f"**Chunk overlap:** {chunk_overlap} characters")
                            
                            st.write("\n**Files:**")
                            for pdf_file in uploaded_files:
                                file_docs = [d for d in all_documents if d.metadata.get("filename") == pdf_file.name]
                                st.write(f"- {pdf_file.name}: {len(file_docs)} chunks")
                        
                    except Exception as e:
                        st.error(f"Error processing files: {str(e)}")
                        st.exception(e)
        
        # Show processed files
        if st.session_state.processed_files:
            st.divider()
            st.subheader("Processed Files")
            vector_store = initialize_vector_store()
            all_filenames = vector_store.get_all_filenames()
            
            if all_filenames:
                for filename in all_filenames:
                    st.write(f"✓ {filename}")
            else:
                st.write("No files processed yet.")
    
    with tab2:
        st.header("Search Documents")
        st.markdown("Enter a sentence to find which file(s) contain similar content.")
        
        # Check if vector store has documents
        vector_store = initialize_vector_store()
        all_filenames = vector_store.get_all_filenames()
        
        if not all_filenames:
            st.warning("⚠️ No documents processed yet. Please upload and process files in the 'Upload & Process' tab first.")
        else:
            st.info(f"📚 {len(all_filenames)} file(s) indexed and ready for search.")
            
            # Search input
            query = st.text_area(
                "Enter a sentence to search for:",
                height=100,
                placeholder="e.g., The results show a significant improvement in performance..."
            )
            
            if st.button("Search", type="primary") or query:
                if not query.strip():
                    st.warning("Please enter a search query.")
                else:
                    with st.spinner("Searching..."):
                        try:
                            # Perform search
                            results = vector_store.search(query, top_k=top_k)
                            
                            if results:
                                st.success(f"Found {len(results)} matching result(s)")
                                
                                # Group results by filename
                                results_by_file = {}
                                for result in results:
                                    filename = result["filename"]
                                    if filename not in results_by_file:
                                        results_by_file[filename] = []
                                    results_by_file[filename].append(result)
                                
                                # Display results grouped by file
                                for filename, file_results in results_by_file.items():
                                    with st.expander(
                                        f"📄 {filename} ({len(file_results)} match{'es' if len(file_results) > 1 else ''})",
                                        expanded=True
                                    ):
                                        for i, result in enumerate(file_results, 1):
                                            st.markdown(f"**Match {i}**")
                                            
                                            # Display metadata
                                            col1, col2 = st.columns(2)
                                            with col1:
                                                st.write(f"📑 **Page:** {result['page_number']}")
                                            with col2:
                                                if result.get('distance') is not None:
                                                    # Convert distance to similarity score (1 - distance for cosine)
                                                    similarity = max(0, 1 - result['distance'])
                                                    st.write(f"🎯 **Similarity:** {similarity:.2%}")
                                            
                                            # Display matching text
                                            st.markdown("**Context:**")
                                            st.text_area(
                                                "Matching text:",
                                                value=result['text'],
                                                height=150,
                                                key=f"{filename}_{i}",
                                                label_visibility="collapsed"
                                            )
                                            
                                            if i < len(file_results):
                                                st.divider()
                            else:
                                st.info("No matching results found. Try a different query.")
                        
                        except Exception as e:
                            st.error(f"Error during search: {str(e)}")
                            st.exception(e)


if __name__ == "__main__":
    main()

