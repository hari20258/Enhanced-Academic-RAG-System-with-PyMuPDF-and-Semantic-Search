import os
import pandas as pd
import PyPDF2
import faiss
import numpy as np
from typing import List, Dict, Any
import traceback
from dotenv import load_dotenv
import requests
import json

# Load environment variables
load_dotenv()

class OllamaAcademicRAG:
    def __init__(self):
        # Use a simple embedding approach without sentence-transformers
        self.documents = []
        self.embeddings = None
        self.index = None
        self.index_path = "ollama_faiss_index"
        
        # Ollama setup
        self.ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        self.model_name = os.getenv("OLLAMA_MODEL", "llama3.2:1b")
        
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text from PDF file"""
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                text = ""
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
                return text
        except Exception as e:
            print(f"Error reading PDF {pdf_path}: {e}")
            return ""

    def extract_text_from_excel(self, excel_path: str) -> List[str]:
        """Extract structured text from Excel file"""
        try:
            df = pd.read_excel(excel_path)
            structured_texts = []
            
            for _, row in df.iterrows():
                row_text = f"Course: {row.get('Course Name', 'N/A')} ({row.get('Course Code', 'N/A')}). "
                row_text += f"Schedule: {row.get('Day', 'N/A')} from {row.get('Start Time', 'N/A')} to {row.get('End Time', 'N/A')}. "
                row_text += f"Location: {row.get('Location', 'N/A')}. "
                row_text += f"Instructor: {row.get('Instructor', 'N/A')}."
                structured_texts.append(row_text)
                
            return structured_texts
        except Exception as e:
            print(f"Error reading Excel {excel_path}: {e}")
            return []

    def chunk_text(self, text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
        """Split text into chunks"""
        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            chunks.append(chunk)
            start = end - overlap
        return chunks

    def simple_embedding(self, text: str) -> np.ndarray:
        """Create simple TF-IDF like embedding"""
        # Simple word frequency based embedding
        words = text.lower().split()
        word_freq = {}
        for word in words:
            word_freq[word] = word_freq.get(word, 0) + 1
        
        # Create a simple vector (this is very basic, but works without external dependencies)
        vocab = sorted(set(words))[:100]  # Use top 100 words
        vector = np.zeros(100)
        for i, word in enumerate(vocab):
            if i < 100:
                vector[i] = word_freq.get(word, 0)
        
        return vector / (np.linalg.norm(vector) + 1e-8)  # Normalize

    def load_documents(self):
        """Load all academic documents"""
        print("Loading academic documents...")
        
        # Process Course Catalogue PDF ONLY
        catalog_path = "Course Catalogue_AY 2025-26 Sem 1.pdf"
        if os.path.exists(catalog_path):
            print(f"Processing course catalogue PDF: {catalog_path}")
            text = self.extract_text_from_pdf(catalog_path)
            if text.strip():
                chunks = self.chunk_text(text)
                for i, chunk in enumerate(chunks):
                    self.documents.append({
                        'content': chunk,  # Use raw PDF content without prefix
                        'source': 'course_catalogue_pdf',
                        'chunk_id': i,
                        'type': 'catalog'
                    })
                print(f"Added {len(chunks)} chunks from course catalogue PDF")
            else:
                print("Warning: No text extracted from PDF")
        else:
            print(f"Error: Course catalogue PDF not found at {catalog_path}")
        
        # Skip other documents - only process PDF
        
        print(f"Total documents loaded: {len(self.documents)}")

    def create_embeddings(self):
        """Create simple embeddings for all documents"""
        if not self.documents:
            print("No documents to embed")
            return
            
        print("Creating simple embeddings...")
        all_embeddings = []
        
        for i, doc in enumerate(self.documents):
            embedding = self.simple_embedding(doc['content'])
            all_embeddings.append(embedding)
            if (i + 1) % 50 == 0:
                print(f"Processed {i + 1}/{len(self.documents)} documents")
        
        self.embeddings = np.array(all_embeddings)
        print(f"Created embeddings with shape: {self.embeddings.shape}")

    def create_index(self):
        """Create FAISS index"""
        if self.embeddings is None:
            print("No embeddings available")
            return
            
        print("Creating FAISS index...")
        dimension = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity
        
        # Normalize embeddings for cosine similarity
        embeddings_copy = self.embeddings.astype(np.float32)
        faiss.normalize_L2(embeddings_copy)
        self.index.add(embeddings_copy)
        print(f"Index created with {self.index.ntotal} vectors")

    def save_index(self):
        """Save FAISS index and documents"""
        if self.index is None:
            print("No index to save")
            return
            
        print(f"Saving index to {self.index_path}")
        os.makedirs(self.index_path, exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, f"{self.index_path}/index.faiss")
        
        # Save documents and embeddings
        import pickle
        with open(f"{self.index_path}/documents.pkl", 'wb') as f:
            pickle.dump(self.documents, f)
        with open(f"{self.index_path}/embeddings.pkl", 'wb') as f:
            pickle.dump(self.embeddings, f)
        
        print("Index saved successfully")

    def load_index(self):
        """Load FAISS index and documents"""
        if not os.path.exists(f"{self.index_path}/index.faiss"):
            print("No saved index found")
            return False
            
        print(f"Loading index from {self.index_path}")
        
        # Load FAISS index
        self.index = faiss.read_index(f"{self.index_path}/index.faiss")
        
        # Load documents and embeddings
        import pickle
        with open(f"{self.index_path}/documents.pkl", 'rb') as f:
            self.documents = pickle.load(f)
        with open(f"{self.index_path}/embeddings.pkl", 'rb') as f:
            self.embeddings = pickle.load(f)
        
        print(f"Loaded index with {len(self.documents)} documents")
        return True

    def search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """Search for relevant documents"""
        if self.index is None:
            print("Index not available")
            return []
            
        # Encode query using simple embedding
        query_embedding = self.simple_embedding(query).reshape(1, -1).astype(np.float32)
        faiss.normalize_L2(query_embedding)
        
        # Search
        scores, indices = self.index.search(query_embedding, k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.documents):
                result = self.documents[idx].copy()
                result['score'] = float(score)
                results.append(result)
        
        return results

    def is_academic_query(self, query: str) -> bool:
        """Check if query is academic-related"""
        academic_keywords = [
            'course', 'class', 'book', 'textbook', 'schedule', 'timetable', 'credit',
            'professor', 'instructor', 'syllabus', 'exam', 'assignment', 'lecture',
            'lab', 'tutorial', 'semester', 'grade', 'prerequisite', 'cse', 'math',
            'engineering', 'calculus', 'physics', 'chemistry', 'biology',
            # Computer Science & Technology terms
            'computer', 'programming', 'software', 'algorithm', 'data', 'machine',
            'artificial', 'intelligence', 'vision', 'learning', 'deep', 'neural',
            'network', 'database', 'web', 'mobile', 'app', 'development', 'coding',
            'python', 'java', 'javascript', 'html', 'css', 'react', 'node',
            # Engineering & Science terms
            'mechanical', 'electrical', 'civil', 'chemical', 'aerospace', 'biomedical',
            'statistics', 'linear', 'algebra', 'discrete', 'probability', 'geometry',
            # General academic terms
            'study', 'learn', 'education', 'academic', 'university', 'college',
            'degree', 'major', 'minor', 'elective', 'core', 'requirement'
        ]
        
        query_lower = query.lower()
        return any(keyword in query_lower for keyword in academic_keywords)

    def generate_answer_ollama(self, query: str, context: str) -> str:
        """Generate answer using Ollama"""
        try:
            prompt = f"""You are an academic assistant for a university. Your role is to help students with questions about courses, books, and timetables.

IMPORTANT RULES:
- Only answer questions related to university courses, books, and timetables
- Base your answers ONLY on the provided context
- If the answer is not in the context, clearly state that you cannot answer the question
- Do not hallucinate or provide information outside the scope of the provided documents
- Be concise and helpful in your responses
- Always cite the source when possible (course code, document name, etc.)

Context: {context}

Question: {query}

Answer:"""

            payload = {
                "model": self.model_name,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.3,
                    "num_predict": 500
                }
            }
            
            response = requests.post(
                f"{self.ollama_host}/api/generate",
                json=payload,
                timeout=60
            )
            
            if response.status_code == 200:
                result = response.json()
                return result.get("response", "").strip()
            else:
                print(f"Ollama API error: {response.status_code}")
                return f"Based on the available information: {context[:300]}..."
        
        except Exception as e:
            print(f"Error generating answer with Ollama: {e}")
            return f"I apologize, but I encountered an error while processing your question. Based on the available information: {context[:200]}..."

    def answer_query(self, query: str) -> Dict[str, Any]:
        """Answer a user query"""
        # Check if academic query
        if not self.is_academic_query(query):
            return {
                "query": query,
                "answer": "I am an academic assistant and can only answer questions related to your university's courses, books, and timetable.",
                "sources": [],
                "context": []
            }
        
        # Search for relevant documents
        results = self.search(query, k=5)
        
        if not results:
            return {
                "query": query,
                "answer": "I couldn't find relevant information to answer your question. Please try rephrasing or ask about courses, books, or timetables.",
                "sources": [],
                "context": []
            }
        
        # Create context from results
        context_parts = []
        sources = set()
        
        for result in results:
            context_parts.append(result['content'])
            sources.add(result['source'])
        
        context = "\n\n".join(context_parts)
        
        # Generate answer using Ollama
        answer = self.generate_answer_ollama(query, context)
        
        return {
            "query": query,
            "answer": answer,
            "sources": list(sources),
            "context": context_parts
        }

    def setup(self):
        """Setup the RAG system"""
        # Try to load existing index
        if self.load_index():
            print("Using existing index")
            return True
        
        # Create new index
        print("Creating new index...")
        self.load_documents()
        if not self.documents:
            print("No documents loaded")
            return False
            
        self.create_embeddings()
        self.create_index()
        self.save_index()
        return True

# Global instance
rag_system = OllamaAcademicRAG()

def initialize_rag():
    """Initialize the RAG system"""
    return rag_system.setup()

def process_query(query: str) -> Dict[str, Any]:
    """Process a query using the RAG system"""
    return rag_system.answer_query(query)

# Test the system
if __name__ == "__main__":
    print("Testing Ollama Academic RAG system...")
    
    if initialize_rag():
        print("\nRAG system initialized successfully!")
        
        test_queries = [
            "When is my Data Structures class?",
            "What books are required for Machine Learning?",
            "What is the capital of France?",  # Should be rejected
            "What courses are on Monday?"
        ]
        
        for query in test_queries:
            print(f"\nQuery: {query}")
            result = process_query(query)
            print(f"Answer: {result['answer']}")
            print(f"Sources: {result['sources']}")
            print("-" * 50)
    else:
        print("Failed to initialize RAG system")
