import os
import fitz  # pymupdf - better PDF extraction
import faiss
import numpy as np
from typing import List, Dict, Any, Optional
import traceback
from dotenv import load_dotenv
import requests
import json
import re
from sentence_transformers import SentenceTransformer

# Load environment variables
load_dotenv()

class EnhancedAcademicRAG:
    def __init__(self):
        self.documents = []  # Will store structured course objects
        self.embeddings = None
        self.index = None
        self.index_path = "enhanced_faiss_index"
        
        # Ollama setup
        self.ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        self.model_name = os.getenv("OLLAMA_MODEL", "llama3.2:1b")
        
        # Initialize semantic embeddings - use sentence-transformers
        try:
            self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
            self.embedding_type = "sentence_transformers"
            print("Using sentence-transformers embeddings")
        except Exception as e:
            print(f"Error loading sentence-transformers: {e}")
            self.embedding_model = None
            self.embedding_type = "ollama"

    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text from PDF using pymupdf for better reliability"""
        try:
            doc = fitz.open(pdf_path)
            text = "\n".join([page.get_text("text") for page in doc])
            doc.close()
            return text
        except Exception as e:
            print(f"Error reading PDF {pdf_path}: {e}")
            return ""

    def parse_course_structure(self, text: str) -> List[Dict[str, Any]]:
        """Parse PDF text into structured course objects"""
        courses = []
        
        # Split text into potential course sections
        # Look for patterns that indicate course boundaries
        course_patterns = [
            r'Course\s+Code[:\s]*([A-Z]{2,4}\d{3})',
            r'Course\s+Title[:\s]*([^\n]+)',
            r'Credits?[:\s]*(\d+)',
            r'Semester[:\s]*(\d+)',
            r'Faculty[:\s]*([^\n]+)',
            r'Course\s+Description[:\s]*([^\n]+(?:\n(?!Course)[^\n]*)*)'
        ]
        
        # Split text by common course delimiters
        sections = re.split(r'\n\s*(?=Course\s+(?:Code|Title|List))', text, flags=re.IGNORECASE)
        
        for section in sections:
            if len(section.strip()) < 50:  # Skip very short sections
                continue
                
            course = self.extract_course_info(section)
            if course and course.get('course_code'):
                courses.append(course)
        
        # If structured parsing fails, fall back to content-based chunking
        if len(courses) < 10:  # If we found very few courses, use content chunking
            print("Structured parsing found few courses, using content-based chunking")
            courses = self.content_based_chunking(text)
        
        return courses

    def extract_course_info(self, section: str) -> Optional[Dict[str, Any]]:
        """Extract structured information from a course section"""
        course = {
            'course_code': '',
            'title': '',
            'credits': '',
            'semester': '',
            'faculty': '',
            'description': '',
            'raw_content': section.strip()
        }
        
        # Extract course code
        code_match = re.search(r'(?:Course\s+Code[:\s]*)?([A-Z]{2,4}\d{3})', section, re.IGNORECASE)
        if code_match:
            course['course_code'] = code_match.group(1)
        
        # Extract title
        title_patterns = [
            r'Course\s+Title[:\s]*([^\n]+)',
            r'Title[:\s]*([^\n]+)',
            r'(?:Course\s+Name[:\s]*)?([A-Z][^:\n]+(?:\s+[A-Z][^:\n]*)*)'
        ]
        for pattern in title_patterns:
            title_match = re.search(pattern, section, re.IGNORECASE)
            if title_match and len(title_match.group(1).strip()) > 3:
                course['title'] = title_match.group(1).strip()
                break
        
        # Extract credits
        credits_match = re.search(r'Credits?[:\s]*(\d+)', section, re.IGNORECASE)
        if credits_match:
            course['credits'] = credits_match.group(1)
        
        # Extract semester
        semester_match = re.search(r'Semester[:\s]*(\d+)', section, re.IGNORECASE)
        if semester_match:
            course['semester'] = semester_match.group(1)
        
        # Extract faculty
        faculty_patterns = [
            r'Faculty[:\s]*([^\n]+)',
            r'Instructor[:\s]*([^\n]+)',
            r'Professor[:\s]*([^\n]+)'
        ]
        for pattern in faculty_patterns:
            faculty_match = re.search(pattern, section, re.IGNORECASE)
            if faculty_match:
                course['faculty'] = faculty_match.group(1).strip()
                break
        
        # Extract description
        desc_patterns = [
            r'Course\s+Description[:\s]*([^\n]+(?:\n(?!Course)[^\n]*)*)',
            r'Description[:\s]*([^\n]+(?:\n(?!Course)[^\n]*)*)',
            r'(?:Covers|This\s+course)[:\s]*([^\n]+(?:\n(?!Course)[^\n]*)*)'
        ]
        for pattern in desc_patterns:
            desc_match = re.search(pattern, section, re.IGNORECASE | re.DOTALL)
            if desc_match:
                course['description'] = desc_match.group(1).strip()
                break
        
        return course

    def content_based_chunking(self, text: str) -> List[Dict[str, Any]]:
        """Fallback: Create content-based chunks when structured parsing fails"""
        chunks = []
        
        # Split by meaningful delimiters
        sections = re.split(r'\n\s*(?=(?:Course|Subject|Chapter|\d+\.|\w+\s+\d+))', text)
        
        for i, section in enumerate(sections):
            if len(section.strip()) < 100:  # Skip very short sections
                continue
                
            # Try to extract any identifiable information
            chunk = {
                'course_code': f"CHUNK_{i:03d}",
                'title': self.extract_title_from_chunk(section),
                'credits': '',
                'semester': '',
                'faculty': '',
                'description': section.strip()[:500] + "..." if len(section) > 500 else section.strip(),
                'raw_content': section.strip()
            }
            chunks.append(chunk)
        
        return chunks

    def extract_title_from_chunk(self, chunk: str) -> str:
        """Extract a meaningful title from a content chunk"""
        lines = chunk.split('\n')
        for line in lines[:5]:  # Check first 5 lines
            line = line.strip()
            if len(line) > 10 and len(line) < 100:
                # Remove common prefixes/suffixes
                line = re.sub(r'^\d+\.?\s*', '', line)
                line = re.sub(r'^Chapter\s+\d+[:\s]*', '', line, flags=re.IGNORECASE)
                if line:
                    return line
        return "Content Section"

    def get_embedding(self, text: str) -> np.ndarray:
        """Get semantic embedding for text"""
        if self.embedding_type == "sentence_transformers" and self.embedding_model:
            try:
                embedding = self.embedding_model.encode(text)
                return embedding / np.linalg.norm(embedding)  # Normalize
            except Exception as e:
                print(f"Error with sentence-transformers: {e}")
                return self.get_ollama_embedding(text)
        else:
            return self.get_ollama_embedding(text)

    def get_ollama_embedding(self, text: str) -> np.ndarray:
        """Get embedding from Ollama"""
        try:
            payload = {
                "model": "nomic-embed-text",
                "prompt": text
            }
            
            response = requests.post(
                f"{self.ollama_host}/api/embeddings",
                json=payload,
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                embedding = np.array(result.get("embedding", []))
                return embedding / np.linalg.norm(embedding) if len(embedding) > 0 else np.zeros(384)
            else:
                print(f"Ollama embedding error: {response.status_code}")
                return np.random.normal(0, 0.1, 384)  # Fallback random embedding
        except Exception as e:
            print(f"Error getting Ollama embedding: {e}")
            return np.random.normal(0, 0.1, 384)  # Fallback random embedding

    def load_documents(self):
        """Load and parse course catalogue into structured documents"""
        print("Loading academic documents...")
        
        # Process Course Catalogue PDF with enhanced extraction
        catalog_path = "Course Catalogue_AY 2025-26 Sem 1.pdf"
        if os.path.exists(catalog_path):
            print(f"Processing course catalogue PDF: {catalog_path}")
            text = self.extract_text_from_pdf(catalog_path)
            if text.strip():
                courses = self.parse_course_structure(text)
                self.documents = courses
                print(f"Added {len(courses)} structured course entries")
                
                # Debug: Show sample courses
                if courses:
                    print("\nSample course entries:")
                    for i, course in enumerate(courses[:3]):
                        print(f"  {i+1}. [{course.get('course_code', 'N/A')}] {course.get('title', 'N/A')}")
            else:
                print("Warning: No text extracted from PDF")
        else:
            print(f"Error: Course catalogue PDF not found at {catalog_path}")
        
        print(f"Total documents loaded: {len(self.documents)}")

    def create_embeddings(self):
        """Create semantic embeddings for all course documents"""
        if not self.documents:
            print("No documents to embed")
            return
            
        print("Creating semantic embeddings...")
        all_embeddings = []
        
        for i, course in enumerate(self.documents):
            # Create rich text representation for embedding
            course_text = self.create_course_text_for_embedding(course)
            embedding = self.get_embedding(course_text)
            all_embeddings.append(embedding)
            
            if (i + 1) % 50 == 0:
                print(f"Processed {i + 1}/{len(self.documents)} documents")
        
        self.embeddings = np.array(all_embeddings)
        print(f"Created embeddings with shape: {self.embeddings.shape}")

    def create_course_text_for_embedding(self, course: Dict[str, Any]) -> str:
        """Create rich text representation of course for embedding"""
        parts = []
        
        if course.get('course_code'):
            parts.append(f"Course Code: {course['course_code']}")
        if course.get('title'):
            parts.append(f"Title: {course['title']}")
        if course.get('credits'):
            parts.append(f"Credits: {course['credits']}")
        if course.get('semester'):
            parts.append(f"Semester: {course['semester']}")
        if course.get('faculty'):
            parts.append(f"Faculty: {course['faculty']}")
        if course.get('description'):
            parts.append(f"Description: {course['description']}")
        
        # Include raw content for additional context
        if course.get('raw_content'):
            parts.append(course['raw_content'][:300])  # First 300 chars
        
        return " | ".join(parts)

    def create_index(self):
        """Create FAISS index with normalized embeddings"""
        if self.embeddings is None:
            print("No embeddings available")
            return
            
        print("Creating FAISS index...")
        dimension = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity
        
        # Normalize embeddings for cosine similarity
        embeddings_normalized = self.embeddings.astype(np.float32)
        faiss.normalize_L2(embeddings_normalized)
        self.index.add(embeddings_normalized)
        print(f"Index created with {self.index.ntotal} vectors")

    def save_index(self):
        """Save FAISS index and structured documents"""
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
        """Load FAISS index and structured documents"""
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
        
        print(f"Loaded index with {len(self.documents)} structured course documents")
        return True

    def search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """Search for relevant course documents using semantic similarity"""
        if self.index is None:
            print("Index not available")
            return []
            
        # Get query embedding
        query_embedding = self.get_embedding(query).reshape(1, -1).astype(np.float32)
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
        """Check if query is academic-related with expanded keywords"""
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

    def format_structured_context(self, results: List[Dict[str, Any]]) -> str:
        """Format retrieved courses into structured context for the prompt"""
        if not results:
            return "No relevant courses found in the catalogue."
        
        context_lines = ["Context:"]
        
        for result in results:
            course_code = result.get('course_code', 'N/A')
            title = result.get('title', 'N/A')
            credits = result.get('credits', 'N/A')
            semester = result.get('semester', 'N/A')
            faculty = result.get('faculty', 'N/A')
            description = result.get('description', 'N/A')
            
            # Format course entry
            course_line = f"- [{course_code}] {title}"
            if credits != 'N/A':
                course_line += f" | {credits} credits"
            if semester != 'N/A':
                course_line += f" | Semester {semester}"
            if faculty != 'N/A':
                course_line += f" | Faculty: {faculty}"
            
            context_lines.append(course_line)
            
            if description != 'N/A' and len(description) > 10:
                context_lines.append(f"  Description: {description}")
        
        return "\n".join(context_lines)

    def generate_answer_ollama(self, query: str, context: str) -> str:
        """Generate answer using Ollama with structured context"""
        try:
            prompt = f"""You are an academic assistant for a university. Your role is to help students with questions about courses, books, and timetables.

IMPORTANT RULES:
- Only answer questions related to university courses, books, and timetables
- Base your answers ONLY on the provided context
- If the answer is not in the context, clearly state that you cannot answer the question
- Do not hallucinate or provide information outside the scope of the provided documents
- Be concise and helpful in your responses
- Always cite course codes when mentioning specific courses
- If no relevant courses are found, suggest checking course codes or asking about listed courses

{context}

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
                return self.generate_fallback_response(context)
        
        except Exception as e:
            print(f"Error generating answer with Ollama: {e}")
            return self.generate_fallback_response(context)

    def generate_fallback_response(self, context: str) -> str:
        """Generate fallback response when Ollama is unavailable"""
        if "No relevant courses found" in context:
            return "I couldn't find this in the course catalogue. Please check the course code or ask about listed courses."
        
        # Extract course codes from context for a simple response
        course_codes = re.findall(r'\[([A-Z]{2,4}\d{3})\]', context)
        if course_codes:
            return f"Based on the course catalogue, I found information about: {', '.join(course_codes)}. Please refer to the course details above."
        
        return "I found some relevant information in the course catalogue. Please refer to the context provided above."

    def answer_query(self, query: str) -> Dict[str, Any]:
        """Answer a user query with enhanced structured approach"""
        # Check if academic query
        if not self.is_academic_query(query):
            return {
                "query": query,
                "answer": "I am an academic assistant and can only answer questions related to your university's courses, books, and timetable.",
                "sources": [],
                "context": [],
                "structured_courses": []
            }
        
        # Search for relevant courses
        results = self.search(query, k=5)
        
        if not results:
            return {
                "query": query,
                "answer": "I couldn't find this in the course catalogue. Please check the course code or ask about listed courses.",
                "sources": [],
                "context": [],
                "structured_courses": []
            }
        
        # Format structured context
        structured_context = self.format_structured_context(results)
        
        # Generate answer using Ollama
        answer = self.generate_answer_ollama(query, structured_context)
        
        # Extract sources
        sources = list(set([result.get('source', 'course_catalogue_pdf') for result in results]))
        
        return {
            "query": query,
            "answer": answer,
            "sources": sources,
            "context": [structured_context],
            "structured_courses": results
        }

    def setup(self):
        """Setup the enhanced RAG system"""
        # Try to load existing index
        if self.load_index():
            print("Using existing enhanced index")
            return True
        
        # Create new index
        print("Creating new enhanced index...")
        self.load_documents()
        if not self.documents:
            print("No documents loaded")
            return False
            
        self.create_embeddings()
        self.create_index()
        self.save_index()
        return True

# Global instance
enhanced_rag_system = EnhancedAcademicRAG()

def initialize_enhanced_rag():
    """Initialize the enhanced RAG system"""
    return enhanced_rag_system.setup()

def process_enhanced_query(query: str) -> Dict[str, Any]:
    """Process a query using the enhanced RAG system"""
    return enhanced_rag_system.answer_query(query)

# Test the system
if __name__ == "__main__":
    print("Testing Enhanced Academic RAG system...")
    
    if initialize_enhanced_rag():
        print("\nEnhanced RAG system initialized successfully!")
        
        test_queries = [
            "What is Computer Science Engineering?",
            "Tell me about Mathematics courses",
            "What are the prerequisites for advanced courses?",
            "Show me courses with 3 credits",
            "What is the capital of France?"  # Should be rejected
        ]
        
        for query in test_queries:
            print(f"\nQuery: {query}")
            result = process_enhanced_query(query)
            print(f"Answer: {result['answer']}")
            print(f"Sources: {result['sources']}")
            if result.get('structured_courses'):
                print(f"Found {len(result['structured_courses'])} relevant courses")
            print("-" * 60)
    else:
        print("Failed to initialize enhanced RAG system")
