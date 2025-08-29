from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import uvicorn
from enhanced_academic_rag import enhanced_rag_system
import os

app = FastAPI(title="Enhanced Academic RAG Assistant", version="2.0.0")

class QueryRequest(BaseModel):
    question: str

class EnhancedQueryResponse(BaseModel):
    query: str
    answer: str
    sources: list = []
    context_count: int = 0
    structured_courses: list = []

# Initialize RAG system on startup
@app.on_event("startup")
async def startup_event():
    print("Initializing Enhanced Academic RAG system...")
    try:
        success = enhanced_rag_system.setup()
        if success:
            print(f"✅ Enhanced RAG system initialized with {len(enhanced_rag_system.documents)} structured course documents")
        else:
            print("❌ Enhanced RAG system initialization failed")
    except Exception as e:
        print(f"Error during startup: {e}")

@app.get("/", response_class=HTMLResponse)
async def get_homepage():
    """Serve the enhanced chat interface"""
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Enhanced Academic RAG Assistant</title>
        <style>
            * { margin: 0; padding: 0; box-sizing: border-box; }
            body { 
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                display: flex;
                align-items: center;
                justify-content: center;
            }
            .container {
                background: white;
                border-radius: 20px;
                box-shadow: 0 20px 40px rgba(0,0,0,0.1);
                width: 90%;
                max-width: 900px;
                height: 700px;
                display: flex;
                flex-direction: column;
                overflow: hidden;
            }
            .header {
                background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
                color: white;
                padding: 20px;
                text-align: center;
            }
            .header h1 { font-size: 26px; margin-bottom: 5px; }
            .header p { opacity: 0.9; font-size: 14px; }
            .features {
                background: rgba(255,255,255,0.1);
                padding: 10px;
                font-size: 12px;
                text-align: center;
                margin-top: 10px;
                border-radius: 10px;
            }
            .chat-area {
                flex: 1;
                padding: 20px;
                overflow-y: auto;
                background: #f8f9fa;
            }
            .message {
                margin-bottom: 15px;
                padding: 12px 16px;
                border-radius: 12px;
                max-width: 85%;
                word-wrap: break-word;
            }
            .user-message {
                background: #007bff;
                color: white;
                margin-left: auto;
                text-align: right;
            }
            .bot-message {
                background: white;
                border: 1px solid #e9ecef;
                margin-right: auto;
            }
            .course-info {
                background: #e3f2fd;
                border-left: 4px solid #2196f3;
                padding: 8px 12px;
                margin: 8px 0;
                font-size: 13px;
                border-radius: 4px;
            }
            .course-code {
                font-weight: bold;
                color: #1976d2;
            }
            .sources {
                font-size: 12px;
                color: #6c757d;
                margin-top: 8px;
                font-style: italic;
            }
            .input-area {
                padding: 20px;
                background: white;
                border-top: 1px solid #e9ecef;
                display: flex;
                gap: 10px;
            }
            .input-area input {
                flex: 1;
                padding: 12px 16px;
                border: 2px solid #e9ecef;
                border-radius: 25px;
                outline: none;
                font-size: 14px;
            }
            .input-area input:focus {
                border-color: #007bff;
            }
            .input-area button {
                padding: 12px 24px;
                background: #007bff;
                color: white;
                border: none;
                border-radius: 25px;
                cursor: pointer;
                font-size: 14px;
                font-weight: 600;
            }
            .input-area button:hover {
                background: #0056b3;
            }
            .input-area button:disabled {
                background: #6c757d;
                cursor: not-allowed;
            }
            .loading {
                display: none;
                text-align: center;
                padding: 10px;
                color: #6c757d;
            }
            .enhancement-badge {
                background: #28a745;
                color: white;
                padding: 2px 8px;
                border-radius: 12px;
                font-size: 10px;
                margin-left: 8px;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>🎓 Enhanced Academic RAG Assistant <span class="enhancement-badge">v2.0</span></h1>
                <p>Advanced course information with structured parsing and semantic search</p>
                <div class="features">
                    ✨ PyMuPDF Extraction | 🧠 Semantic Embeddings | 📚 Structured Course Data | 🎯 Precise Context
                </div>
            </div>
            <div class="chat-area" id="chatArea">
                <div class="message bot-message">
                    <strong>Welcome to the Enhanced RAG System!</strong> I now use advanced features:
                    <ul style="margin-top: 8px; padding-left: 20px;">
                        <li><strong>Better PDF parsing</strong> with PyMuPDF for cleaner text extraction</li>
                        <li><strong>Structured course detection</strong> - I understand course codes, titles, credits</li>
                        <li><strong>Semantic embeddings</strong> for more accurate search results</li>
                        <li><strong>Formatted responses</strong> with precise course information</li>
                    </ul>
                    <div class="sources">Enhanced with: PyMuPDF, Sentence Transformers, Structured Parsing</div>
                </div>
            </div>
            <div class="loading" id="loading">🤔 Processing with enhanced semantic search...</div>
            <div class="input-area">
                <input type="text" id="questionInput" placeholder="Ask about courses, prerequisites, credits, or any academic information..." maxlength="500">
                <button onclick="askQuestion()" id="askButton">Ask</button>
            </div>
        </div>

        <script>
            const chatArea = document.getElementById('chatArea');
            const questionInput = document.getElementById('questionInput');
            const askButton = document.getElementById('askButton');
            const loading = document.getElementById('loading');

            questionInput.addEventListener('keypress', function(e) {
                if (e.key === 'Enter') {
                    askQuestion();
                }
            });

            async function askQuestion() {
                const question = questionInput.value.trim();
                if (!question) return;

                // Add user message
                addMessage(question, 'user');
                questionInput.value = '';
                askButton.disabled = true;
                loading.style.display = 'block';

                try {
                    const response = await fetch('/api/ask', {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json',
                        },
                        body: JSON.stringify({ question: question })
                    });

                    const data = await response.json();
                    
                    if (response.ok) {
                        addEnhancedMessage(data.answer, 'bot', data.sources, data.structured_courses);
                    } else {
                        addMessage('Sorry, I encountered an error processing your question. Please try again.', 'bot');
                    }
                } catch (error) {
                    addMessage('Sorry, I encountered a connection error. Please try again.', 'bot');
                }

                askButton.disabled = false;
                loading.style.display = 'none';
            }

            function addMessage(text, sender, sources = []) {
                const messageDiv = document.createElement('div');
                messageDiv.className = `message ${sender}-message`;
                
                let content = text;
                if (sources && sources.length > 0) {
                    content += `<div class="sources">Sources: ${sources.join(', ')}</div>`;
                }
                
                messageDiv.innerHTML = content;
                chatArea.appendChild(messageDiv);
                chatArea.scrollTop = chatArea.scrollHeight;
            }

            function addEnhancedMessage(text, sender, sources = [], courses = []) {
                const messageDiv = document.createElement('div');
                messageDiv.className = `message ${sender}-message`;
                
                let content = text;
                
                // Add structured course information
                if (courses && courses.length > 0) {
                    content += '<div style="margin-top: 10px;"><strong>Relevant Courses:</strong></div>';
                    courses.slice(0, 3).forEach(course => {
                        const courseCode = course.course_code || 'N/A';
                        const title = course.title || 'N/A';
                        const credits = course.credits || 'N/A';
                        const semester = course.semester || 'N/A';
                        
                        content += `<div class="course-info">
                            <span class="course-code">[${courseCode}]</span> ${title}`;
                        
                        if (credits !== 'N/A') content += ` | ${credits} credits`;
                        if (semester !== 'N/A') content += ` | Semester ${semester}`;
                        
                        content += '</div>';
                    });
                }
                
                if (sources && sources.length > 0) {
                    content += `<div class="sources">Sources: ${sources.join(', ')}</div>`;
                }
                
                messageDiv.innerHTML = content;
                chatArea.appendChild(messageDiv);
                chatArea.scrollTop = chatArea.scrollHeight;
            }
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

@app.get("/health")
async def health_check():
    return {
        "status": "healthy", 
        "documents": len(enhanced_rag_system.documents),
        "version": "2.0.0",
        "features": ["PyMuPDF", "Semantic Embeddings", "Structured Parsing"]
    }

@app.post("/api/ask", response_model=EnhancedQueryResponse)
async def ask_question(request: QueryRequest):
    """Ask a question to the enhanced academic assistant"""
    try:
        result = enhanced_rag_system.answer_query(request.question)
        
        return EnhancedQueryResponse(
            query=result["query"],
            answer=result["answer"],
            sources=result["sources"],
            context_count=len(result.get("context", [])),
            structured_courses=result.get("structured_courses", [])
        )
    except Exception as e:
        print(f"Error processing query: {e}")
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

@app.get("/api/system-info")
async def get_system_info():
    """Get enhanced system information"""
    return {
        "system": "Enhanced Academic RAG Assistant",
        "version": "2.0.0",
        "documents_loaded": len(enhanced_rag_system.documents),
        "enhancements": [
            "PyMuPDF for reliable PDF extraction",
            "Structured course parsing with regex patterns",
            "Semantic embeddings (sentence-transformers + Ollama fallback)",
            "FAISS index with normalized embeddings",
            "Structured context formatting",
            "Course-aware response generation"
        ],
        "capabilities": [
            "Course information lookup with structured data",
            "Academic schedule queries", 
            "Course requirements and prerequisites",
            "Credit and semester information",
            "Faculty and course description details"
        ],
        "data_sources": [
            "Course Catalogue PDF (structured parsing)"
        ]
    }

if __name__ == "__main__":
    print("🚀 Starting Enhanced Academic RAG Assistant v2.0...")
    uvicorn.run(app, host="0.0.0.0", port=8002)
