# Academic Assistant Backend - RAG System

A conversational AI backend service that uses Retrieval-Augmented Generation (RAG) to answer student queries based on institutional data including course catalogs, timetables, and course books.

## Features

- **RAG-based Architecture**: Uses vector embeddings and semantic search for accurate information retrieval
- **Multi-source Knowledge Base**: Processes PDFs (course catalog, books) and Excel files (timetables)
- **Academic Query Filtering**: Only responds to university-related queries
- **REST API**: Simple `/api/ask-ai` endpoint for integration
- **Source Attribution**: Tracks and provides source information for responses

## Setup Instructions

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Environment Configuration

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

### 3. Prepare Data Files

Place your data files in the following structure:
```
hackathon/
├── Course Catalogue_AY 2025-26 Sem 1.pdf
├── Book resourses/
│   └── Calculus/
│       └── [course book PDFs]
└── timetable.xlsx
```

### 4. Create Sample Data (Optional)

```bash
python create_sample_data.py
```

### 5. Start the Server

```bash
python api.py
```

The API will be available at `http://localhost:8000`

## API Usage

### Main Endpoint

**POST** `/api/ask-ai`

Request:
```json
{
  "query": "When is my Data Structures and Algorithms class?"
}
```

Response:
```json
{
  "response": "The Data Structures and Algorithms class (CSE 301) is on Mondays and Thursdays from 09:00 AM to 10:00 AM in Room 101."
}
```

### Additional Endpoints

- **GET** `/health` - Health check
- **POST** `/api/ask-ai-detailed` - Detailed response with sources
- **GET** `/api/system-info` - System information

## Supported Query Types

1. **Course Timetable Queries**
   - "When is my Data Structures class?"
   - "What time does CSE 301 start?"
   - "Who teaches Machine Learning?"

2. **Course Books Queries**
   - "What are the required books for Calculus?"
   - "What textbooks do I need for CSE 401?"

3. **Course Catalog Queries**
   - "What is the course code for Software Engineering?"
   - "How many credits is Machine Learning?"

## Testing

Run the test script to verify functionality:

```bash
python test_api.py
```

## Architecture

- **Document Processor**: Handles PDF and Excel file ingestion
- **RAG System**: Manages embeddings, retrieval, and response generation
- **FastAPI Server**: Provides REST API endpoints
- **Vector Store**: FAISS-based similarity search

## Security Features

- Academic query filtering (rejects non-academic questions)
- Context-based responses only (no hallucination)
- Source attribution for transparency
