# Paperwise — Personal AI Assistant

Paperwise is a local web assistant for general questions, multi-turn
conversations, and questions about user-selected files. It uses FastAPI, Groq,
MongoDB Atlas, Sentence Transformers, and FAISS.

The app sends retrieved text and OCR excerpts—not complete files—to Groq.
PDFs retain page citations; text, Markdown, CSV, DOCX, and image attachments
use line, row, section, or OCR-location citations. Selected documents are
isolated by account during search. Multi-turn chat uses recent messages from
the active, owner-scoped conversation.

## Features

- General AI questions when no file is selected.
- Multi-turn conversations with recent conversation context.
- PDF, TXT, Markdown, CSV, DOCX, and PNG/JPEG/TIFF/BMP/WebP image uploads from
  the chat composer, with validation and processing status.
- Selectable-text extraction and page-aware chunking with PyMuPDF.
- English OCR of scanned or mixed pages with Tesseract, while avoiding OCR on
  pages that already have sufficient selectable text.
- Batched PDF extraction with up to two concurrent Tesseract OCR jobs, a
  configurable processing deadline, and bounded image/diagram analysis.
- Per-stage timings for PDF loading, page counting, page/table/text/image
  extraction, OCR, vision requests, embedding/model loading, local index/file
  storage, upload reads, and MongoDB document storage.
- Extracted tables, embedded image regions, and vector diagrams with page and
  location metadata.
- Optional image descriptions from a separately configured Groq vision model.
- Cached Sentence Transformers embeddings and per-document FAISS indexes.
- Multiple file selection and search.
- Source filename and page/line/row/section references in grounded answers.
- Local file and index persistence across restarts.
- MongoDB-backed document metadata and chat history.
- Delete a file and its local index so it cannot be searched afterward.
- Responsive interface built with HTML, CSS, and vanilla JavaScript, with
  persistent light and dark themes.

OCR requires Tesseract 5 and its English language data. Image attachments are
OCR-processed locally; PDFs retain the existing optional Groq vision analysis.
If Tesseract or the vision model is unavailable, the app reports the affected
pages or image-analysis limitation rather than claiming success. The configured
Groq vision model receives only selected image crops, not the whole PDF.
Consider this when processing confidential documents.

## Project structure

```text
college-assistant-chatbot/
├── backend/
│   ├── main.py
│   ├── chatbot.py
│   ├── database.py
│   ├── settings.py
│   ├── pdf_processing.py
│   ├── vision_service.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── document_service.py
│   ├── file_processing.py
│   ├── rag_service.py
│   ├── .env.example
│   └── requirements.txt
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
└── README.md
```

By default, uploaded files and FAISS indexes are stored outside the project in
the current Windows user's local application data folder:
`%LOCALAPPDATA%\CollegeAssistantChatbot`. Set `APP_DATA_DIR` in
`backend/.env` to choose another local folder.

## Windows setup

Open a PowerShell terminal in VS Code:

```powershell
cd C:\Users\SATYA\Desktop\college-assistant-chatbot\backend
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, allow it only for this terminal and activate
again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Install Tesseract OCR with the English language data. One Windows option is:

```powershell
winget install --id UB-Mannheim.TesseractOCR --exact
```

Restart VS Code or open a new terminal after installation so the Tesseract
executable is available. If it is installed in a non-standard location, set
`TESSERACT_CMD` in `backend/.env` to the full path of `tesseract.exe`.

## Configure services

Open `backend/.env` in VS Code and enter your own private values. Do not paste
keys or database passwords into chat or commit the file.
If `backend/.env` does not exist, run this from the project root to copy the safe template:

```powershell
Copy-Item .\backend\.env.example .\backend\.env
```

```dotenv
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=your_supported_groq_model
GROQ_VISION_MODEL=qwen/qwen3.8-27b
MONGODB_URI=your_mongodb_connection_string
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
MAX_PDF_SIZE_MB=20
MAX_PDF_PAGES=200
MAX_PDF_PROCESSING_SECONDS=240
MAX_VISION_IMAGES_PER_DOCUMENT=8
MAX_VISION_IMAGE_KB=2048
```

`GROQ_MODEL` must be a model available in your Groq account. The application
uses `GROQ_MODEL` only for text chat and `GROQ_VISION_MODEL` for image analysis;
the latter must be a vision-capable model available to your account. The default
vision model is `qwen/qwen3.8-27b`. The first document upload may download the
configured Sentence Transformers model if it is not already cached. MongoDB
Atlas must be reachable from your network and allow your computer's IP address.

`MAX_PDF_SIZE_MB` applies to every supported upload; `MAX_PDF_PAGES` bounds
PDF work; and `MAX_PDF_PROCESSING_SECONDS` sets the total PDF processing
deadline (30–240 seconds). Vision processing samples pages, filters
small/repeated regions, limits image size, and caps the number of images per
document. Set `MAX_VISION_IMAGES_PER_DOCUMENT=0` to disable vision while
retaining text/OCR/table extraction.
The backend logs each processing stage and elapsed milliseconds to its console;
slow page-level table/text/image extraction and OCR are logged separately.
PDF/document CPU work runs in a dedicated bounded worker pool so it does not
consume the worker pool used by chat and database requests.

## Run the application

In the backend terminal:

```powershell
cd C:\Users\SATYA\Desktop\college-assistant-chatbot\backend
.\.venv\Scripts\Activate.ps1
python -m uvicorn main:app --reload
```

Open **http://127.0.0.1:8000/**. FastAPI serves the actual frontend and its
CSS/JavaScript files from this address. The JSON health endpoint is
**http://127.0.0.1:8000/api/health**. Interactive API documentation is at
**http://127.0.0.1:8000/docs**.

Keep the backend terminal running while you use the page.

## Test the app manually

1. Open `http://127.0.0.1:8000/` and confirm the Paperwise assistant appears.
2. Switch between light and dark themes and reload to confirm the preference is
   retained.
3. Ask a general question, then ask a follow-up that depends on the previous
   answer. Confirm the assistant uses the conversation context.
4. Attach a PDF, TXT, Markdown, CSV, DOCX, or supported image from the composer.
   Watch upload and processing progress; filenames should remain in the active
   composer/conversation, not the sidebar.
5. Ask a question grounded in an attachment. Check that a PDF answer cites its
   page and other formats cite a line, row, section, or OCR location.
6. Remove an attachment chip and ask a general question. It should not search
   the removed file.
7. Test a scanned PDF, a mixed text/scanned PDF, and documents containing a
   photograph, diagram, table, and chart. Verify extracted labels and values
   against their original pages; unreadable chart values should be reported as
   unclear rather than guessed.
8. Upload multiple files and ask a question that needs more than one. Confirm
   each displayed source identifies the correct file and location.
9. Reopen a conversation from history and verify its messages and relevant
   attachment chips are restored.

The app reports configuration and connection errors in the interface rather
than pretending an upload or chat succeeded.

## API endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Return backend health as JSON. |
| `POST` | `/api/chat` | Ask a general or selected-file question. |
| `POST` | `/api/chat/stream` | Stream a general or selected-file answer to the web UI. |
| `GET` | `/api/history` | Retrieve saved chat history. |
| `DELETE` | `/api/history` | Clear saved chat history. |
| `POST` | `/api/documents` | Upload one supported file as multipart field `file`. |
| `POST` | `/api/documents/stream` | Stream processing progress for one supported file. |
| `GET` | `/api/documents` | List stored file metadata for the authenticated user. |
| `DELETE` | `/api/documents/{document_id}` | Delete one stored file and its index. |

Chat requests contain a message, an optional conversation ID, and an optional
list of selected document IDs:

```json
{
  "message": "What does the report say about the sample?",
  "conversation_id": "server-generated-conversation-id",
  "document_ids": ["server-generated-document-id"]
}
```

## Troubleshooting

- **Health works but the UI does not:** open `/` (not `/api/health`) and check
  that `frontend/index.html`, `style.css`, and `script.js` are in place.
- **MongoDB authentication failed:** verify the Atlas database user (not your
  Atlas website login) and its password in `backend/.env`. If the password has
  reserved URI characters such as `@`, `:`, `/`, `?`, `#`, `[`, or `]`, URL-encode
  those characters. Use the driver URI copied from Atlas and keep credentials
  private. For connection timeouts instead, check that the cluster is running
  and your current public IP is allowed in Atlas Network Access.
- **MongoDB TLS negotiation failed:** confirm the Atlas cluster is healthy, the
  computer clock is correct, and outbound TLS traffic to MongoDB is not being
  interrupted by a proxy, antivirus, or firewall. Do not disable TLS certificate
  validation.
- **Groq unavailable:** check the Groq key and model identifier in `.env`.
- **Scanned pages have no text:** install Tesseract OCR, ensure English language
  data is installed, and restart the backend. The upload warning identifies
  pages where OCR was unavailable or found no readable text.
- **A PDF reaches its processing limit:** split it into smaller files. The
  default total processing deadline is four minutes; large documents also have
  bounded page batches and sampled visual analysis.
- **Image descriptions are missing:** check `GROQ_VISION_MODEL` and that the
  model is available to your Groq account. Selectable text, OCR, and table
  extraction still work when vision is unavailable.
- **Model download fails:** check internet access and the configured
  `EMBEDDING_MODEL`.

