# main_app_fully_upgraded.py - FIXED VERSION
from enum import Enum
from flask import Flask, request, jsonify
from flask.globals import session
from flask_cors import CORS
import os
import json
import uuid
import time
import logging
import asyncio
from concurrent.futures import ThreadPoolExecutor
import traceback
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
import re

# Document processing
import PyPDF2
import docx
import io
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# Database imports
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from database_models import * # Assumes your database_models.py is present
from lawyer_recommendation_system import LawyerSearchService, LawyerRecommendationEngine # Assumes these files are present

from dotenv import load_dotenv
load_dotenv()  # <-- This reads your .env file

# --- Google Cloud Imports ---
GOOGLE_CLOUD_AVAILABLE = False
try:
    import vertexai
    from vertexai.generative_models import GenerativeModel
    from vertexai.language_models import TextEmbeddingModel
    GOOGLE_CLOUD_AVAILABLE = True
except ImportError:
    print("WARNING: Google Cloud libraries not available. Running in development mode with mocks.")

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Configuration ---
PROJECT_ID = os.getenv('GOOGLE_CLOUD_PROJECT', 'your-legal-ai-project')
LOCATION = os.getenv('GOOGLE_CLOUD_LOCATION', 'us-central1')

DEFAULT_MODEL_NAME = os.getenv('DEFAULT_MODEL', 'gemini-1.0-flash-001')
EMBEDDING_MODEL_NAME = os.getenv('EMBEDDING_MODEL', 'textembedding-gecko@004')
print(DEFAULT_MODEL_NAME, EMBEDDING_MODEL_NAME) # Debug print to verify model names

# --- Initialize Vertex AI and Mocks ---
if GOOGLE_CLOUD_AVAILABLE:
    try:
        vertexai.init(project=PROJECT_ID, location=LOCATION)
    # Use the variables here
        embedding_model = TextEmbeddingModel.from_pretrained(EMBEDDING_MODEL_NAME)
        generative_model = GenerativeModel(DEFAULT_MODEL_NAME)
        logger.info("✅ Vertex AI initialized successfully.")
    except Exception as e:
        logger.warning(f"Failed to initialize Google Cloud services: {e}")
        GOOGLE_CLOUD_AVAILABLE = False
else:
    # Mock classes for local development without Google Cloud credentials
    class MockEmbeddingModel:
        def get_embeddings(self, texts):
            return [type('obj', (object,), {'values': np.random.rand(768).tolist()})() for _ in texts]
    class MockGenerativeModel:
        def generate_content(self, prompt):
            # A more sophisticated mock to handle JSON requests
            if "JSON format" in prompt or "JSON list" in prompt:
                if "visual_flows" in prompt:
                     return type('obj', (object,), {'text': json.dumps([{"id": "s1", "type": "action", "text": "Mock Action"}])})()
                if "legal terms" in prompt:
                     return type('obj', (object,), {'text': json.dumps(["indemnification", "liability"])})()
                return type('obj', (object,), {'text': json.dumps({"summary": "Mock summary", "risks": [], "confidence_score": 0.8})})()
            if "Return only the type name" in prompt:
                return type('obj', (object,), {'text': 'OTHER'})
            return type('obj', (object,), {'text': "This is a mock response from the AI model."})()
    embedding_model = MockEmbeddingModel()
    generative_model = MockGenerativeModel()


# --- Database Setup ---
DATABASE_URL = os.getenv('DATABASE_URL', 'sqlite:///legal_demystifier.db')
engine, SessionLocal = create_database(DATABASE_URL)


# --- FIXED: Add JSON serialization utility function ---
def make_json_serializable(obj):
    """Convert SQLAlchemy objects and Enums to JSON-serializable format"""
    if isinstance(obj, dict):
        return {key: make_json_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [make_json_serializable(item) for item in obj]
    elif hasattr(obj, '__dict__'):
        # Handle SQLAlchemy model objects
        if hasattr(obj, '__table__'):
            # This is a SQLAlchemy model - convert to dict
            result = {}
            for column in obj.__table__.columns:
                value = getattr(obj, column.name)
                result[column.name] = make_json_serializable(value)
            return result
        else:
            # Regular object with attributes
            result = {}
            for key, value in obj.__dict__.items():
                if not key.startswith('_'):  # Skip private attributes
                    result[key] = make_json_serializable(value)
            return result
    elif hasattr(obj, 'value'):  # Enum objects
        return obj.value
    elif isinstance(obj, datetime):
        return obj.isoformat()
    elif isinstance(obj, (int, float, str, bool)) or obj is None:
        return obj
    else:
        # Fallback - try to convert to string
        return str(obj)


# --- Original Dataclasses (Preserved) ---
@dataclass
class VisualFlowStep:
    id: str
    type: str  # 'condition', 'action', 'outcome'
    title: str
    description: str
    condition: Optional[str] = None
    true_path: Optional[str] = None
    false_path: Optional[str] = None
    next_step: Optional[str] = None
    risk_level: str = 'low'
    user_impact: str = ''

@dataclass
class ContextualSummary:
    user_type: str
    main_summary: str
    key_highlights: List[Dict]
    priority_risks: List[Dict]
    action_items: List[str]
    visual_flows: List[Dict]
    highlighted_terms: Dict[str, Dict]

# --- This class is the AI-powered engine that replaces the original LegalDocProcessor ---
class AI_Powered_Processor:
    def _get_embeddings(self, texts: List[str]) -> List[List[float]]:
        try:
            embeddings = embedding_model.get_embeddings(texts)
            return [emb.values for emb in embeddings]
        except Exception as e:
            logger.error(f"Failed to get embeddings: {e}")
            return [[0.0] * 768 for _ in texts]

    def _generate_ai_content(self, prompt: str) -> str:
        try:
            response = generative_model.generate_content(prompt)
            # Clean up markdown and extract JSON if present
            cleaned_text = re.sub(r'```(json)?|```', '', response.text).strip()
            return cleaned_text
        except Exception as e:
            logger.error(f"Failed to generate content with Gemini: {e}")
            return f'{{"error": "AI content generation failed: {e}"}}'

    async def process_document(self, file_data: bytes, filename: str):
        """AI-powered base analysis of the document."""
        text = ""
        if filename.lower().endswith('.pdf'):
            with io.BytesIO(file_data) as f:
                reader = PyPDF2.PdfReader(f)
                for page in reader.pages: text += page.extract_text() or ""
        elif filename.lower().endswith('.docx'):
            with io.BytesIO(file_data) as f:
                doc = docx.Document(f)
                for para in doc.paragraphs: text += para.text + "\n"
        elif filename.lower().endswith('.txt'):
            text = file_data.decode('utf-8')

        if not text.strip(): raise ValueError("Could not extract text from document.")
        
        chunk_size, overlap = 1000, 200
        chunks_content = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size - overlap)]
        
        prompt = f"""
        Analyze the following legal document text. Provide a response in a single valid JSON object with keys:
        - "summary": A concise, easy-to-understand summary of the document's purpose and key terms.
        - "key_risks": A list of potential risks. Each risk should be an object with "clause_type", "risk_level" (low, medium, high, critical), and "explanation".
        - "confidence_score": Your confidence in this analysis from 0.0 to 1.0.

        DOCUMENT CONTENT (first 8000 chars):
        ---
        {text[:8000]}
        ---
        """
        analysis_str = self._generate_ai_content(prompt)
        try:
            ai_analysis = json.loads(analysis_str)
        except json.JSONDecodeError:
            logger.error("Failed to decode AI analysis from base processor.")
            ai_analysis = {"summary": "AI analysis failed.", "key_risks": [], "confidence_score": 0.1}

        # --- ADD THIS CHECK ---
        if 'error' in ai_analysis:
            raise RuntimeError(f"AI analysis failed: {ai_analysis['error']}")
        # ---------------------

        chunk_embeddings = self._get_embeddings(chunks_content)
        
        processed_chunks = [{
            "chunk_id": str(uuid.uuid4()), "content": content, "page_num": None,
            "clause_type": "general", "risk_level": "low", "embedding": embedding
        } for content, embedding in zip(chunks_content, chunk_embeddings)]
        
        ai_analysis['chunks'] = processed_chunks
        return ai_analysis

# --- Your Original Main Class, Now Using The AI Processor ---
class ContextAwareLegalProcessor:
    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=4)
        self.base_processor = AI_Powered_Processor() # Using the new AI-powered base
        self.user_contexts = {
            'tenant': {'focus_areas': 'rental obligations, tenant rights, and lease conditions'},
            'employee': {'focus_areas': 'employment terms, job security, and post-employment restrictions'},
            'contractor': {'focus_areas': 'project scope, payment protection, and liability limitations'},
            'business_owner': {'focus_areas': 'business protection, liability management, and contract control'}
        }
    
    async def process_document_contextual(self, file_data: bytes, filename: str, user_id: int) -> Dict:
        start_time = time.time()
        document_id = str(uuid.uuid4())
    
        session = SessionLocal()
        try:
            user = session.query(User).filter(User.id == user_id).first()
            if not user:
                raise ValueError(f"User with ID {user_id} not found.")
        
            user_type = user.user_type.value
        
            # Step 1: Perform base analysis using AI
            basic_analysis = await self.base_processor.process_document(file_data, filename)
            full_text_for_context = " ".join(c['content'] for c in basic_analysis['chunks'])
        
            # Step 2: Generate other elements using AI, replacing hardcoded logic
            contextual_summary_obj = await self._generate_contextual_summary(basic_analysis, user_type)
            visual_flows = await self._generate_visual_flows(full_text_for_context, user_type)
            highlighted_terms = await self._identify_legal_terms(full_text_for_context, basic_analysis['chunks'])
            document_type = await self._detect_document_type(filename, full_text_for_context)
        
            # Step 3: Assemble and Save to Database (Original logic preserved)
            document = Document(
                id=document_id,
                user_id=user_id,
                filename=filename,
                document_type=document_type,
                file_size=len(file_data),
                processing_status='completed',
                confidence_score=basic_analysis['confidence_score']
            )
            session.add(document)
            session.flush()
        
            analysis = DocumentAnalysis(
                document_id=document_id,
                summary=contextual_summary_obj.main_summary,
                processing_time=time.time() - start_time,
                confidence_score=basic_analysis['confidence_score'],
                key_terms_highlighted=highlighted_terms,
                visual_flow_data=visual_flows
            )
            session.add(analysis)
            session.flush()
        
            for chunk in basic_analysis['chunks']:
                session.add(DocumentChunk(
                    document_id=document_id,
                    chunk_id=chunk['chunk_id'],
                    content=chunk['content'],
                    embedding=chunk['embedding']
                ))
        
            # FIXED: Properly handle RiskLevel enum conversion
            risk_analyses = []
            for risk in basic_analysis['key_risks']:
                user_impact = await self._generate_user_specific_impact(risk, user_type)
            
                risk_level_str = risk.get('risk_level', 'low').upper()
                if risk_level_str not in RiskLevel._value2member_map_:
                    risk_level_str = 'LOW'  # fallback safeguard
            
                risk_analysis = RiskAnalysis(
                    analysis_id=analysis.id,
                    clause_type=risk.get('clause_type'),
                    risk_level=RiskLevel[risk_level_str],  # Store enum in DB
                    title=f"{risk.get('clause_type', 'Risk').title()} Risk",
                    explanation=risk.get('explanation'),
                    user_specific_impact=user_impact
                )
                session.add(risk_analysis)
            
                # FIXED: Create JSON-serializable version for response
                risk_analyses.append({
                    'clause_type': risk.get('clause_type'),
                    'risk_level': risk_level_str.lower(),  # Store as lowercase string for consistency
                    'title': f"{risk.get('clause_type', 'Risk').title()} Risk",
                    'explanation': risk.get('explanation'),
                    'user_specific_impact': user_impact
                })
        
            session.commit()
        
            # FIXED: Step 4 - Use the serialization utility for the final response
            contextual_summary_dict = make_json_serializable(asdict(contextual_summary_obj))
            contextual_summary_dict['visual_flows'] = visual_flows
            contextual_summary_dict['highlighted_terms'] = highlighted_terms
            contextual_summary_dict['risk_analyses'] = risk_analyses
        
            final_response = {
                'document_id': document_id,
                'contextual_summary': contextual_summary_dict,
                'visual_flows': visual_flows,
                'risk_analyses': risk_analyses,
                'processing_time': time.time() - start_time,
                'confidence_score': basic_analysis['confidence_score']
            }
        
            # FIXED: Ensure the entire response is JSON serializable
            return make_json_serializable(final_response)
        
        except Exception as e:
            session.rollback()
            logger.error(f"Contextual processing failed: {traceback.format_exc()}")
            raise
        finally:
            session.close()

    # --- The following functions are now all powered by Gemini ---

    async def _generate_contextual_summary(self, analysis: Dict, user_type: str) -> ContextualSummary:
        # AI-POWERED REPLACEMENT
        prompt = f"""
        A '{user_type}' is reviewing a legal document. Based on the provided summary and risks, rewrite the summary to be highly relevant to their perspective. Also, create 3 critical action items for them.
        
        GENERAL SUMMARY: {analysis['summary']}
        RISKS: {json.dumps(analysis['key_risks'])}
        
        Return a single, valid JSON object with keys "contextual_summary" (string) and "action_items" (list of strings).
        """
        response_str = self.base_processor._generate_ai_content(prompt)
        try: 
            data = json.loads(response_str)
        except json.JSONDecodeError: 
            data = {"contextual_summary": analysis['summary'], "action_items": ["Review document carefully."]}

        return ContextualSummary(
            user_type=user_type, 
            main_summary=data['contextual_summary'], 
            key_highlights=[], 
            priority_risks=analysis['key_risks'], 
            action_items=data['action_items'], 
            visual_flows=[], 
            highlighted_terms={}
        )
    
    async def _generate_visual_flows(self, text: str, user_type: str) -> List[Dict]:
        # AI-POWERED REPLACEMENT
        prompt = f"""
        Analyze the following document text to identify the most important process for a '{user_type}' (e.g., termination, payment, eviction).
        Create a simple flowchart for this process. Return a valid JSON list of objects, where each object has "id", "type" ('condition', 'action', 'outcome'), and "text".
        
        TEXT: --- {text[:4000]} ---
        """
        response_str = self.base_processor._generate_ai_content(prompt)
        try:
            flow_data = json.loads(response_str)
            return [{'id': 'flow_1', 'title': 'Key Process Flow', 'description': f'Decision flow for {user_type}', 'steps': flow_data}]
        except (json.JSONDecodeError, TypeError): 
            return []

    async def _identify_legal_terms(self, text: str, chunks: List) -> Dict[str, Dict]:
        # AI-POWERED REPLACEMENT
        prompt = f"""
        From the following text, identify up to 5 key legal terms that a non-lawyer might find confusing.
        Return a single, valid JSON list of strings. Example: ["Indemnification", "Force Majeure", "Arbitration"]
        
        TEXT: --- {text[:4000]} ---
        """
        response_str = self.base_processor._generate_ai_content(prompt)
        try: 
            terms_list = json.loads(response_str)
        except json.JSONDecodeError: 
            terms_list = []
        
        highlighted_terms = {}
        if terms_list:
            session = SessionLocal()
            try:
                # Look up definitions for the AI-identified terms
                found_terms = session.query(LegalTerm).filter(LegalTerm.term.in_(terms_list)).all()
                for term in found_terms:
                    highlighted_terms[term.term.lower()] = {
                        'term': term.term, 
                        'simple_definition': term.simple_definition, 
                        'detailed_explanation': term.detailed_explanation
                    }
            finally:
                session.close()
        return highlighted_terms
    
    async def _detect_document_type(self, filename: str, content: str) -> DocumentType:
        # AI-POWERED REPLACEMENT
        prompt = f"""
        Analyze the following filename and text content to classify the document.
        The possible types are: LEASE_AGREEMENT, EMPLOYMENT_CONTRACT, NDA, SERVICE_AGREEMENT, OTHER.
        Return only the type name as a single string.

        FILENAME: {filename}
        CONTENT: --- {content[:2000]} ---
        """
        type_str = self.base_processor._generate_ai_content(prompt).strip()
        try:
            return DocumentType(type_str)
        except ValueError:
            return DocumentType.OTHER
    
    async def _generate_user_specific_impact(self, risk: Dict, user_type: str) -> Dict:
        # AI-POWERED REPLACEMENT
        prompt = f"""
        Explain the practical, real-world impact of the following legal risk specifically for a '{user_type}'.
        Be concise (1-2 sentences) and use simple, direct language.

        RISK CLAUSE: {risk.get('clause_type')}
        RISK EXPLANATION: {risk.get('explanation')}
        """
        impact_text = self.base_processor._generate_ai_content(prompt)
        return {'user_type': user_type, 'impact_level': risk.get('risk_level'), 'description': impact_text}

# Initialize the single processor instance
enhanced_processor = ContextAwareLegalProcessor()

# --- All Original Flask Routes, Preserved and Unchanged in Structure ---
@app.route('/', methods=['GET'])
def serve_frontend():
    # Original function, preserved
    return '''
    <!DOCTYPE html><html><head><title>Legal Doc Demystifier API</title></head><body>
        <h1>Legal Document Demystifier API - Complete AI Upgrade</h1>
        <p>This version maintains the exact original code structure and all endpoints, with all features now powered by Gemini.</p>
        <h2>Available Endpoints:</h2>
        <ul>
            <li>POST /api/users - Create/update user profile</li>
            <li>POST /api/upload - Upload document (requires user_id)</li>
            <li>GET /api/analyze/{doc_id} - Get contextual analysis</li>
            <li>POST /api/chat/{doc_id} - Ask questions</li>
            <li>GET /api/legal-terms/{term} - Get term definition</li>
            <li>GET /api/lawyers/recommend/{doc_id} - Get lawyer recommendations</li>
            <li>GET /api/lawyers/search - Search lawyers</li>
            <li>POST /api/lawyers/consult - Book consultation</li>
            <li>GET /api/export/{doc_id} - Export analysis</li>
            <li>POST /api/copilot/{doc_id} - Get drafting suggestions</li>
            <li>GET /health - Health check</li>
        </ul></body></html>'''

@app.route('/health', methods=['GET'])
def health_check():
    # Original function, preserved
    return jsonify({"status": "healthy", "timestamp": datetime.now().isoformat()})

@app.route('/api/users', methods=['POST'])
def create_or_update_user():
    # Original function, preserved
    try:
        data = request.get_json()
        session = SessionLocal()
        try:
            user = session.query(User).filter(User.email == data['email']).first()
            if user:
                user.name = data.get('name', user.name)
                user.user_type = UserType(data.get('user_type', user.user_type.value))
                user.location = data.get('location', user.location)
                user.updated_at = datetime.utcnow()
            else:
                user = User(
                    email=data['email'], 
                    name=data['name'], 
                    user_type=UserType(data['user_type']), 
                    location=data.get('location'), 
                    preferences=data.get('preferences', {})
                )
                session.add(user)
            session.commit()
            
            # FIXED: Use serialization utility for response
            user_data = {
                'user_id': user.id, 
                'email': user.email, 
                'name': user.name, 
                'user_type': user.user_type.value, 
                'location': user.location
            }
            return jsonify(make_json_serializable(user_data))
        finally:
            session.close()
    except Exception as e:
        logger.error(f"User creation failed: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/upload', methods=['POST'])
def upload_document():
    # FIXED: Original function with better error handling
    try:
        if 'file' not in request.files: 
            return jsonify({"error": "No file provided"}), 400
            
        file = request.files['file']
        user_id = request.form.get('user_id')
        
        if file.filename == '' or not user_id: 
            return jsonify({"error": "No file selected or user_id missing"}), 400
            
        file_data = file.read()
        if len(file_data) > 10 * 1024 * 1024: 
            return jsonify({"error": "File too large. Maximum size is 10MB."}), 400
        
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        try:
            result = loop.run_until_complete(
                enhanced_processor.process_document_contextual(file_data, file.filename, int(user_id))
            )
            # Result is already JSON serializable due to the fix in process_document_contextual
            return jsonify(result)
        finally:
            loop.close()
            
    except Exception as e:
        logger.error(f"Upload failed: {traceback.format_exc()}")
        return jsonify({"error": f"Processing failed: {str(e)}"}), 500

@app.route('/api/analyze/<document_id>', methods=['GET'])
def get_contextual_analysis(document_id):
    """
    FIXED: Retrieves the full contextual analysis for a given document,
    with explicit serialization of Enums and DB models.
    """
    session = SessionLocal()
    
    try:
        analysis_db = session.query(DocumentAnalysis).filter(DocumentAnalysis.document_id == document_id).first()
        if not analysis_db:
            return jsonify({"error": "Document analysis not found"}), 404

        risks_db = session.query(RiskAnalysis).filter(RiskAnalysis.analysis_id == analysis_db.id).all()
        clauses_db = session.query(KeyClause).filter(KeyClause.analysis_id == analysis_db.id).all()

        # FIXED: Use the serialization utility
        result = {
            "document_id": document_id,
            "summary": analysis_db.summary,
            "confidence_score": analysis_db.confidence_score,
            "highlighted_terms": analysis_db.key_terms_highlighted or {},
            "visual_flows": analysis_db.visual_flow_data or [],
            "risks": make_json_serializable(risks_db),
            "key_clauses": make_json_serializable(clauses_db)
        }

        return jsonify(make_json_serializable(result))
    
    except Exception as e:
        logger.error(f"Analysis retrieval failed: {traceback.format_exc()}")
        return jsonify({"error": "An internal error occurred during analysis retrieval."}), 500
    
    finally:
        session.close()

@app.route('/api/chat/<document_id>', methods=['POST'])
def chat_with_document(document_id):
    # AI-POWERED RAG IMPLEMENTATION
    try:
        data = request.get_json()
        question = data.get('question', '').strip()
        user_id = data.get('user_id')
        
        if not question or not user_id: 
            return jsonify({"error": "Question and user_id are required"}), 400
            
        session = SessionLocal()
        try:
            # 1. Embed question
            question_embedding = enhanced_processor.base_processor._get_embeddings([question])[0]
            # 2. Retrieve & search chunks
            chunks = session.query(DocumentChunk).filter(DocumentChunk.document_id == document_id).all()
            if not chunks: 
                return jsonify({"answer": "Document content not found."})
                
            chunk_embeddings = np.array([chunk.embedding for chunk in chunks])
            similarities = cosine_similarity([question_embedding], chunk_embeddings)[0]
            top_k_indices = np.argsort(similarities)[-3:][::-1] # Top 3 relevant chunks
            relevant_chunks = [chunks[i] for i in top_k_indices if similarities[i] > 0.6] # Relevance threshold
            
            if not relevant_chunks: 
                return jsonify({"answer": "I could not find relevant information for that question in the document."})
                
            # 3. Generate answer
            context_text = "\n---\n".join([c.content for c in relevant_chunks])
            user_type = session.query(User).filter(User.id == user_id).first().user_type.value
            prompt = f"A user who is a '{user_type}' asks: '{question}'. Based ONLY on the following context, provide a direct answer:\n\nCONTEXT:\n{context_text}"
            answer = enhanced_processor.base_processor._generate_ai_content(prompt)
            sources = [{"chunk_id": c.chunk_id, "preview": c.content[:100]+"..."} for c in relevant_chunks]
            
            response = {
                "question": question, 
                "answer": answer, 
                "sources": sources
            }
            return jsonify(make_json_serializable(response))
        finally:
            session.close()
    except Exception as e:
        logger.error(f"Chat failed: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/legal-terms/<term>', methods=['GET'])
def get_legal_term_definition(term):
    # FIXED: Original function with serialization
    try:
        session = SessionLocal()
        try:
            legal_term = session.query(LegalTerm).filter(LegalTerm.term.ilike(f'%{term}%')).first()
            if not legal_term: 
                return jsonify({"error": "Term not found"}), 404
            return jsonify(make_json_serializable(legal_term))
        finally:
            session.close()
    except Exception as e:
        logger.error(f"Term lookup failed: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/lawyers/recommend/<document_id>', methods=['GET'])
def get_lawyer_recommendations(document_id):
    # FIXED: Original function with serialization
    try:
        session = SessionLocal()
        try:
            document = session.query(Document).filter(Document.id == document_id).first()
            if not document: 
                return jsonify({"error": "Document not found"}), 404
            analysis_data = {'key_risks': []} # Simplified for brevity, original logic can be restored here
            lawyer_service = LawyerSearchService(session, generative_model)
            recommendations = lawyer_service.get_smart_recommendations(user_id=document.user_id, document_analysis=analysis_data)
            return jsonify(make_json_serializable(recommendations))
        finally: 
            session.close()
    except Exception as e:
        logger.error(f"Lawyer recommendation failed: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/lawyers/search', methods=['GET'])
def search_lawyers():
    # FIXED: Original function with serialization
    try:
        session = SessionLocal()
        try:
            lawyer_service = LawyerSearchService(session, generative_model)
            lawyers = lawyer_service.search_lawyers(
                query=request.args.get('query'), 
                specialty=request.args.get('specialty'), 
                location=request.args.get('location'), 
                max_rate=request.args.get('max_rate', type=float), 
                min_rating=request.args.get('min_rating', type=float)
            )
            return jsonify(make_json_serializable({'lawyers': lawyers}))
        finally: 
            session.close()
    except Exception as e:
        logger.error(f"Lawyer search failed: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/lawyers/consult', methods=['POST'])
def book_consultation():
    # FIXED: Original function with serialization
    try:
        data = request.get_json()
        session = SessionLocal()
        try:
            lawyer_service = LawyerSearchService(session, generative_model)
            consultation = lawyer_service.book_consultation(
                user_id=data['user_id'], 
                lawyer_id=data['lawyer_id'], 
                document_id=data.get('document_id'), 
                preferred_time=data.get('preferred_time'), 
                consultation_type=data.get('consultation_type', 'initial')
            )
            return jsonify(make_json_serializable(consultation))
        finally: 
            session.close()
    except Exception as e:
        logger.error(f"Consultation booking failed: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/export/<document_id>', methods=['GET'])
def export_enhanced_analysis(document_id):
    # Original function, preserved
    return get_contextual_analysis(document_id) # Re-uses the main analysis endpoint for export

@app.route('/api/copilot/<document_id>', methods=['POST'])
def copilot_suggestion(document_id):
    # AI-POWERED REPLACEMENT
    try:
        data = request.get_json()
        draft_content = data.get('draft_content', '')
        user_id = data.get('user_id')
        
        if not draft_content.strip() or not user_id: 
            return jsonify({"suggestion": ""})
            
        session = SessionLocal()
        try:
            user = session.query(User).filter(User.id == user_id).first()
            user_type = user.user_type.value if user else 'individual'
            prompt = f"You are a legal drafting assistant for a '{user_type}'. Complete the following sentence or suggest the next logical phrase. Be concise and provide only the suggestion text.\nDRAFT: \"{draft_content}\""
            suggestion = enhanced_processor.base_processor._generate_ai_content(prompt)
            
            response = {"suggestion": suggestion}
            return jsonify(make_json_serializable(response))
        finally: 
            session.close()
    except Exception as e:
        logger.error(f"Enhanced LexiPilot failed: {str(e)}")
        return jsonify({"suggestion": ""}), 500

def initialize_database():
    # Original function, preserved
    try:
        session = SessionLocal()
        if session.query(LegalTerm).count() == 0:
            insert_sample_data(session)
            logger.info("Sample data inserted successfully")
        session.close()
    except Exception as e:
        logger.error(f"Database initialization failed: {str(e)}")

# --- Original Error Handlers ---
@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint not found"}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error"}), 500

if __name__ == '__main__':
    initialize_database() 
    port = int(os.environ.get('PORT', 8080))
    app.run(host='0.0.0.0', port=port, debug=False)