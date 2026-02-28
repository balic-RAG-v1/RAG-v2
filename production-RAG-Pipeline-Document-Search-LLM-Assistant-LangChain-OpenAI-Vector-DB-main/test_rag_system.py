"""
Test suite for RAG System
Evaluates accuracy, response time, and retrieval quality
"""

import pytest
import time
from rag_pipeline import EnterpriseRAGSystem

def test_document_loading():
    """Test document loading functionality"""
    rag = EnterpriseRAGSystem()
    documents = rag.load_documents(["test_documents/sample.pdf"])
    assert len(documents) > 0

def test_chunking():
    """Test document chunking"""
    rag = EnterpriseRAGSystem()
    documents = rag.load_documents(["test_documents/sample.pdf"])
    chunks = rag.chunk_documents(documents)
    assert len(chunks) > len(documents)  # Should create multiple chunks

def test_embeddings_creation():
    """Test embeddings generation"""
    rag = EnterpriseRAGSystem()
    documents = rag.load_documents(["test_documents/sample.pdf"])
    chunks = rag.chunk_documents(documents)
    rag.create_embeddings(chunks)
    assert rag.vector_store is not None

def test_query_response_time():
    """Test query response time (<2 seconds)"""
    rag = EnterpriseRAGSystem()
    # Setup (load, chunk, embed)
    documents = rag.load_documents(["test_documents/sample.pdf"])
    chunks = rag.chunk_documents(documents)
    rag.create_embeddings(chunks)
    
    qa_chain = rag.create_qa_chain()
    
    start_time = time.time()
    result = rag.query("What is the main topic?", qa_chain)
    response_time = time.time() - start_time
    
    assert response_time < 2.0, f"Response time {response_time}s exceeds 2s threshold"
    assert "answer" in result

def test_retrieval_accuracy():
    """Test retrieval accuracy (90%+)"""
    rag = EnterpriseRAGSystem()
    # Setup
    documents = rag.load_documents(["test_documents/sample.pdf"])
    chunks = rag.chunk_documents(documents)
    rag.create_embeddings(chunks)
    
    test_questions = [
        "What is the refund policy?",
        "How do I contact support?"
    ]
    
    ground_truth = [
        {"expected_answer": "30 days"},
        {"expected_answer": "email"}
    ]
    
    results = rag.evaluate_retrieval(test_questions, ground_truth)
    assert results["accuracy"] >= 90, f"Accuracy {results['accuracy']}% below 90% threshold"

def test_hybrid_retrieval():
    """Test hybrid retrieval (vector + keyword)"""
    rag = EnterpriseRAGSystem()
    documents = rag.load_documents(["test_documents/sample.pdf"])
    chunks = rag.chunk_documents(documents)
    rag.create_embeddings(chunks)
    
    assert rag.ensemble_retriever is not None
    assert rag.bm25_retriever is not None

if __name__ == "__main__":
    pytest.main([__file__, "-v"])

