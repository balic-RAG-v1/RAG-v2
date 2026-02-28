"""
Monitoring and A/B Testing for RAG System
Track performance, accuracy, and continuous improvement
"""

import time
import logging
from typing import Dict, List, Optional
from datetime import datetime
import json
from prometheus_client import Counter, Histogram, Gauge

logger = logging.getLogger(__name__)

# Metrics
query_accuracy = Gauge('rag_query_accuracy', 'Query accuracy percentage')
response_time = Histogram('rag_response_time_seconds', 'Response time distribution')
retrieval_accuracy = Gauge('rag_retrieval_accuracy', 'Document retrieval accuracy')
user_satisfaction = Gauge('rag_user_satisfaction', 'User satisfaction score')

class RAGMonitor:
    """
    Monitor RAG system performance and accuracy
    """
    
    def __init__(self):
        self.query_logs = []
        self.performance_metrics = {
            "total_queries": 0,
            "successful_queries": 0,
            "failed_queries": 0,
            "avg_response_time": 0.0,
            "accuracy": 0.0
        }
    
    def log_query(
        self,
        question: str,
        answer: str,
        response_time: float,
        sources: List[Dict],
        accuracy_score: Optional[float] = None
    ):
        """
        Log query for monitoring and analysis
        """
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "question": question,
            "answer": answer,
            "response_time": response_time,
            "num_sources": len(sources),
            "accuracy_score": accuracy_score
        }
        
        self.query_logs.append(log_entry)
        
        # Update metrics
        self.performance_metrics["total_queries"] += 1
        if response_time < 2.0:
            self.performance_metrics["successful_queries"] += 1
        else:
            self.performance_metrics["failed_queries"] += 1
        
        # Update Prometheus metrics
        query_accuracy.set(accuracy_score * 100 if accuracy_score else 0)
        response_time.observe(response_time)
    
    def calculate_accuracy(self, test_results: List[Dict]) -> float:
        """
        Calculate overall system accuracy
        """
        correct = sum(1 for r in test_results if r["correct"])
        total = len(test_results)
        accuracy = (correct / total) * 100 if total > 0 else 0
        
        self.performance_metrics["accuracy"] = accuracy
        retrieval_accuracy.set(accuracy)
        
        return accuracy
    
    def get_performance_report(self) -> Dict:
        """
        Generate performance report
        """
        if self.performance_metrics["total_queries"] > 0:
            self.performance_metrics["avg_response_time"] = sum(
                log["response_time"] for log in self.query_logs
            ) / len(self.query_logs)
        
        return {
            "metrics": self.performance_metrics,
            "recent_queries": self.query_logs[-10:],  # Last 10 queries
            "status": "healthy" if self.performance_metrics["accuracy"] >= 90 else "needs_attention"
        }


class ABTesting:
    """
    A/B testing framework for RAG system improvements
    """
    
    def __init__(self):
        self.variants = {
            "baseline": {"weight": 0.5, "metrics": []},
            "variant_a": {"weight": 0.25, "metrics": []},
            "variant_b": {"weight": 0.25, "metrics": []}
        }
    
    def assign_variant(self, user_id: str) -> str:
        """
        Assign user to A/B test variant
        """
        import random
        rand = random.random()
        
        if rand < 0.5:
            return "baseline"
        elif rand < 0.75:
            return "variant_a"
        else:
            return "variant_b"
    
    def track_variant_performance(self, variant: str, metrics: Dict):
        """
        Track performance metrics for each variant
        """
        self.variants[variant]["metrics"].append(metrics)
    
    def get_winner(self) -> str:
        """
        Determine winning variant based on metrics
        """
        variant_scores = {}
        
        for variant, data in self.variants.items():
            if data["metrics"]:
                avg_accuracy = sum(m["accuracy"] for m in data["metrics"]) / len(data["metrics"])
                avg_response_time = sum(m["response_time"] for m in data["metrics"]) / len(data["metrics"])
                
                # Score = accuracy - (response_time penalty)
                score = avg_accuracy - (avg_response_time * 10)
                variant_scores[variant] = score
        
        return max(variant_scores, key=variant_scores.get) if variant_scores else "baseline"

