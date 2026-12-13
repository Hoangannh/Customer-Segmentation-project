"""
Query Optimizer for Customer Segmentation Agent

This module optimizes queries to improve Ragas validation scores by:
1. Detecting question type
2. Enhancing retrieval strategy
3. Using appropriate prompt templates
4. Ensuring concise, data-grounded responses
"""

import re
from typing import Dict, Optional, Tuple, List
from enum import Enum


class QuestionType(Enum):
    """Types of questions users can ask"""
    METRIC = "metric"  # What is the size/frequency/etc?
    BEHAVIORAL = "behavioral"  # What shopping times/discount behavior?
    STRATEGY = "strategy"  # Generate marketing strategy
    COMPARISON = "comparison"  # Compare two clusters
    GENERAL = "general"  # General questions


class QueryOptimizer:
    """Optimizes queries for better validation scores"""

    def __init__(self):
        # Metric keywords
        self.metric_keywords = [
            'size', 'count', 'frequency', 'recency', 'monetary', 'spend', 'spending',
            'age', 'income', 'household', 'children', 'customers', 'transactions',
            'value', 'average', 'median', 'mode', 'mean'
        ]

        # Behavioral keywords
        self.behavioral_keywords = [
            'shopping time', 'shop', 'discount', 'coupon', 'promotion', 'category',
            'preference', 'behavior', 'behaviour', 'pattern', 'morning', 'afternoon',
            'evening', 'night', 'brand', 'product', 'purchase'
        ]

        # Strategy keywords
        self.strategy_keywords = [
            'strategy', 'marketing', 'campaign', 'retention', 'engagement',
            'loyalty', 'program', 'recommendation', 'approach', 'plan', 'tactic'
        ]

        # Comparison keywords
        self.comparison_keywords = [
            'compare', 'difference', 'differ', 'versus', 'vs', 'between',
            'contrast', 'similar', 'similarity'
        ]

    def detect_question_type(self, question: str) -> QuestionType:
        """Detect the type of question being asked"""
        q_lower = question.lower()

        # Check for comparison (highest priority)
        if any(keyword in q_lower for keyword in self.comparison_keywords):
            return QuestionType.COMPARISON

        # Check for strategy
        if any(keyword in q_lower for keyword in self.strategy_keywords):
            return QuestionType.STRATEGY

        # Check for behavioral patterns
        if any(keyword in q_lower for keyword in self.behavioral_keywords):
            return QuestionType.BEHAVIORAL

        # Check for specific metrics
        if any(keyword in q_lower for keyword in self.metric_keywords):
            return QuestionType.METRIC

        return QuestionType.GENERAL

    def extract_cluster_info(self, question: str) -> Dict[str, Optional[str]]:
        """Extract cluster number and segmentation type from question"""
        q_lower = question.lower()

        # Extract cluster numbers
        cluster_pattern = r'cluster\s*(\d+)'
        cluster_matches = re.findall(cluster_pattern, q_lower)

        # Detect segmentation type
        seg_type = None
        if 'rfm' in q_lower or 'behavioral' in q_lower:
            seg_type = 'rfm'
        elif 'demo' in q_lower or 'demographic' in q_lower or 'profile' in q_lower:
            seg_type = 'demographic'

        return {
            'clusters': cluster_matches,
            'segmentation_type': seg_type,
            'has_cluster': len(cluster_matches) > 0
        }

    def create_optimized_prompt(
        self,
        question: str,
        context: str,
        question_type: QuestionType
    ) -> str:
        """Create an optimized prompt based on question type"""

        if question_type == QuestionType.METRIC:
            # For metric questions: be brief and precise
            return f"""Based ONLY on this data:

{context}

Answer this question with EXACT numbers from the data: {question}

CRITICAL RULES:
- Quote the EXACT metric value from the data
- Use 1-2 sentences maximum
- NO extra explanation or context
- NO invented numbers

Answer:"""

        elif question_type == QuestionType.BEHAVIORAL:
            # For behavioral questions: focus on patterns
            return f"""Based ONLY on this data:

{context}

Answer this question about behavioral patterns: {question}

CRITICAL RULES:
- Quote EXACT percentages and values from the data
- Focus ONLY on the behavior asked about
- Use 2-3 sentences maximum
- NO speculation beyond the data

Answer:"""

        elif question_type == QuestionType.STRATEGY:
            # For strategy questions: allow more creativity but stay grounded
            return f"""Based on this customer data:

{context}

{question}

Create a focused strategy based on the data above.

RULES:
- Start with key data points (quote exact numbers)
- Then provide 3-4 strategic recommendations
- Each recommendation must be derived from the data
- Keep total response under 200 words

Strategy:"""

        elif question_type == QuestionType.COMPARISON:
            # For comparison questions: structured side-by-side
            return f"""Based ONLY on this data:

{context}

{question}

Provide a structured comparison:

1. KEY METRICS (quote exact numbers):
   - Cluster A: [data]
   - Cluster B: [data]

2. MAIN DIFFERENCES (from data):
   - [difference 1]
   - [difference 2]

Keep response under 150 words.

Comparison:"""

        else:  # GENERAL
            # For general questions: balanced approach
            return f"""Based on this cluster data:

{context}

Answer this question: {question}

Provide a data-driven answer using specific numbers from the data.

Answer:"""

    def optimize_retrieval_query(self, question: str, question_type: QuestionType) -> str:
        """Optimize the retrieval query for better RAG results"""

        cluster_info = self.extract_cluster_info(question)

        # Extract key terms for better retrieval
        base_query = question

        if question_type == QuestionType.METRIC:
            # For metrics, be very specific
            if cluster_info['has_cluster']:
                cluster_num = cluster_info['clusters'][0]
                seg_type = cluster_info['segmentation_type'] or 'cluster'
                # Focus retrieval on the specific cluster
                base_query = f"{seg_type} cluster {cluster_num} statistics data"

        elif question_type == QuestionType.BEHAVIORAL:
            # For behavioral, add context keywords
            base_query = f"{question} behavior pattern shopping"

        elif question_type == QuestionType.COMPARISON:
            # For comparison, include both clusters
            if len(cluster_info['clusters']) >= 2:
                cluster1 = cluster_info['clusters'][0]
                cluster2 = cluster_info['clusters'][1]
                seg_type = cluster_info['segmentation_type'] or 'cluster'
                base_query = f"{seg_type} cluster {cluster1} {cluster2} comparison statistics"

        return base_query

    def should_use_few_shot(self, question_type: QuestionType) -> bool:
        """Determine if few-shot prompting should be used"""
        # Disable few-shot for metric questions to stay concise
        if question_type == QuestionType.METRIC:
            return False

        # Enable few-shot for strategy questions
        if question_type == QuestionType.STRATEGY:
            return True

        # Behavioral and comparison work better without few-shot
        return False

    def get_optimal_k(self, question_type: QuestionType) -> int:
        """Get optimal number of contexts to retrieve"""
        if question_type == QuestionType.METRIC:
            # For metrics, retrieve fewer, more focused contexts
            return 2
        elif question_type == QuestionType.COMPARISON:
            # For comparison, need more contexts
            return 5
        else:
            # Default
            return 3


# Singleton instance
_optimizer = None

def get_optimizer() -> QueryOptimizer:
    """Get the global QueryOptimizer instance"""
    global _optimizer
    if _optimizer is None:
        _optimizer = QueryOptimizer()
    return _optimizer


if __name__ == "__main__":
    # Test the optimizer
    optimizer = QueryOptimizer()

    test_questions = [
        "What is the purchase frequency for RFM cluster 1?",
        "What shopping times does demographic cluster 2 prefer?",
        "Generate marketing strategy for RFM cluster 1",
        "Compare RFM cluster 1 and RFM cluster 2",
        "Tell me about the customers"
    ]

    print("=" * 70)
    print("QUERY OPTIMIZER TEST")
    print("=" * 70)

    for q in test_questions:
        print(f"\nQuestion: {q}")
        q_type = optimizer.detect_question_type(q)
        cluster_info = optimizer.extract_cluster_info(q)
        use_few_shot = optimizer.should_use_few_shot(q_type)
        optimal_k = optimizer.get_optimal_k(q_type)

        print(f"  Type: {q_type.value}")
        print(f"  Clusters: {cluster_info['clusters']}")
        print(f"  Segmentation: {cluster_info['segmentation_type']}")
        print(f"  Use few-shot: {use_few_shot}")
        print(f"  Retrieve K: {optimal_k}")
