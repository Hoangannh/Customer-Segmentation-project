"""
Ragas-Based LLM Output Validator for Customer Segmentation Agent

This module uses Ragas framework to evaluate:
1. Faithfulness - Is the answer grounded in the context?
2. Answer Relevancy - How relevant is the answer to the question?
3. Context Precision - How relevant is the retrieved context?
4. Context Recall - Did we retrieve all relevant context?
5. Context Relevancy - What fraction of retrieved context is relevant?
6. Answer Correctness - Semantic similarity to ground truth
"""

import os
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import pandas as pd
from datetime import datetime

# Ragas imports
RAGAS_AVAILABLE = False
try:
    from ragas import evaluate
    print("✓ ragas.evaluate imported")
    
    # Use new import path to avoid deprecation warnings
    try:
        from ragas.metrics import (
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
            answer_correctness,
        )
        print("✓ Using ragas.metrics (core)")
        
        # Try to import context_relevancy (may not be available in all versions)
        try:
            from ragas.metrics import context_relevancy
            CONTEXT_RELEVANCY_AVAILABLE = True
            print("✓ context_relevancy available")
        except ImportError:
            CONTEXT_RELEVANCY_AVAILABLE = False
            print("⚠️ context_relevancy not available in this Ragas version")
            # Create a dummy function for compatibility
            context_relevancy = None
            
    except ImportError:
        print("⚠️ Could not import all metrics")
        CONTEXT_RELEVANCY_AVAILABLE = False
    
    from datasets import Dataset
    print("✓ datasets.Dataset imported")
    
    RAGAS_AVAILABLE = True
    print("✅ Ragas fully loaded and available!")
    
except ImportError as e:
    RAGAS_AVAILABLE = False
    print(f"❌ Ragas import failed: {e}")
    print("Install with: pip install ragas datasets langchain-openai")


@dataclass
class RagasValidationResult:
    """Container for Ragas validation results"""
    faithfulness_score: float
    answer_relevancy_score: float
    context_precision_score: float
    context_recall_score: float
    context_relevancy_score: float
    answer_correctness_score: float
    overall_score: float
    timestamp: str
    details: Dict
    
    def __post_init__(self):
        if not hasattr(self, 'timestamp') or self.timestamp is None:
            self.timestamp = datetime.now().isoformat()
    
    def __repr__(self):
        return f"""
RagasValidationResult:
  Faithfulness: {self.faithfulness_score:.2f}
  Answer Relevancy: {self.answer_relevancy_score:.2f}
  Context Precision: {self.context_precision_score:.2f}
  Context Recall: {self.context_recall_score:.2f}
  Context Relevancy: {self.context_relevancy_score:.2f}
  Answer Correctness: {self.answer_correctness_score:.2f}
  Overall Score: {self.overall_score:.2f}
"""


class RagasValidator:
    """
    Ragas-based validator for segmentation agent outputs
    
    Uses Ragas metrics to evaluate:
    - Faithfulness: Is the answer faithful to the context?
    - Answer Relevancy: Is the answer relevant to the question?
    - Context Precision: Is the retrieved context precise?
    - Context Recall: Did we recall all relevant context?
    - Context Relevancy: What fraction of context is relevant?
    - Answer Correctness: Semantic correctness
    """
    
    def __init__(self, llm_provider: str = "openai", embedding_provider: str = "openai"):
        """
        Initialize Ragas validator
        
        Args:
            llm_provider: LLM to use for evaluation (openai, google, etc.)
            embedding_provider: Embedding model provider
        """
        if not RAGAS_AVAILABLE:
            print("\n" + "=" * 70)
            print("❌ RAGAS INSTALLATION ERROR")
            print("=" * 70)
            print("\nRagas is not properly installed. Please run:")
            print("\n  pip install ragas")
            print("  pip install datasets")
            print("  pip install langchain-openai")
            print("\nThen restart your agent.")
            print("=" * 70)
            raise ImportError(
                "Ragas is not installed. Install with: pip install ragas datasets langchain-openai"
            )
        
        self.llm_provider = llm_provider
        self.embedding_provider = embedding_provider
        self.validation_history = []
        
        # Initialize LLM and embeddings for Ragas
        self._setup_ragas_models()
    
    def _setup_ragas_models(self):
        """Setup LLM and embedding models for Ragas"""
        
        if self.llm_provider == "openai":
            from langchain_openai import ChatOpenAI, OpenAIEmbeddings
            
            self.llm = ChatOpenAI(
                model="gpt-4o-mini",
                temperature=0
            )
            self.embeddings = OpenAIEmbeddings(
                model="text-embedding-3-small"
            )
        
        elif self.llm_provider == "google":
            from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
            
            self.llm = ChatGoogleGenerativeAI(
                model="gemini-2.5-flash",
                temperature=0
            )
            self.embeddings = GoogleGenerativeAIEmbeddings(
                model="models/embedding-001"
            )
        
        else:
            raise ValueError(f"Unsupported LLM provider: {self.llm_provider}")
    
    def validate_single_output(
        self,
        question: str,
        answer: str,
        contexts: List[str],
        ground_truth: Optional[str] = None
    ) -> RagasValidationResult:
        """
        Validate a single LLM output using Ragas metrics
        
        Args:
            question: User's question/query
            answer: LLM's generated answer
            contexts: Retrieved context chunks used for generation
            ground_truth: Optional ground truth answer for comparison
            
        Returns:
            RagasValidationResult with all metrics
        """
        
        # Sanitize inputs to prevent type errors in Ragas
        def sanitize_text(text):
            """Convert to string and clean up any problematic characters"""
            if text is None:
                return ""
            text = str(text)
            # Remove any null bytes or problematic characters
            text = text.replace('\x00', '').strip()
            return text if text else "No content"
        
        # Clean all inputs
        question = sanitize_text(question)
        answer = sanitize_text(answer)
        contexts = [sanitize_text(ctx) for ctx in contexts if ctx]
        
        # Ensure we have at least one context
        if not contexts:
            contexts = ["No context available"]
        
        if ground_truth:
            ground_truth = sanitize_text(ground_truth)
        
        # Prepare data for Ragas
        data = {
            'question': [question],
            'answer': [answer],
            'contexts': [contexts],
        }
        
        # Ragas 0.4.3 requires 'reference' field for context_precision
        # If no ground truth provided, use the answer itself as reference
        if ground_truth:
            data['reference'] = [ground_truth]
        else:
            # Use answer as reference for metrics that need it
            data['reference'] = [answer]
        
        # Convert to Ragas dataset format
        try:
            dataset = Dataset.from_dict(data)
        except Exception as e:
            print(f"❌ Failed to create dataset: {e}")
            return self._create_zero_result(f"Dataset creation failed: {e}")
        
        # Select metrics based on what's available and what we have
        # In Ragas 0.4.3, these metrics work:
        # - faithfulness: needs question, answer, contexts
        # - answer_relevancy: needs question, answer, contexts
        # - context_precision: needs question, contexts, reference (ground_truth)
        # - context_recall: needs question, contexts, reference (ground_truth)
        # - answer_correctness: needs question, answer, reference (ground_truth)
        
        metrics = [
            faithfulness,
            answer_relevancy,
        ]
        
        # Only add context_precision if we have ground truth (reference)
        # because in 0.4.3 it requires reference
        if ground_truth:
            metrics.append(context_precision)
        
        # Add context_relevancy if available in this version
        if CONTEXT_RELEVANCY_AVAILABLE and context_relevancy is not None:
            metrics.append(context_relevancy)
        
        # Add metrics that explicitly require ground truth
        if ground_truth:
            metrics.extend([
                context_recall,
                answer_correctness
            ])
        
        # Run evaluation with error handling
        try:
            result = evaluate(
                dataset,
                metrics=metrics,
                llm=self.llm,
                embeddings=self.embeddings,
                raise_exceptions=False  # Don't raise exceptions, return NaN instead
            )
            
            # Extract scores with robust type handling
            try:
                df = result.to_pandas()
                if df.empty:
                    raise ValueError("Evaluation returned empty DataFrame")
                
                raw_scores = df.iloc[0].to_dict()
                
                # Filter to only actual metric scores (not metadata)
                metric_names = ['faithfulness', 'answer_relevancy', 'context_precision', 
                               'context_recall', 'context_relevancy', 'answer_correctness']
                
                # Convert all scores to floats and filter to actual metrics
                def safe_float(value):
                    """Safely convert any value to float"""
                    try:
                        if value is None or pd.isna(value):
                            return 0.0
                        return float(value)
                    except (ValueError, TypeError):
                        return 0.0
                
                scores = {k: safe_float(v) for k, v in raw_scores.items() if k in metric_names}
                
                # Calculate overall score (average of available metrics)
                valid_scores = [v for v in scores.values() if isinstance(v, (int, float)) and v > 0]
                overall = sum(valid_scores) / len(valid_scores) if valid_scores else 0.0
                
            except Exception as score_error:
                print(f"⚠️  Error extracting scores: {score_error}")
                # Use default scores
                scores = {
                    'faithfulness': 0.0,
                    'answer_relevancy': 0.0,
                }
                overall = 0.0
            
            validation_result = RagasValidationResult(
                faithfulness_score=scores.get('faithfulness', 0.0),
                answer_relevancy_score=scores.get('answer_relevancy', 0.0),
                context_precision_score=scores.get('context_precision', 0.0) if ground_truth else 0.0,
                context_recall_score=scores.get('context_recall', 0.0) if ground_truth else 0.0,
                context_relevancy_score=scores.get('context_relevancy', 0.0) if CONTEXT_RELEVANCY_AVAILABLE else 0.0,
                answer_correctness_score=scores.get('answer_correctness', 0.0) if ground_truth else 0.0,
                overall_score=overall,
                timestamp=datetime.now().isoformat(),
                details=scores
            )
            
            # Store in history
            self.validation_history.append({
                'question': question,
                'answer': answer[:200] + '...' if len(answer) > 200 else answer,
                'result': validation_result,
                'timestamp': validation_result.timestamp
            })
            
            return validation_result
            
        except Exception as e:
            print(f"❌ Ragas evaluation failed: {e}")
            import traceback
            traceback.print_exc()
            # Return zero scores on failure
            return self._create_zero_result(str(e))
    
    def _create_zero_result(self, error_msg: str) -> RagasValidationResult:
        """Create a zero-score result when evaluation fails"""
        return RagasValidationResult(
            faithfulness_score=0.0,
            answer_relevancy_score=0.0,
            context_precision_score=0.0,
            context_recall_score=0.0,
            context_relevancy_score=0.0,
            answer_correctness_score=0.0,
            overall_score=0.0,
            timestamp=datetime.now().isoformat(),
            details={'error': error_msg}
        )
    
    def validate_batch(
        self,
        questions: List[str],
        answers: List[str],
        contexts_list: List[List[str]],
        ground_truths: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Validate multiple outputs in batch
        
        Args:
            questions: List of questions
            answers: List of answers
            contexts_list: List of context lists
            ground_truths: Optional list of ground truth answers
            
        Returns:
            DataFrame with validation results
        """
        
        # Prepare data
        data = {
            'question': questions,
            'answer': answers,
            'contexts': contexts_list,
        }
        
        # Add reference field (required by context_precision in Ragas 0.4.3)
        if ground_truths:
            data['reference'] = ground_truths
        else:
            # Use answers as reference if no ground truth
            data['reference'] = answers
        
        dataset = Dataset.from_dict(data)
        
        # Select metrics
        metrics = [
            faithfulness,
            answer_relevancy,
        ]
        
        # Only add context_precision if we have ground truth
        if ground_truths:
            metrics.append(context_precision)
        
        # Add context_relevancy if available
        if CONTEXT_RELEVANCY_AVAILABLE and context_relevancy is not None:
            metrics.append(context_relevancy)
        
        if ground_truths:
            metrics.extend([
                context_recall,
                answer_correctness
            ])
        
        # Evaluate
        try:
            result = evaluate(
                dataset,
                metrics=metrics,
                llm=self.llm,
                embeddings=self.embeddings
            )
            
            return result.to_pandas()
            
        except Exception as e:
            print(f"❌ Batch evaluation failed: {e}")
            return pd.DataFrame()
    
    def validate_agent_output(
        self,
        agent,
        question: str,
        ground_truth: Optional[str] = None
    ) -> Tuple[str, RagasValidationResult]:
        """
        Validate output from a segmentation agent
        
        Args:
            agent: SegmentationAgent instance
            question: Question to ask
            ground_truth: Optional ground truth answer
            
        Returns:
            Tuple of (answer, validation_result)
        """
        
        # Get answer from agent
        answer = agent.query(question, use_rag=True)
        
        # Get contexts from agent's RAG
        contexts = []
        if hasattr(agent, 'vector_store') and agent.vector_store:
            search_results = agent.semantic_search(question, k=3)
            contexts = [doc.page_content for doc in search_results]
        
        if not contexts:
            contexts = ["No context retrieved"]
        
        # Validate
        result = self.validate_single_output(
            question=question,
            answer=answer,
            contexts=contexts,
            ground_truth=ground_truth
        )
        
        return answer, result
    
    def get_validation_summary(self) -> str:
        """Get summary of all validations"""
        
        if not self.validation_history:
            return "No validations performed yet."
        
        summary = []
        summary.append("\n" + "=" * 70)
        summary.append("📊 VALIDATION SUMMARY")
        summary.append("=" * 70)
        summary.append(f"\nTotal validations: {len(self.validation_history)}")
        
        # Calculate averages
        avg_faithfulness = sum(v['result'].faithfulness_score for v in self.validation_history) / len(self.validation_history)
        avg_relevancy = sum(v['result'].answer_relevancy_score for v in self.validation_history) / len(self.validation_history)
        avg_precision = sum(v['result'].context_precision_score for v in self.validation_history) / len(self.validation_history)
        avg_context_relevancy = sum(v['result'].context_relevancy_score for v in self.validation_history) / len(self.validation_history)
        avg_overall = sum(v['result'].overall_score for v in self.validation_history) / len(self.validation_history)
        
        summary.append(f"\nAverage Scores:")
        summary.append(f"  Faithfulness:      {avg_faithfulness:.2f}")
        summary.append(f"  Answer Relevancy:  {avg_relevancy:.2f}")
        summary.append(f"  Context Precision: {avg_precision:.2f}")
        
        # Only show context relevancy if available
        if CONTEXT_RELEVANCY_AVAILABLE:
            avg_context_relevancy = sum(v['result'].context_relevancy_score for v in self.validation_history) / len(self.validation_history)
            summary.append(f"  Context Relevancy: {avg_context_relevancy:.2f}")
        
        summary.append(f"  Overall:           {avg_overall:.2f}")
        
        # Check for validations with ground truth
        with_ground_truth = [v for v in self.validation_history if v['result'].context_recall_score > 0]
        if with_ground_truth:
            avg_recall = sum(v['result'].context_recall_score for v in with_ground_truth) / len(with_ground_truth)
            avg_correctness = sum(v['result'].answer_correctness_score for v in with_ground_truth) / len(with_ground_truth)
            summary.append(f"  Context Recall:    {avg_recall:.2f}")
            summary.append(f"  Answer Correctness:{avg_correctness:.2f}")
        
        summary.append("\n" + "=" * 70)
        
        return "\n".join(summary)
    
    def generate_report(self, validation_result: RagasValidationResult) -> str:
        """
        Generate a detailed validation report
        
        Args:
            validation_result: RagasValidationResult to report on
            
        Returns:
            Formatted report string
        """
        
        report = []
        report.append("\n" + "=" * 70)
        report.append("📋 DETAILED VALIDATION REPORT")
        report.append("=" * 70)
        report.append(f"\nTimestamp: {validation_result.timestamp}")
        report.append(f"Overall Score: {validation_result.overall_score:.2f}/1.0")
        
        # Status indicator
        if validation_result.overall_score >= 0.8:
            report.append("Status: ✅ Excellent")
        elif validation_result.overall_score >= 0.6:
            report.append("Status: ✅ Good")
        elif validation_result.overall_score >= 0.4:
            report.append("Status: ⚠️  Fair")
        else:
            report.append("Status: ❌ Poor")
        
        report.append("\n" + "-" * 70)
        report.append("METRIC BREAKDOWN")
        report.append("-" * 70)
        
        # Faithfulness
        score = validation_result.faithfulness_score
        status = "✅" if score >= 0.7 else "⚠️" if score >= 0.5 else "❌"
        bar = "█" * int(score * 20) + "░" * (20 - int(score * 20))
        report.append(f"\n{status} Faithfulness:       {bar} {score:.2f}")
        report.append("   (Is answer grounded in context?)")
        
        # Answer Relevancy
        score = validation_result.answer_relevancy_score
        status = "✅" if score >= 0.7 else "⚠️" if score >= 0.5 else "❌"
        bar = "█" * int(score * 20) + "░" * (20 - int(score * 20))
        report.append(f"{status} Answer Relevancy:   {bar} {score:.2f}")
        report.append("   (Is answer relevant to question?)")
        
        # Context Precision
        score = validation_result.context_precision_score
        status = "✅" if score >= 0.7 else "⚠️" if score >= 0.5 else "❌"
        bar = "█" * int(score * 20) + "░" * (20 - int(score * 20))
        report.append(f"{status} Context Precision:  {bar} {score:.2f}")
        report.append("   (Is retrieved context precise?)")
        
        # Context Relevancy (if available)
        if CONTEXT_RELEVANCY_AVAILABLE and validation_result.context_relevancy_score > 0:
            score = validation_result.context_relevancy_score
            status = "✅" if score >= 0.7 else "⚠️" if score >= 0.5 else "❌"
            bar = "█" * int(score * 20) + "░" * (20 - int(score * 20))
            report.append(f"{status} Context Relevancy:  {bar} {score:.2f}")
            report.append("   (Fraction of context that's relevant)")
        
        # Context Recall (if available)
        if validation_result.context_recall_score > 0:
            score = validation_result.context_recall_score
            status = "✅" if score >= 0.7 else "⚠️" if score >= 0.5 else "❌"
            bar = "█" * int(score * 20) + "░" * (20 - int(score * 20))
            report.append(f"{status} Context Recall:     {bar} {score:.2f}")
            report.append("   (Did we retrieve all relevant context?)")
        
        # Answer Correctness (if available)
        if validation_result.answer_correctness_score > 0:
            score = validation_result.answer_correctness_score
            status = "✅" if score >= 0.7 else "⚠️" if score >= 0.5 else "❌"
            bar = "█" * int(score * 20) + "░" * (20 - int(score * 20))
            report.append(f"{status} Answer Correctness: {bar} {score:.2f}")
            report.append("   (Semantic similarity to ground truth)")
        
        # Interpretation
        report.append("\n💡 Interpretation:")
        overall = validation_result.overall_score
        if overall >= 0.8:
            report.append("   ✅ Excellent - High quality output")
        elif overall >= 0.6:
            report.append("   ✅ Good - Minor improvements possible")
        elif overall >= 0.4:
            report.append("   ⚠️  Fair - Several issues detected")
        else:
            report.append("   ❌ Poor - Significant quality issues")
        
        report.append("\n" + "=" * 70)
        
        return "\n".join(report)
    
    def compare_models(
        self,
        models: List[Dict],
        question: str,
        contexts: List[str],
        ground_truth: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Compare multiple model outputs using Ragas
        
        Args:
            models: List of dicts with 'name' and 'answer' keys
            question: The question being answered
            contexts: Retrieved contexts
            ground_truth: Optional ground truth answer
            
        Returns:
            DataFrame comparing all models
        """
        
        questions = [question] * len(models)
        answers = [model['answer'] for model in models]
        contexts_list = [contexts] * len(models)
        ground_truths = [ground_truth] * len(models) if ground_truth else None
        
        # Validate batch
        results = self.validate_batch(questions, answers, contexts_list, ground_truths)
        
        # Add model names
        results['model'] = [model['name'] for model in models]
        
        # Reorder columns
        cols = ['model'] + [col for col in results.columns if col != 'model']
        results = results[cols]
        
        return results


if __name__ == "__main__":
    if RAGAS_AVAILABLE:
        print("🚀 Ragas Validator - Ready for use!")
        print("\nKey Metrics:")
        print("  • Faithfulness - Answer grounded in context")
        print("  • Answer Relevancy - Answer relevant to question")
        print("  • Context Precision - Retrieved context is precise")
        print("  • Context Relevancy - Fraction of context that's relevant")
        print("  • Context Recall - All relevant context retrieved (needs ground truth)")
        print("  • Answer Correctness - Semantic similarity (needs ground truth)")
    else:
        print("❌ Ragas not installed")
        print("\nInstall with: pip install ragas datasets langchain-openai")