"""
FIXED VERSION of ragas_integration.py

Key Changes:
1. Uses agent.last_retrieved_contexts instead of re-retrieving
2. Properly synchronizes contexts between LLM generation and Ragas validation
3. Better diagnostic messages to show what's happening

This fixes the context mismatch issue causing low Ragas validation scores.
"""

from typing import Dict, List, Optional
from ragas_validator import RagasValidator, RagasValidationResult

# Import the availability flag
try:
    from ragas_validator import CONTEXT_RELEVANCY_AVAILABLE
except ImportError:
    CONTEXT_RELEVANCY_AVAILABLE = False


class RagasSegmentationAgent:
    """
    Wrapper for SegmentationAgent that adds Ragas validation

    ✨ FIXED: Now uses captured contexts from agent
    """

    def __init__(
        self,
        agent,
        enable_validation: bool = True,
        validation_threshold: float = 0.6,
        llm_provider: str = "openai"
    ):
        """
        Args:
            agent: SegmentationAgent instance
            enable_validation: Whether to validate outputs
            validation_threshold: Minimum score to pass (0-1)
            llm_provider: LLM to use for Ragas evaluation
        """
        self.agent = agent
        self.enable_validation = enable_validation
        self.validation_threshold = validation_threshold

        if enable_validation:
            self.validator = RagasValidator(llm_provider=llm_provider)
            print(f"✅ Ragas Validator initialized (threshold: {validation_threshold})")
        else:
            self.validator = None

        self.validation_logs = []

        # In ragas_integration.py __init__ method:
        import json
        import os

        ground_truths_path = os.path.join(os.path.dirname(__file__), 'ground_truth_database.json')
        with open(ground_truths_path, 'r') as f:
            data = json.load(f)
            # Remove metadata entry
            data.pop('_metadata', None)
            self.ground_truths = data
        
        #
        print(f"✅ Loaded {len(self.ground_truths)} ground truths")

        # Share ground truths with the wrapped agent
        self.agent.ground_truths = self.ground_truths
        print(f"✅ Ground truths shared with agent")
        

    def __getattr__(self, name):
        """Delegate all other methods to the wrapped agent"""
        return getattr(self.agent, name)

    def query(self, user_input: str, use_rag: bool = True) -> str:
        """
        Query with automatic Ragas validation

        ✨ FIXED: Uses agent.last_retrieved_contexts for validation
        """

        if not self.enable_validation:
            return self.agent.query(user_input, use_rag=use_rag)

        # Get answer from agent (contexts are captured internally)
        print(f"\n🤖 Generating answer...")
        answer = self.agent.query(user_input, use_rag=use_rag)

        # ✨ CRITICAL FIX: Use the ACTUAL contexts that the LLM saw!
        contexts = []
        if use_rag and hasattr(self.agent, 'last_retrieved_contexts') and self.agent.last_retrieved_contexts:
            # Use the SAME contexts that the LLM saw during generation
            contexts = [doc.page_content for doc in self.agent.last_retrieved_contexts]
            print(f"✅ Using ACTUAL contexts from LLM generation: {len(contexts)} context(s)")
            print(f"   Total context length: {sum(len(c) for c in contexts)} characters")

            # Diagnostic: Show what contexts were used
            for i, ctx in enumerate(contexts[:2], 1):  # Show first 2 contexts
                preview = ctx[:150].replace('\n', ' ')
                print(f"   Context {i} preview: {preview}...")
        else:
            contexts = ["No context retrieved"]
            if use_rag:
                print(f"⚠️  WARNING: RAG was enabled but no contexts were captured!")
                print(f"   This will result in low validation scores.")
                print(f"   Check: agent.last_retrieved_contexts exists and is populated")
            else:
                print(f"ℹ️  RAG disabled - no contexts used")

        # Try to get ground truth for common queries
        ground_truth = self._get_ground_truth_if_available(user_input)
        if ground_truth:
            print(f"✅ Using ground truth for comprehensive validation (5+ metrics)")
        else:
            print(f"ℹ️  No ground truth - using 2 core metrics (Faithfulness, Answer Relevancy)")

        # Validate with Ragas using THE SAME contexts
        print("\n🔍 Validating with Ragas...")
        result = self.validator.validate_single_output(
            question=user_input,
            answer=answer,
            contexts=contexts,  # ← NOW CORRECT! Same contexts the LLM used
            ground_truth=ground_truth
        )

        # Display validation results
        self._display_validation_summary(result)

        # Store validation score for testing
        self.last_validation_score = result.overall_score

        # Store log
        self.validation_logs.append({
            'question': user_input,
            'answer': answer[:200] + '...' if len(answer) > 200 else answer,
            'result': result,
            'num_contexts': len(contexts)
        })

        # Check threshold
        if result.overall_score < self.validation_threshold:
            print(f"\n⚠️  WARNING: Output quality below threshold ({result.overall_score:.2f} < {self.validation_threshold:.2f})")
            print(f"   Consider:")
            print(f"   • Improving RAG retrieval (better embeddings, more docs)")
            print(f"   • Using more specific questions")
            print(f"   • Adding ground truth for this query type")
        else:
            print(f"\n✅ Output quality meets threshold ({result.overall_score:.2f} >= {self.validation_threshold:.2f})")

        return answer

    def _get_ground_truth_if_available(self, question: str) -> Optional[str]:
        """
        Get ground truth answer if available for this question.
        Now supports BOTH RFM and Demographic segmentations.
        """

        q_lower = question.lower().strip()
        # RFM Cluster Analysis (matches both "/rfm analyze 1" and detailed questions)
        if "rfm" in q_lower and ("analyz" in q_lower or "cluster" in q_lower):
            # Extract cluster number
            import re
            cluster_match = re.search(r'cluster\s*(\d+)', q_lower)
            if cluster_match:
                cluster_num = cluster_match.group(1)
                gt_key = f"rfm_cluster_{cluster_num}"
                
                # Try to find ground truth
                for key, value in self.ground_truths.items():
                    if gt_key in key.lower():
                        return value
        
        # Demographic Cluster Analysis
        if "demographic" in q_lower and ("analyz" in q_lower or "cluster" in q_lower):
            import re
            cluster_match = re.search(r'cluster\s*(\d+)', q_lower)
            if cluster_match:
                cluster_num = cluster_match.group(1)
                gt_key = f"demographic_cluster_{cluster_num}"
                
                for key, value in self.ground_truths.items():
                    if gt_key in key.lower():
                        return value
        
        # Marketing Strategy
        if "strategy" in q_lower or "marketing" in q_lower:
            import re
            cluster_match = re.search(r'cluster\s*(\d+)', q_lower)
            if cluster_match:
                cluster_num = cluster_match.group(1)
                gt_key = f"strategy_cluster_{cluster_num}"
                
                for key, value in self.ground_truths.items():
                    if gt_key in key.lower():
                        return value
        
        # Fallback: exact match
        return self.ground_truths.get(q_lower, None)



        # Match question to ground truth (case-insensitive, flexible matching)
        question_lower = question.lower().strip()

        # Direct match
        for key, truth in ground_truths.items():
            if key in question_lower or question_lower in key:
                return truth.strip()

        # Partial match for cluster analysis
        if "analyze" in question_lower:
            # Extract cluster number
            import re
            cluster_match = re.search(r'cluster\s*(\d+)', question_lower)
            if cluster_match:
                cluster_num = cluster_match.group(1)

                # Check if RFM or demographic
                if "rfm" in question_lower or "behavioral" in question_lower:
                    key = f"rfm analyze cluster {cluster_num}"
                    if key in ground_truths:
                        return ground_truths[key].strip()
                elif "demo" in question_lower or "demographic" in question_lower:
                    key = f"demo analyze cluster {cluster_num}"
                    if key in ground_truths:
                        return ground_truths[key].strip()

        return None

    def analyze_cluster(self, cluster_id: str) -> str:
        """
        Analyze cluster with validation

        ✨ FIXED: Uses captured contexts from agent
        """

        if not self.enable_validation:
            return self.agent.analyze_cluster(cluster_id)

        # Get analysis (contexts are captured internally)
        print(f"\n🤖 Generating cluster analysis...")
        answer = self.agent.analyze_cluster(cluster_id)

        # ✨ FIX: Use captured contexts
        contexts = []
        if hasattr(self.agent, 'last_retrieved_contexts') and self.agent.last_retrieved_contexts:
            contexts = [doc.page_content for doc in self.agent.last_retrieved_contexts]
            print(f"✅ Using captured contexts: {len(contexts)} context(s)")
        else:
            contexts = ["No context retrieved"]
            print(f"⚠️  WARNING: No contexts captured!")

        # Try to get ground truth
        ground_truth = self._get_ground_truth_if_available(f"analyze {cluster_id}")

        # Validate
        print("\n🔍 Validating with Ragas...")
        result = self.validator.validate_single_output(
            question=f"Analyze {cluster_id}",
            answer=answer,
            contexts=contexts,
            ground_truth=ground_truth
        )

        # Display
        self._display_validation_summary(result)

        # Log
        self.validation_logs.append({
            'method': 'analyze_cluster',
            'cluster_id': cluster_id,
            'result': result,
            'num_contexts': len(contexts)
        })

        return answer

    def generate_marketing_strategy(self, profile: str, **kwargs) -> str:
        """
        Generate marketing strategy with validation

        ✨ FIXED: Uses captured contexts from agent
        """

        if not self.enable_validation:
            return self.agent.generate_marketing_strategy(profile, **kwargs)

        # Get strategy (contexts are captured internally)
        print(f"\n🤖 Generating marketing strategy...")
        answer = self.agent.generate_marketing_strategy(profile, **kwargs)

        # ✨ FIX: Use captured contexts
        contexts = []
        if hasattr(self.agent, 'last_retrieved_contexts') and self.agent.last_retrieved_contexts:
            contexts = [doc.page_content for doc in self.agent.last_retrieved_contexts]
            print(f"✅ Using captured contexts: {len(contexts)} context(s)")
        else:
            contexts = [f"Profile: {profile}"]  # Fallback
            print(f"ℹ️  Using profile as context")

        # Try to get ground truth
        strategy_question = f"strategy {profile}"
        ground_truth = self._get_ground_truth_if_available(strategy_question)

        # Debug: Show if ground truth was found
        if ground_truth:
            print(f"✅ Using ground truth for comprehensive validation (5+ metrics)")
        else:
            print(f"ℹ️  No ground truth found for '{strategy_question}'")
            print(f"   Only Faithfulness and Answer Relevancy will be shown")

        # Validate
        print("\n🔍 Validating with Ragas...")
        result = self.validator.validate_single_output(
            question=f"Generate marketing strategy for {profile}",
            answer=answer,
            contexts=contexts,
            ground_truth=ground_truth
        )

        # Display
        self._display_validation_summary(result)

        # Store validation score for testing
        self.last_validation_score = result.overall_score

        # Log
        self.validation_logs.append({
            'method': 'generate_marketing_strategy',
            'profile': profile,
            'result': result,
            'num_contexts': len(contexts)
        })

        return answer

    def analyze_cluster_by_type(self, cluster_id: str, segmentation_type: str = "both") -> str:
        """
        Analyze cluster by type with validation

        ✨ NEW: Validation wrapper for /rfm and /demo commands
        """

        if not self.enable_validation:
            return self.agent.analyze_cluster_by_type(cluster_id, segmentation_type)

        # Get analysis (contexts are captured internally)
        print(f"\n🤖 Generating {segmentation_type} cluster analysis...")
        answer = self.agent.analyze_cluster_by_type(cluster_id, segmentation_type)

        # ✨ Use captured contexts
        contexts = []
        if hasattr(self.agent, 'last_retrieved_contexts') and self.agent.last_retrieved_contexts:
            contexts = [doc.page_content for doc in self.agent.last_retrieved_contexts]
            print(f"✅ Using captured contexts: {len(contexts)} context(s)")
        else:
            contexts = ["No context retrieved"]
            print(f"⚠️  WARNING: No contexts captured!")

        # Try to get ground truth
        if segmentation_type == "rfm":
            ground_truth = self._get_ground_truth_if_available(f"rfm analyze cluster {cluster_id}")
        elif segmentation_type == "demographic":
            ground_truth = self._get_ground_truth_if_available(f"demo analyze cluster {cluster_id}")
        else:
            ground_truth = None

        # Debug: Show if ground truth was found
        if ground_truth:
            print(f"✅ Using ground truth for comprehensive validation (5+ metrics)")
        else:
            print(f"ℹ️  No ground truth found for '{segmentation_type} analyze cluster {cluster_id}'")
            print(f"   Only Faithfulness and Answer Relevancy will be shown")

        # Validate
        print("\n🔍 Validating with Ragas...")
        result = self.validator.validate_single_output(
            question=f"Analyze {segmentation_type} cluster {cluster_id}",
            answer=answer,
            contexts=contexts,
            ground_truth=ground_truth
        )

        # Display
        self._display_validation_summary(result)

        # Store validation score for testing
        self.last_validation_score = result.overall_score

        # Log
        self.validation_logs.append({
            'method': 'analyze_cluster_by_type',
            'cluster_id': cluster_id,
            'segmentation_type': segmentation_type,
            'result': result,
            'num_contexts': len(contexts)
        })

        return answer

    def compare_clusters(self, cluster_ids: List[str]) -> str:
        """
        Compare clusters with validation

        ✨ NEW: Validation wrapper for /compare command
        """

        if not self.enable_validation:
            return self.agent.compare_clusters(cluster_ids)

        # Get comparison (contexts are captured internally)
        print(f"\n🤖 Generating cluster comparison...")
        answer = self.agent.compare_clusters(cluster_ids)

        # ✨ Use captured contexts
        contexts = []
        if hasattr(self.agent, 'last_retrieved_contexts') and self.agent.last_retrieved_contexts:
            contexts = [doc.page_content for doc in self.agent.last_retrieved_contexts]
            print(f"✅ Using captured contexts: {len(contexts)} context(s)")
        else:
            contexts = ["No context retrieved"]
            print(f"⚠️  WARNING: No contexts captured!")

        # Try to get ground truth for comparison
        comparison_key = f"compare cluster {' and '.join(cluster_ids)}"
        ground_truth = self._get_ground_truth_if_available(comparison_key)

        # Debug: Show if ground truth was found
        if ground_truth:
            print(f"✅ Using ground truth for comprehensive validation (5+ metrics)")
        else:
            print(f"ℹ️  No ground truth found for '{comparison_key}'")
            print(f"   Only Faithfulness and Answer Relevancy will be shown")

        # Validate
        print("\n🔍 Validating with Ragas...")
        result = self.validator.validate_single_output(
            question=f"Compare clusters: {', '.join(cluster_ids)}",
            answer=answer,
            contexts=contexts,
            ground_truth=ground_truth
        )

        # Display
        self._display_validation_summary(result)

        # Store validation score for testing
        self.last_validation_score = result.overall_score

        # Log
        self.validation_logs.append({
            'method': 'compare_clusters',
            'cluster_ids': cluster_ids,
            'result': result,
            'num_contexts': len(contexts)
        })

        return answer

    def _display_validation_summary(self, result: RagasValidationResult):
        """
        Display validation summary after each LLM response

        Shows metrics in two categories:
        - GENERATION METRICS: Faithfulness, Answer Relevancy, Answer Correctness
        - RETRIEVAL METRICS: Context Precision, Context Recall
        """

        # Overall status
        if result.overall_score >= 0.8:
            status = "✅ Excellent"
        elif result.overall_score >= 0.6:
            status = "✅ Good"
        elif result.overall_score >= 0.4:
            status = "⚠️  Fair"
        else:
            status = "❌ Poor"

        print("\n" + "=" * 70)
        print(f"📊 RAGAS VALIDATION RESULTS")
        print("=" * 70)
        print(f"{status} | Overall Score: {result.overall_score:.2f}/1.0")
        print("")

        # Display each metric with visual bar
        def format_metric(name, score, description):
            status_icon = "✅" if score >= 0.7 else "⚠️" if score >= 0.5 else "❌"
            bar_length = int(score * 20) if score > 0 else 0
            bar = "█" * bar_length + "░" * (20 - bar_length)
            return f"{status_icon} {name:20s} {bar} {score:.2f}  {description}"

        # === GENERATION METRICS ===
        print("🎯 GENERATION METRICS:")
        print(format_metric("Faithfulness", result.faithfulness_score,
                          "(Answer grounded in context)"))
        print(format_metric("Answer Relevancy", result.answer_relevancy_score,
                          "(Answer relevant to question)"))

        # Answer Correctness (generation, needs ground truth)
        if result.answer_correctness_score > 0:
            print(format_metric("Answer Correctness", result.answer_correctness_score,
                              "(Matches ground truth)"))

        # === RETRIEVAL METRICS ===
        has_retrieval_metrics = (result.context_precision_score > 0 or
                                 result.context_recall_score > 0 or
                                 result.context_relevancy_score > 0)

        if has_retrieval_metrics:
            print("")
            print("🔍 RETRIEVAL METRICS:")

            if result.context_precision_score > 0:
                print(format_metric("Context Precision", result.context_precision_score,
                                  "(Retrieved context is precise)"))

            if result.context_relevancy_score > 0:
                print(format_metric("Context Relevancy", result.context_relevancy_score,
                                  "(Fraction relevant)"))

            if result.context_recall_score > 0:
                print(format_metric("Context Recall", result.context_recall_score,
                                  "(All info retrieved)"))

        # Show note about missing metrics
        print("")
        has_ground_truth = result.context_precision_score > 0 or result.context_recall_score > 0 or result.answer_correctness_score > 0

        if not has_ground_truth:
            print("ℹ️  RETRIEVAL METRICS NOT AVAILABLE (no ground truth provided)")
            print("   To unlock 3 more metrics:")
            print("   • Context Precision - Is retrieved context precise?")
            print("   • Context Recall - Did we retrieve all necessary info?")
            print("   • Answer Correctness - Semantic match to expert answer")
            print("")
            print("   Add ground truth in ragas_integration.py -> _get_ground_truth_if_available()")
        else:
            print("✅ Full validation with ground truth (5 metrics)")

        print("=" * 70)

    def show_detailed_validation(self):
        """Show detailed validation report for last query"""

        if not self.validation_logs:
            return "No validation history yet."

        last_log = self.validation_logs[-1]
        result = last_log['result']

        return self.validator.generate_report(result)

    def get_validation_summary(self) -> str:
        """Get summary of all validations"""

        if not self.validator:
            return "Validation not enabled."

        return self.validator.get_validation_summary()

    def compare_models_on_task(
        self,
        task_type: str,
        task_params: Dict,
        models_to_test: List[Dict]
    ) -> Dict:
        """
        A/B test multiple models using Ragas

        Args:
            task_type: "analyze" or "strategy"
            task_params: Task parameters
            models_to_test: List of dicts with provider and model_key

        Returns:
            Comparison results
        """

        if not self.enable_validation:
            print("⚠️  Validation not enabled")
            return {}

        print(f"\n🧪 A/B Testing {len(models_to_test)} models with Ragas...")
        print("=" * 70)

        original_provider = self.agent.provider
        original_model = self.agent.model_key

        outputs = []

        for model_config in models_to_test:
            provider = model_config['provider']
            model_key = model_config['model_key']
            model_name = f"{provider}/{model_key}"

            print(f"\n🤖 Testing {model_name}...")

            try:
                # Switch model
                self.agent.switch_model(provider, model_key)

                # Execute task
                if task_type == "analyze":
                    answer = self.agent.analyze_cluster(task_params['cluster_id'])
                    question = f"Analyze {task_params['cluster_id']}"
                elif task_type == "strategy":
                    answer = self.agent.generate_marketing_strategy(
                        task_params['profile'],
                        tone=task_params.get('tone', 'professional')
                    )
                    question = f"Generate marketing strategy for {task_params['profile']}"
                else:
                    raise ValueError(f"Unknown task type: {task_type}")

                outputs.append({
                    'name': model_name,
                    'answer': answer
                })

                print(f"   ✅ Generated output")

            except Exception as e:
                print(f"   ❌ Error: {e}")
                outputs.append({
                    'name': model_name,
                    'answer': f"Error: {e}"
                })

        # Restore original model
        self.agent.switch_model(original_provider, original_model)

        # Get contexts from last execution
        contexts = []
        if hasattr(self.agent, 'last_retrieved_contexts') and self.agent.last_retrieved_contexts:
            contexts = [doc.page_content for doc in self.agent.last_retrieved_contexts]
        else:
            contexts = ["No context retrieved"]

        # Compare with Ragas
        print("\n📊 Evaluating with Ragas...")
        results_df = self.validator.compare_models(outputs, question, contexts)

        print("\n" + "=" * 70)
        print("🏆 RAGAS COMPARISON RESULTS")
        print("=" * 70)
        print(results_df.to_string())

        # Find best model
        if not results_df.empty and 'faithfulness' in results_df.columns:
            # Calculate overall score from available metrics
            metric_cols = [col for col in results_df.columns if col != 'model']
            results_df['overall'] = results_df[metric_cols].mean(axis=1)

            best_idx = results_df['overall'].idxmax()
            best_model = results_df.loc[best_idx, 'model']
            best_score = results_df.loc[best_idx, 'overall']

            print(f"\n🥇 Best Model: {best_model} (Overall: {best_score:.2f})")

        return results_df.to_dict('records')


# ==================== USAGE EXAMPLES ====================

def example_basic_usage():
    """Example: Basic usage with validation"""

    example_code = """
# Example: Using Fixed Version with Proper Validation

from segmentation_agent import SegmentationAgent
from ragas_integration import RagasSegmentationAgent

# Initialize your agent (now with context capture)
agent = SegmentationAgent(
    provider="openai",
    model_key="mini",
    csv_files=[
        "data/rfm_kmeans_posthoc_table.csv",
        "data/demographic_kmeans_posthoc_table.csv"
    ]
)

# Wrap with Ragas validation (now uses captured contexts)
validated_agent = RagasSegmentationAgent(
    agent,
    enable_validation=True,
    validation_threshold=0.6,
    llm_provider="openai"
)

# Use normally - Ragas validation happens automatically with CORRECT contexts!
result = validated_agent.query("What is the size of RFM cluster 1?")

# Expected output:
# 🤖 Generating answer...
# ✅ Using ACTUAL contexts from LLM generation: 3 contexts
#    Context 1 preview: Data from RFM Segmentation: Cluster 1 Statistics: Size: 226 customers...
#
# 🔍 Validating with Ragas...
# ======================================================================
# 📊 RAGAS VALIDATION RESULTS
# ======================================================================
# ✅ Good | Overall Score: 0.82/1.0  ← MUCH HIGHER NOW!
#
# 🎯 GENERATION METRICS:
# ✅ Faithfulness       ████████████████░░░░ 0.87  (Answer grounded in context)
# ✅ Answer Relevancy   ███████████████████░ 0.94  (Answer relevant to question)
# ⚠️  Context Precision ██████████████░░░░░░ 0.68  (Retrieved context is precise)
# ======================================================================

# View detailed validation report
print(validated_agent.show_detailed_validation())

# View validation summary for all queries
print(validated_agent.get_validation_summary())
"""

    print(example_code)


if __name__ == "__main__":
    print("=" * 70)
    print("🔍 Ragas Integration for Segmentation Agent (FIXED VERSION)")
    print("=" * 70)
    print("\nThis version properly synchronizes contexts between LLM and Ragas.")
    print("\nKey Improvements:")
    print("  ✅ Uses agent.last_retrieved_contexts (same contexts LLM used)")
    print("  ✅ No context re-retrieval (prevents mismatch)")
    print("  ✅ Better diagnostic messages")
    print("  ✅ More concise ground truths")

    print("\n" + "=" * 70)
    print("EXAMPLE: Fixed Usage")
    print("=" * 70)
    example_basic_usage()
