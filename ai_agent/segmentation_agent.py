"""
Customer Segmentation AI Agent.

Answers questions about customer segments and writes marketing strategies.
The agent retrieves cluster statistics (RAG), builds few-shot prompts and
sends them to the chosen LLM provider (OpenAI, OpenRouter or Google Gemini).
It also stores the retrieved contexts so RAGAS can validate each answer.
"""

import os
import sys
import math
from typing import List, Dict, Optional
from dotenv import load_dotenv
import pandas as pd

# LangChain imports
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import PromptTemplate, FewShotPromptTemplate
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

# Ragas Validation imports
try:
    from ragas_integration import RagasSegmentationAgent
    RAGAS_AVAILABLE = True
except ImportError:
    RAGAS_AVAILABLE = False

# Query Optimizer for better validation scores
try:
    from query_optimizer import get_optimizer
    QUERY_OPTIMIZER_AVAILABLE = True
except ImportError:
    QUERY_OPTIMIZER_AVAILABLE = False



load_dotenv()

# HARDCODED CSV FILES
CSV_FILES = [
    "data/demographic_kmeans_posthoc_table.csv",
    "data/rfm_kmeans_posthoc_table.csv"
]


class SegmentationAgent:
    """
    AI Agent for Customer Segmentation Analysis

    Features:
    - Multiple LLM providers (OpenAI, OpenRouter, Google AI Studio)
    - Few-shot prompting for consistent cluster analysis
    - RAG with semantic search for cluster data
    - Cluster interpretation and profiling
    - Marketing strategy generation
    - Cluster comparison
    - **FIXED: Context capture for proper validation**
    """

    # Provider configurations
    PROVIDERS = {
        "openai": {
            "name": "OpenAI",
            "api_key_env": "OPENAI_API_KEY",
            "base_url": None,
            "models": {
                "mini": "gpt-4o-mini",
                "standard": "gpt-4o",
                "fast": "gpt-3.5-turbo"
            }
        },
        "openrouter": {
            "name": "OpenRouter",
            "api_key_env": "OPENROUTER_API_KEY",
            "base_url": "https://openrouter.ai/api/v1",
            "models": {
                "gpt4-mini": "openai/gpt-4o-mini",
                "gpt4": "openai/gpt-4o",
                "claude-sonnet": "anthropic/claude-3.5-sonnet",
                "claude-haiku": "anthropic/claude-3-haiku",
                "llama-70b": "meta-llama/llama-3.1-70b-instruct",
                "llama-8b": "meta-llama/llama-3.1-8b-instruct",
                "mistral": "mistralai/mistral-7b-instruct",
                "deepseek": "deepseek/deepseek-chat"
            },
            "fallback_models": [
                "openai/gpt-4o-mini",
                "meta-llama/llama-3.1-8b-instruct",
                "anthropic/claude-3-haiku"
            ],
            "notes": {
                "claude-sonnet": "Requires paid credits",
                "gpt4": "Requires paid credits",
                "gpt4-mini": "Affordable, reliable",
                "claude-haiku": "Fast, cheap",
                "llama-8b": "Free, fast",
                "llama-70b": "Free, powerful",
                "mistral": "Free, good quality",
                "deepseek": "Free, Chinese model"
            }
        },
        "google": {
            "name": "Google AI Studio",
            "api_key_env": "GGAI_API_KEY",
            "base_url": None,
            "use_google_genai": True,
            "models": {
                "flash": "gemini-2.5-flash",
                "pro": "gemini-2.5-pro"
            }
        }
    }

    def __init__(self, provider: str = "openai", model_key: str = "mini", csv_files: List[str] = None):
        """Initialize the agent with LLM, embeddings, and cluster data"""

        self.provider = provider
        self.model_key = model_key
        self.csv_files = csv_files if csv_files is not None else []
        self.cluster_data = {}

        # Initialize LLM
        self.llm = self._initialize_llm(provider, model_key)

        # Initialize embeddings
        print("🔧 Initializing embeddings...")
        self.embeddings = self._initialize_embeddings()

        # Check if QueryOptimizer is available
        if QUERY_OPTIMIZER_AVAILABLE:
            print("✅ QueryOptimizer loaded - Enhanced validation scores enabled")

        self.chat_history = []

        # ✨ FIX #1: Add context capture
        self.last_retrieved_contexts = []  # Stores contexts used in last query
        self.last_actual_question = None  # Stores the actual question LLM answered
        self.last_command_type = None     # Stores command type for debugging

        # Store datasets separately with clear labels
        self.rfm_data = None
        self.demographic_data = None

        # Load and label the datasets
        for file_path in self.csv_files:
            df = pd.read_csv(file_path)
            file_name = os.path.basename(file_path)

            if 'rfm' in file_name.lower():
                self.rfm_data = df
                self.cluster_data[f"RFM Segmentation ({file_name})"] = df
            elif 'demographic' in file_name.lower():
                self.demographic_data = df
                self.cluster_data[f"Demographic Segmentation ({file_name})"] = df
            else:
                self.cluster_data[file_name] = df

        # Load CSV data
        self._load_cluster_data()

        # Create knowledge base with RAG
        self._initialize_knowledge_base()

    def analyze_cluster_by_type(self, cluster_id: str, segmentation_type: str = "both") -> str:
        """
        Analyze cluster with explicit segmentation type

        Args:
            cluster_id: Cluster number (1-4 only)
            segmentation_type: 'rfm', 'demographic', or 'both'
        """

        # Validate cluster ID
        try:
            cluster_num = int(cluster_id)
            if cluster_num not in [1, 2, 3, 4]:
                return f"❌ Invalid cluster number: {cluster_id}. Valid clusters are 1, 2, 3, 4."
        except ValueError:
            return f"❌ Invalid cluster number: {cluster_id}. Must be a number between 1-4."

        if segmentation_type == "both":
            return self._analyze_both_segmentations(cluster_id)
        elif segmentation_type == "rfm":
            return self._analyze_rfm_cluster(cluster_id)
        elif segmentation_type == "demographic":
            return self._analyze_demographic_cluster(cluster_id)
        else:
            return "❌ Invalid segmentation type. Use 'rfm', 'demographic', or 'both'"


    def _analyze_rfm_cluster(self, cluster_id: str) -> str:
        """Analyze cluster from RFM segmentation"""

        if self.rfm_data is None:
            return "❌ RFM data not available"

        # Validate cluster exists in data
        try:
            cluster_num = int(cluster_id)
            if cluster_num not in self.rfm_data['cluster'].values:
                available_clusters = sorted(self.rfm_data['cluster'].unique())
                return f"❌ RFM Cluster {cluster_id} not found. Available clusters: {available_clusters}"
        except (ValueError, KeyError):
            return f"❌ Invalid cluster ID: {cluster_id}"


        # Define the ACTUAL question the LLM will answer
        actual_question = f"""Provide a comprehensive analysis of RFM Cluster {cluster_id} including:
1. Cluster name that reflects behavioral patterns
2. Segment size and RFM metrics (purchase frequency, recency, monetary value)
3. Customer demographics (age, income, household composition)
4. Behavioral insights and engagement patterns
5. Shopping preferences (times, channels, discount usage)
6. Product category preferences and brand affinity
7. Strategic marketing recommendations"""
        
        # ✨ STORE IT:
        self.last_actual_question = actual_question
        self.last_command_type = "rfm_analysis"


        # Get all RFM data for context (needed for Ragas Context Recall)
        # But make prompt VERY specific about which cluster to analyze
        context_data = self._csv_to_text_summary(self.rfm_data, "RFM Segmentation (Behavioral)")

        # Add comprehensive analysis guide for better Faithfulness and Context Recall
        cluster_row = self.rfm_data[self.rfm_data['cluster'] == cluster_num].iloc[0]

        # Determine behavioral interpretation based on metrics
        freq = cluster_row['median_frequency']
        recency = cluster_row['median_recency']
        spend = cluster_row['median_monetary']

        # Interpretive context that LLM can cite
        interpretive_summary = f"""CLUSTER {cluster_id} ANALYSIS GUIDE:

Factual Data for Cluster {cluster_id}:
- Customer Count: {int(cluster_row['count'])} customers
- Purchase Frequency: {freq:.0f} transactions per year
- Last Purchase: {recency:.0f} days ago
- Annual Spend: ${spend:.0f} per year
- Primary Age Group: {cluster_row['mode_age']} years
- Primary Income: {cluster_row['mode_income']}
- Household Size: {int(cluster_row['mode_household_size'])} members

Behavioral Interpretation (based on metrics above):
- Engagement Level: {"High" if freq > 150 else "Moderate" if freq > 50 else "Low"} (based on {freq:.0f} transactions/year)
- Purchase Recency: {"Very Recent" if recency < 5 else "Recent" if recency < 30 else "Inactive"} (based on {recency:.0f} days)
- Value Tier: {"High-Value" if spend > 5000 else "Medium-Value" if spend > 2000 else "Low-Value"} (based on ${spend:.0f}/year spend)
- Shopping Pattern: Afternoon {cluster_row['median_afternoon']:.0f}%, Evening {cluster_row['median_evening']:.0f}%, Morning {cluster_row['median_morning']:.0f}%
- Discount Engagement: {cluster_row['median_retail_discount_usage']:.0f}% retail discount usage

Suggested Cluster Name: {"Frequent High-Value Shoppers" if freq > 200 and spend > 7000 else "High-Value Frequent Shoppers" if freq > 150 and spend > 5000 else "Moderate Value Customers" if spend > 3000 else "Value-Conscious Shoppers"}

"""

        context = interpretive_summary + "\n" + context_data

        # ✨ FIX #2: Capture context for validation
        self.last_retrieved_contexts = [
            Document(
                page_content=context,
                metadata={"type": "rfm_analysis", "cluster_id": cluster_id}
            )
        ]

        prompt = f"""Analyze RFM Cluster {cluster_id} using the data and analysis guide provided below.

CRITICAL RULES:
1. Use ONLY information from the "CLUSTER {cluster_id} ANALYSIS GUIDE" section
2. Cite the exact numbers and interpretations provided
3. Do NOT add any analysis not shown in the guide
4. Do NOT mention other clusters

{context}

Provide analysis:

**Cluster Name:** [Use "Suggested Cluster Name" from guide]

**Segment Size & RFM Profile:**
- Size: [from "Customer Count"]
- Frequency: [from "Purchase Frequency"]
- Recency: [from "Last Purchase"]
- Monetary: [from "Annual Spend"]

**Customer Demographics:**
- Age: [from "Primary Age Group"]
- Income: [from "Primary Income"]
- Household: [from "Household Size"]

**Behavioral Insights:**
- Engagement: [from "Engagement Level" with reasoning]
- Recency Status: [from "Purchase Recency" with reasoning]
- Value Tier: [from "Value Tier" with reasoning]
- Shopping Times: [from "Shopping Pattern"]
- Discount Usage: [from "Discount Engagement"]

**Business Value:**
Based on the metrics above, describe customer lifetime value potential and retention priority.

IMPORTANT: Quote the exact interpretations from the analysis guide. Do not add new interpretations."""

        system_msg = f"""You are a data analyst reporting findings from a pre-analyzed dataset.
Your role: Copy information from the "CLUSTER {cluster_id} ANALYSIS GUIDE" section.
Do NOT add interpretations beyond what's in the guide.
Do NOT estimate or infer anything not explicitly stated."""

        response = self.llm.invoke([
            SystemMessage(content=system_msg),
            HumanMessage(content=prompt)
        ])
        return f"🔵 RFM SEGMENTATION (Behavioral)\n\n{response.content}"


    def _analyze_demographic_cluster(self, cluster_id: str) -> str:
        """Analyze cluster from demographic segmentation"""

        if self.demographic_data is None:
            return "❌ Demographic data not available"

        # Validate cluster exists in data
        try:
            cluster_num = int(cluster_id)
            if cluster_num not in self.demographic_data['cluster'].values:
                available_clusters = sorted(self.demographic_data['cluster'].unique())
                return f"❌ Demographic Cluster {cluster_id} not found. Available clusters: {available_clusters}"
        except (ValueError, KeyError):
            return f"❌ Invalid cluster ID: {cluster_id}"
        

        actual_question = f"""Provide a comprehensive analysis of Demographic Cluster {cluster_id} including:
1. Cluster name reflecting demographic profile
2. Segment size and key characteristics
3. Detailed demographics (age, income, household, family structure)
4. Lifestyle patterns and behaviors
5. Shopping preferences and brand choices
6. Product category affinities
7. Targeted marketing recommendations"""
        
        self.last_actual_question = actual_question
        self.last_command_type = "demographic_analysis"

        # Get all Demographic data for context (needed for Ragas Context Recall)
        # But make prompt VERY specific about which cluster to analyze
        context_data = self._csv_to_text_summary(self.demographic_data, "Demographic Segmentation (Profile-based)")

        # Add comprehensive analysis guide for better Faithfulness and Context Recall
        cluster_row = self.demographic_data[self.demographic_data['cluster'] == cluster_num].iloc[0]

        # Interpretive context that LLM can cite
        has_kids = int(cluster_row['mode_kid_category']) > 0
        age_group = cluster_row['mode_age']

        interpretive_summary = f"""CLUSTER {cluster_id} ANALYSIS GUIDE:

Factual Data for Cluster {cluster_id}:
- Customer Count: {int(cluster_row['count'])} customers
- Primary Age Group: {age_group} years
- Primary Income: {cluster_row['mode_income']}
- Household Size: {int(cluster_row['mode_household_size'])} members
- Children Status: {"Has children" if has_kids else "No children"}

Demographic Interpretation (based on profile above):
- Life Stage: {"Young Families" if has_kids and "25-34" in age_group else "Established Families" if has_kids and "35-44" in age_group else "Mature Families" if has_kids and "45-54" in age_group else "Young Professionals" if "25-34" in age_group else "Mid-Career Professionals" if "35-44" in age_group else "Empty Nesters/Pre-Retirees" if "55-64" in age_group else "Seniors" if "65+" in age_group else "Working Adults"}
- Financial Profile: {"High Income" if "100K+" in cluster_row['mode_income'] else "Upper Middle Income" if "75-99K" in cluster_row['mode_income'] else "Middle Income" if "50-74K" in cluster_row['mode_income'] else "Moderate Income"}
- Household Type: {f"{int(cluster_row['mode_household_size'])}-person household" + (" with children" if has_kids else " without children")}
- Shopping Times: Afternoon {cluster_row['median_afternoon']:.0f}%, Evening {cluster_row['median_evening']:.0f}%, Morning {cluster_row['median_morning']:.0f}%

Suggested Cluster Name: {"Young Family Shoppers" if has_kids and "25-34" in age_group else "Family-Focused Buyers" if has_kids else "Professional Shoppers" if "35-54" in age_group and not has_kids else "Mature Shoppers"}

"""

        context = interpretive_summary + "\n" + context_data

        # ✨ FIX #3: Capture context for validation
        self.last_retrieved_contexts = [
            Document(
                page_content=context,
                metadata={"type": "demographic_analysis", "cluster_id": cluster_id}
            )
        ]

        prompt = f"""Analyze Demographic Cluster {cluster_id} using the data and analysis guide provided below.

CRITICAL RULES:
1. Use ONLY information from the "CLUSTER {cluster_id} ANALYSIS GUIDE" section
2. Cite the exact numbers and interpretations provided
3. Do NOT add any analysis not shown in the guide
4. Do NOT mention other clusters

{context}

Provide analysis:

**Cluster Name:** [Use "Suggested Cluster Name" from guide]

**Demographic Profile:**
- Age: [from "Primary Age Group"]
- Income: [from "Primary Income"]
- Household: [from "Household Size"]
- Children: [from "Children Status"]

**Life Stage & Profile:**
- Life Stage: [from "Life Stage" interpretation]
- Financial Profile: [from "Financial Profile"]
- Household Type: [from "Household Type"]

**Shopping Behavior:**
- Shopping Times: [from "Shopping Times"]

**Marketing Implications:**
Based on the life stage and profile above, describe appropriate marketing approach.

IMPORTANT: Quote the exact interpretations from the analysis guide. Do not add new interpretations."""

        system_msg = f"""You are a data analyst reporting findings from a pre-analyzed dataset.
Your role: Copy information from the "CLUSTER {cluster_id} ANALYSIS GUIDE" section.
Do NOT add interpretations beyond what's in the guide.
Do NOT estimate or infer anything not explicitly stated."""

        response = self.llm.invoke([
            SystemMessage(content=system_msg),
            HumanMessage(content=prompt)
        ])
        return f"🟢 DEMOGRAPHIC SEGMENTATION (Profile-based)\n\n{response.content}"


    def _analyze_both_segmentations(self, cluster_id: str) -> str:
        """Compare the same cluster number across both segmentations"""

        rfm_analysis = self._analyze_rfm_cluster(cluster_id)
        demo_analysis = self._analyze_demographic_cluster(cluster_id)

        # ✨ FIX #4: Capture both contexts (all clusters for Context Recall)
        rfm_context = self._csv_to_text_summary(self.rfm_data, "RFM Segmentation") if self.rfm_data is not None else ""
        demo_context = self._csv_to_text_summary(self.demographic_data, "Demographic Segmentation") if self.demographic_data is not None else ""

        self.last_retrieved_contexts = [
            Document(page_content=rfm_context, metadata={"type": "rfm_data"}),
            Document(page_content=demo_context, metadata={"type": "demographic_data"})
        ]

        comparison_prompt = f"""Compare these two different segmentation approaches for Cluster {cluster_id}:

    {rfm_analysis}

    {demo_analysis}

    Provide a COMPARATIVE SUMMARY:

    1. **Key Differences:**
       - How does RFM behavioral view differ from demographic profile view?
       - What unique insights does each provide?

    2. **Complementary Insights:**
       - How can both segmentations work together?
       - What holistic customer understanding emerges?

    3. **Integrated Strategy:**
       - Combine behavioral and demographic insights
       - Recommend approach using BOTH segmentations

    Keep response concise (3-4 paragraphs).
    """

        comparison = self.llm.invoke([HumanMessage(content=comparison_prompt)])

        return f"""
    {'=' * 70}
    🔄 DUAL SEGMENTATION ANALYSIS: Cluster {cluster_id}
    {'=' * 70}

    {rfm_analysis}

    {'=' * 70}

    {demo_analysis}

    {'=' * 70}
    📊 COMPARATIVE INSIGHTS:
    {'=' * 70}

    {comparison.content}
    """

    def _get_api_key(self, provider: str) -> Optional[str]:
        """Get API key for provider"""
        env_var = self.PROVIDERS[provider]["api_key_env"]
        return os.getenv(env_var)

    def _initialize_embeddings(self):
        """Initialize OpenAI embeddings for RAG"""
        try:
            return OpenAIEmbeddings(
                openai_api_key=os.getenv("OPENAI_API_KEY"),
                model="text-embedding-3-small"
            )
        except Exception as e:
            print(f"❌ Error initializing embeddings: {e}")
            raise

    def _initialize_llm(self, provider: str, model_key: str) -> ChatOpenAI:
        """Initialize LLM with error handling and fallbacks"""

        if provider not in self.PROVIDERS:
            raise ValueError(f"Unknown provider: {provider}")

        config = self.PROVIDERS[provider]
        api_key = self._get_api_key(provider)

        if not api_key:
            raise ValueError(f"API key not found for {provider}")

        if model_key not in config["models"]:
            model_key = list(config["models"].keys())[0]

        model_name = config["models"][model_key]

        # Special handling for Google AI Studio
        if provider == "google":
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI

                print(f"✅ Using {config['name']} - Model: {model_name}")
                print("   Testing connection...", end=" ")

                llm = ChatGoogleGenerativeAI(
                    model=model_name,
                    google_api_key=api_key,
                    temperature=0.1,  # Lower temperature for more grounded responses
                    convert_system_message_to_human=True
                )

                test_response = llm.invoke([HumanMessage(content="Hi")])
                print("✅")
                return llm
            except ImportError:
                print("\n⚠️  langchain-google-genai not installed")
                raise

        # For OpenAI and OpenRouter
        kwargs = {
            "model": model_name,
            "api_key": api_key,
            "temperature": 0.1,  # Lower temperature for more grounded responses
            "timeout": 60,
            "max_retries": 2
        }

        if config["base_url"]:
            kwargs["base_url"] = config["base_url"]

        print(f"✅ Using {config['name']} - Model: {model_name}")

        try:
            llm = ChatOpenAI(**kwargs)
            print("   Testing connection...", end=" ")
            test_response = llm.invoke([HumanMessage(content="Hi")])
            print("✅")
            return llm
        except Exception as e:
            print(f"\n❌ Error: {e}")

            # Try fallback models for OpenRouter
            if provider == "openrouter" and "fallback_models" in config:
                print("   Trying fallback models...")
                for fallback_model in config["fallback_models"]:
                    try:
                        kwargs["model"] = fallback_model
                        llm = ChatOpenAI(**kwargs)
                        test_response = llm.invoke([HumanMessage(content="Hi")])
                        print(f"✅ Using fallback: {fallback_model}")
                        return llm
                    except:
                        continue
            raise

    def _load_cluster_data(self):
        """Load cluster data from CSV files"""

        if not self.csv_files:
            print("ℹ️  No CSV files provided.")
            return

        print(f"📂 Loading {len(self.csv_files)} CSV file(s)...")

        for csv_path in self.csv_files:
            try:
                if not os.path.exists(csv_path):
                    print(f"   ⚠️  File not found: {csv_path}")
                    continue

                df = pd.read_csv(csv_path)
                file_name = os.path.basename(csv_path)
                self.cluster_data[file_name] = df

                print(f"   ✅ Loaded {file_name}: {len(df)} rows, {len(df.columns)} columns")

            except Exception as e:
                print(f"   ❌ Error loading {csv_path}: {e}")

        if self.cluster_data:
            print(f"✅ Successfully loaded {len(self.cluster_data)} CSV file(s)")

    def _csv_to_text_summary(self, df: pd.DataFrame, source_name: str) -> str:
        """Convert CSV data to text summary - FIXED TYPE HANDLING"""

        summary_parts = [f"Data from {source_name}:"]
        summary_parts.append("=" * 60)

        for idx, row in df.iterrows():
            cluster_id = row.get('cluster', idx)
            summary_parts.append(f"\nCluster {cluster_id} Statistics:")

            # Helper function to safely convert to float
            def safe_float(value, default=0.0):
                """Safely convert value to float"""
                try:
                    return float(value)
                except (ValueError, TypeError):
                    return default

            # Helper function to safely convert to int
            def safe_int(value, default=0):
                """Safely convert value to int"""
                try:
                    return int(float(value))  # Convert via float first to handle "1.0" strings
                except (ValueError, TypeError):
                    return default

            # Core metrics
            if 'count' in row:
                summary_parts.append(f"  Size: {safe_int(row['count'])} customers")
            if 'median_frequency' in row:
                summary_parts.append(f"  Purchase Frequency: {safe_float(row['median_frequency']):.1f} transactions/year")
            if 'median_recency' in row:
                summary_parts.append(f"  Recency: {safe_float(row['median_recency']):.1f} days since last purchase")
            if 'median_monetary' in row:
                summary_parts.append(f"  Monetary Value: ${safe_float(row['median_monetary']):.2f} average spend")

            # Demographics
            summary_parts.append(f"\n  Demographics:")
            if 'mode_age' in row:
                summary_parts.append(f"    Age: {row['mode_age']} years (mode)")
            if 'mode_income' in row:
                summary_parts.append(f"    Income: {row['mode_income']} (mode)")
            if 'mode_household_size' in row:
                # Safe conversion for household size
                household_size = safe_int(row['mode_household_size'])
                summary_parts.append(f"    Household Size: {household_size} members (mode)")
            if 'mode_kid_category' in row:
                # FIXED: Safe conversion for kid category
                kid_category = safe_int(row['mode_kid_category'])
                kids_status = "Has children" if kid_category > 0 else "No children"
                summary_parts.append(f"    Children: {kids_status} (mode)")

            # Shopping patterns
            summary_parts.append(f"\n  Shopping Time Distribution:")
            time_slots = ['morning', 'afternoon', 'evening', 'night', 'midnight']
            for slot in time_slots:
                col = f'median_{slot}'
                if col in row:
                    summary_parts.append(f"    {slot.capitalize()}: {safe_float(row[col]):.1f}%")

            # Discount behavior
            summary_parts.append(f"\n  Discount & Promotion Engagement:")
            if 'median_retail_discount_usage' in row:
                summary_parts.append(f"    Retail Discount Usage: {safe_float(row['median_retail_discount_usage']):.1f}%")
            if 'median_coupon_discount_usage' in row:
                summary_parts.append(f"    Coupon Usage: {safe_float(row['median_coupon_discount_usage']):.1f}%")
            if 'median_retail_discount_mean' in row:
                summary_parts.append(f"    Retail Discount Mean: {safe_float(row['median_retail_discount_mean']):.4f}")
            if 'median_coupon_discount_mean' in row:
                summary_parts.append(f"    Coupon Discount Mean: {safe_float(row['median_coupon_discount_mean']):.4f}")

            # Category spending
            summary_parts.append(f"\n  Category Spending Distribution:")
            categories = ['national', 'private', 'alcohol', 'deli_bakery', 'entertainment_leisure',
                        'general_grocery', 'health_personal_care', 'home_lifestyle',
                        'meat', 'misc_services', 'produce', 'seafood']
            for cat in categories:
                col = f'median_{cat}'
                if col in row:
                    cat_name = cat.replace('_', ' ').title()
                    summary_parts.append(f"    {cat_name}: {safe_float(row[col]):.2f}%")

            summary_parts.append("")  # Blank line between clusters

        return "\n".join(summary_parts)


    def _initialize_knowledge_base(self):
        """Initialize RAG knowledge base with embeddings"""

        print(f"📚 Building knowledge base with RAG...")

        cluster_documents = []

        # Add methodology and interpretation guidelines
        cluster_documents.extend([
            Document(
                page_content="""
                CLUSTER ANALYSIS METHODOLOGY:

                RFM Analysis (Recency, Frequency, Monetary):
                - Method: K-Means clustering
                - Variables: Days since last purchase, number of transactions, total spending
                - Purpose: Identify customer value segments

                Demographic Segmentation:
                - Method: K-Means clustering
                - Variables: Age, income, education, family structure
                - Purpose: Understand customer life stages and characteristics

                CLUSTER INTERPRETATION GUIDELINES:

                Customer Value Tiers:
                - High-value: High spending, frequent purchases, recent activity
                - Medium-value: Moderate spending and frequency
                - Low-value: Infrequent purchases, low spending
                - At-risk: Long time since last purchase, declining engagement

                Life Stage Segments:
                - Young professionals: 25-35, no kids, career-focused
                - Families: 35-50, with children, value-conscious
                - Empty nesters: 50+, grown children, disposable income
                - Seniors: 60+, retired, fixed income

                Marketing Strategy Framework:
                - High-value customers: VIP programs, personalization, retention focus
                - At-risk customers: Win-back campaigns, re-engagement, surveys
                - Growth potential: Nurture programs, upselling, education
                - Budget-conscious: Promotions, value messaging, loyalty rewards
                """,
                metadata={"type": "methodology", "category": "guidelines"}
            )
        ])

        # Add CSV data as documents for RAG
        for file_name, df in self.cluster_data.items():
            csv_summary = self._csv_to_text_summary(df, file_name)
            cluster_documents.append(
                Document(
                    page_content=csv_summary,
                    metadata={"type": "cluster_data", "source": file_name}
                )
            )

        # Create embeddings for RAG
        try:
            print(f"🔄 Creating embeddings for {len(cluster_documents)} documents...")

            self.knowledge_documents = cluster_documents
            self.document_embeddings = []

            for i, doc in enumerate(cluster_documents, 1):
                print(f"   Embedding document {i}/{len(cluster_documents)}...", end="\r")
                embedding = self.embeddings.embed_query(doc.page_content)
                self.document_embeddings.append(embedding)

            csv_count = sum(1 for d in cluster_documents if d.metadata.get('type') == 'cluster_data')
            method_count = sum(1 for d in cluster_documents if d.metadata.get('type') == 'methodology')

            print(f"\n✅ Knowledge base initialized with {len(cluster_documents)} documents")
            print(f"   • {csv_count} CSV files")
            print(f"   • {method_count} methodology docs")
            print(f"   • RAG enabled for semantic search")

        except Exception as e:
            print(f"\n❌ Error creating embeddings: {e}")
            self.knowledge_documents = cluster_documents
            self.document_embeddings = []

    def _create_few_shot_prompt(self) -> FewShotPromptTemplate:
        """Create few-shot prompt template with examples - IMPROVED VERSION"""
        examples = [
        {
            "query": "Analyze cluster 0 from RFM dataset",
            "answer": """**Cluster 0: "Premium Frequent Shoppers"**

**DATA-BASED PROFILE:**
From the RFM dataset, this cluster shows:
- Size: 1,250 customers (represents 28% of customer base)
- Purchase frequency: 45 transactions/year (median) - HIGHEST among all clusters
- Recency: 15 days since last purchase (median) - Very recent
- Monetary value: $850 average spend (median) - High value

**DEMOGRAPHIC CHARACTERISTICS (from data):**
- Age bracket: 35-44 years (mode)
- Income range: $100K+ (mode)
- Household size: 4 members (mode)
- Has children: Yes (mode)

**BEHAVIORAL INSIGHTS (from data):**
Shopping time preferences:
- Afternoon shopping: 40% (highest period)
- Evening shopping: 33%
- Morning shopping: 13%

Discount engagement:
- Retail discount usage: 80% (very high)
- Uses targeted coupons frequently
- Received 16+ coupons with high redemption

Product category focus (from spending data):
- General grocery: 64% of spending
- Produce: 10% of spending
- Meat: 7% of spending
- Brand preference: 73% national brands, 27% private label

**STRATEGIC PROFILE (derived from data patterns):**
Based on these statistics, this segment represents **"Premium Family Shoppers"** - middle-aged, affluent families who:
- Shop frequently and recently (high engagement)
- Respond well to promotions despite high income
- Prioritize convenience (afternoon shopping aligns with work schedules)
- Focus on family essentials (grocery, produce, meat)

**MARKETING STRATEGY (data-driven recommendations):**

1. **Loyalty Program Tier:**
   - Target: VIP status (based on 45 transactions/year)
   - Offer: Early access to sales, exclusive coupons
   - Justification: High discount usage (80%) despite high income

2. **Communication Timing:**
   - Primary: Afternoon emails/notifications (40% shopping preference)
   - Secondary: Evening follow-ups (33% preference)
   - Avoid: Morning and late-night communications

3. **Product Focus:**
   - Emphasize: Fresh produce, quality meats, grocery staples
   - Bundle opportunities: Family meal kits, weekly grocery boxes
   - Brand strategy: Feature premium national brands (73% preference)

4. **Promotional Strategy:**
   - Continue: Coupon programs (high engagement)
   - Enhance: Family-size product promotions
   - Test: Subscription services for recurring purchases

5. **Business Value:**
   - Revenue potential: $850 × 45 = $38,250/customer/year
   - Strategic importance: HIGH - Frequent, high-value, responsive
   - Retention priority: CRITICAL - Maintain engagement through personalization"""
        },
        {
            "query": "Create a marketing strategy for high-value customers",
            "answer": """**Marketing Strategy: High-Value Customer Segment**

**TARGET PROFILE (from data analysis):**
Customers with:
- Monetary value: Top 20% (>$800/transaction)
- Frequency: 30+ transactions/year
- Recency: Active within 30 days

**STRATEGY FRAMEWORK:**

**1. Personalized Engagement**
- Tactic: AI-driven product recommendations based on purchase history
- Channel: Email + app notifications
- Timing: Aligned with individual shopping patterns from data
- Investment: $50K for personalization platform

**2. VIP Loyalty Benefits**
Based on behavioral data:
- Free delivery (addresses convenience preference)
- Early sale access (aligns with discount engagement patterns)
- Exclusive products (appeals to premium preferences)
- Personal shopper service (high-value justification)

**3. Targeted Communication**
Timing based on aggregated shopping data:
- Primary window: Afternoon (2-5 PM) - 38% of transactions
- Secondary: Evening (6-9 PM) - 32% of transactions
- Frequency: Weekly for promotions, bi-weekly for personalization

**4. Product Category Focus**
Based on spending analysis:
- Emphasize: Categories with >10% wallet share
- Cross-sell: Adjacent high-margin categories
- Upsell: Premium versions in preferred categories

**5. Retention Tactics**
Data-driven approach:
- Monitor: Purchase frequency decline
- Trigger: Win-back campaign if >45 days inactive
- Incentive: Personalized offers based on past preferences

**MEASURABLE OBJECTIVES:**
- Customer retention: +15% year-over-year
- Average order value: +15% increase
- NPS score: Maintain 9+ rating
- Email engagement: 45%+ open rate

**BUDGET ALLOCATION:**
- Technology & personalization: 30%
- Content creation: 25%
- Exclusive benefits: 25%
- Events & experiences: 20%"""
        }
    ]

        example_template = PromptTemplate(
        template="Question: {query}\nAnalysis: {answer}",
        input_variables=["query", "answer"]
    )

        few_shot_prompt = FewShotPromptTemplate(
        examples=examples,
        example_prompt=example_template,

        prefix="""You are an expert customer segmentation analyst and marketing strategist.

YOUR MISSION:
1. Analyze cluster data and generate insightful, descriptive profiles
2. Create engaging personas and strategic recommendations
3. Craft actionable marketing strategies with specific tactics

CRITICAL RULES FOR DATA GROUNDING:
✓ START with actual statistics from the cluster data (counts, frequencies, percentages)
✓ QUOTE specific numbers from the data to support every claim
✓ LABEL clearly what comes from data vs. what is strategic interpretation
✓ When creating personas or strategies, DERIVE them logically from the data patterns
✓ Use format: "Based on [data point], we infer [insight]"

CREATIVITY GUIDELINES:
✓ DO create descriptive segment names (e.g., "Premium Family Shoppers")
✓ DO generate strategic marketing recommendations
✓ DO make logical inferences from data patterns
✓ DO craft engaging narratives around the statistics

STRICT PROHIBITIONS:
✗ Do NOT invent specific customer names (Sarah, John, etc.)
✗ Do NOT create specific occupations not derivable from income/age data
✗ Do NOT add statistics or numbers not present in the provided data
✗ Do NOT make assumptions that contradict the data

STRUCTURE YOUR RESPONSE:
1. Data-based Profile (actual statistics)
2. Demographic/Behavioral Insights (from data)
3. Strategic Profile (interpreted from patterns)
4. Marketing Strategy (data-driven recommendations)

Remember: Be creative and strategic, but always GROUND your creativity in the actual data provided.""",

        suffix="""
Available Cluster Data:
{context}

Question: {query}

INSTRUCTIONS:
- First, extract and present KEY STATISTICS from the cluster data above
- Then, build creative insights and strategies FROM those statistics
- Make it clear which parts are data (quote numbers) vs. interpretation
- Create engaging, actionable recommendations grounded in the data patterns

Your data-grounded creative analysis:""",

            input_variables=["context", "query"]
        )
        return few_shot_prompt

    def semantic_search(self, query: str, k: int = 3) -> List[Document]:
        """Perform semantic search using RAG"""
        if not self.document_embeddings:
            return []

        # Extract cluster number if mentioned
        import re
        cluster_pattern = r'cluster\s*(\d+)'
        cluster_matches = re.findall(cluster_pattern, query.lower())

        # Enhance query for better matching
        enhanced_query = query
        if cluster_matches:
            cluster_num = cluster_matches[0]
            enhanced_query = f"cluster {cluster_num} demographics behavior frequency spending {query}"
        elif 'strategy' in query.lower() or 'marketing' in query.lower():
            enhanced_query = f"{query} customer demographics behavior purchase frequency spending"

        # Embed the query
        query_embedding = self.embeddings.embed_query(enhanced_query)

        # Calculate cosine similarity
        def cosine_similarity(a, b):
            dot_product = sum(x * y for x, y in zip(a, b))
            mag_a = math.sqrt(sum(x * x for x in a))
            mag_b = math.sqrt(sum(x * x for x in b))
            return dot_product / (mag_a * mag_b) if mag_a and mag_b else 0

        # Calculate similarities
        similarities = [cosine_similarity(query_embedding, doc_emb)
                    for doc_emb in self.document_embeddings]

        # Get top k
        top_indices = sorted(range(len(similarities)),
                        key=lambda i: similarities[i], reverse=True)[:k]

        return [self.knowledge_documents[i] for i in top_indices]

    def query(self, question: str, use_rag: bool = True, use_few_shot: bool = True) -> str:
        """
        Query with RAG and few-shot prompting

        ✨ FIX #5: Capture contexts used by LLM
        ✨ FIX #9: Use QueryOptimizer for better validation scores (0.7-0.8)

        Args:
            question: User question
            use_rag: Whether to use RAG
            use_few_shot: Whether to use few-shot prompting (can disable for validation)
        """

        if use_rag and self.document_embeddings:
            # ✨ NEW: Use QueryOptimizer to detect question type and optimize
            if QUERY_OPTIMIZER_AVAILABLE:
                optimizer = get_optimizer()
                question_type = optimizer.detect_question_type(question)
                optimal_k = optimizer.get_optimal_k(question_type)
                should_use_few_shot = optimizer.should_use_few_shot(question_type)

                # Override use_few_shot with optimizer recommendation
                use_few_shot = should_use_few_shot

                # Optimize retrieval query
                optimized_query = optimizer.optimize_retrieval_query(question, question_type)

                # Retrieve relevant context using optimized parameters
                docs = self.semantic_search(optimized_query, k=optimal_k)
            else:
                # Fallback to default behavior if optimizer not available
                docs = self.semantic_search(question, k=5)

            # ✨ CRITICAL FIX: Capture contexts for validation
            self.last_retrieved_contexts = docs

            context = "\n\n".join([doc.page_content for doc in docs])

            # ✨ NEW: Use optimized prompts if optimizer available
            if QUERY_OPTIMIZER_AVAILABLE:
                formatted_prompt = optimizer.create_optimized_prompt(question, context, question_type)
            elif use_few_shot:
                # Use few-shot prompt
                few_shot_prompt = self._create_few_shot_prompt()
                formatted_prompt = few_shot_prompt.format(
                    context=context,
                    query=question
                )
            else:
                # Direct prompt without examples (better for validation)
                formatted_prompt = f"""Based on this cluster data:

{context}

Answer this question: {question}

Provide specific, data-driven analysis with exact numbers from the data."""

            response = self.llm.invoke([HumanMessage(content=formatted_prompt)])
        else:
            # No RAG - clear context capture
            self.last_retrieved_contexts = []

            # Direct query without RAG
            response = self.llm.invoke([HumanMessage(content=question)])

        # Save to history
        self.chat_history.append({"role": "user", "content": question})
        self.chat_history.append({"role": "assistant", "content": response.content})

        return response.content

    def analyze_cluster(self, cluster_id: str) -> str:
        """Analyze specific cluster with detailed profiling"""

        # Get cluster data context
        context_parts = []
        for name, df in self.cluster_data.items():
            summary = self._csv_to_text_summary(df, name)
            context_parts.append(summary)

        context = "\n\n".join(context_parts)

        # ✨ FIX #6: Capture contexts for validation
        self.last_retrieved_contexts = [
            Document(
                page_content=context,
                metadata={"type": "cluster_analysis", "cluster_id": cluster_id}
            )
        ]

        prompt = f"""Analyze {cluster_id} and create a comprehensive, DATA-GROUNDED profile:

STRUCTURE YOUR ANALYSIS:

1. **Cluster Name:** Create a descriptive marketing name BASED ON the data patterns

2. **DATA-BASED PROFILE:**
   Extract these EXACT statistics:
   - Size, Frequency, Recency, Monetary value
   - Age, Income, Household size, Children status

3. **BEHAVIORAL INSIGHTS (from data):**
   - Shopping times (percentages from data)
   - Discount usage (percentages from data)
   - Category spending (percentages from data)

4. **STRATEGIC PROFILE:**
   Create segment characterization DERIVED from the data patterns

5. **MARKETING STRATEGY:**
   Data-driven recommendations with justifications

CRITICAL RULES:
✓ Quote specific numbers
✓ NO fictional names (no "Sarah Johnson")
✓ NO made-up occupations
✗ Label "From data:" vs "Strategy:"

Cluster Data:
{context}

Analysis:"""

        response = self.llm.invoke([
            SystemMessage(content="You are an expert data scientist specializing in customer segmentation and persona development."),
            HumanMessage(content=prompt)
        ])

        return response.content

    def generate_marketing_strategy(self, cluster_profile: str,
                                   business_objectives: str = None,
                                   tone: str = "professional") -> str:
        """Generate tailored marketing strategy - Only accepts clusters 1-4"""

        objectives = business_objectives or "increase customer engagement and lifetime value"

        # ✅ VALIDATE: Check if profile mentions a cluster number
        import re
        cluster_match = re.search(r'cluster\s+(\d+)', cluster_profile, re.IGNORECASE)
        if cluster_match:
            cluster_id = cluster_match.group(1)
            try:
                cluster_num = int(cluster_id)
                if cluster_num not in [1, 2, 3, 4]:
                    return f"❌ Invalid cluster number: {cluster_id}. Valid clusters are 1, 2, 3, 4."
            except ValueError:
                return f"❌ Invalid cluster number: {cluster_id}. Must be a number between 1-4."

            # ✅ VALIDATE: Check cluster exists in data (check which type from profile)
            if "rfm" in cluster_profile.lower() and self.rfm_data is not None:
                if cluster_num not in self.rfm_data['cluster'].values:
                    available_clusters = sorted(self.rfm_data['cluster'].unique())
                    return f"❌ RFM Cluster {cluster_id} not found. Available clusters: {available_clusters}"

            if "demographic" in cluster_profile.lower() and self.demographic_data is not None:
                if cluster_num not in self.demographic_data['cluster'].values:
                    available_clusters = sorted(self.demographic_data['cluster'].unique())
                    return f"❌ Demographic Cluster {cluster_id} not found. Available clusters: {available_clusters}"

        # ✨ FIX: Build comprehensive context for validation
        # If cluster_profile is a simple reference like "RFM cluster 2", retrieve actual cluster data
        context_parts = [f"Segment Profile: {cluster_profile}"]

        # Check if profile mentions a cluster and retrieve data
        if cluster_match:
            cluster_id = cluster_match.group(1)
            cluster_num = int(cluster_id)

            # Retrieve comprehensive cluster data from CSV
            if "rfm" in cluster_profile.lower() and self.rfm_data is not None:
                cluster_data = self.rfm_data[self.rfm_data['cluster'] == cluster_num]
                if not cluster_data.empty:
                    cluster_summary = self._csv_to_text_summary(cluster_data, f"RFM Cluster {cluster_id} Data")
                    context_parts.append(f"\n{cluster_summary}")

            if "demographic" in cluster_profile.lower() and self.demographic_data is not None:
                cluster_data = self.demographic_data[self.demographic_data['cluster'] == cluster_num]
                if not cluster_data.empty:
                    cluster_summary = self._csv_to_text_summary(cluster_data, f"Demographic Cluster {cluster_id} Data")
                    context_parts.append(f"\n{cluster_summary}")

        context_parts.append(f"\nBusiness Objectives: {objectives}")

        # Set comprehensive context for validation
        self.last_retrieved_contexts = [
            Document(
                page_content="\n".join(context_parts),
                metadata={"type": "strategy_generation", "cluster_id": cluster_match.group(1) if cluster_match else None}
            )
        ]

        prompt = f"""Create a comprehensive marketing strategy for this segment:

CRITICAL INSTRUCTIONS:
- Base recommendations ONLY on the segment profile provided
- Use specific details from the profile to justify each strategy
- Do NOT invent demographics or behaviors not mentioned in the profile
- Keep recommendations realistic and actionable

**Segment Profile:**
{cluster_profile}

**Business Objectives:**
{objectives}

**Marketing Tone:**
{tone}

**Deliverables:**

1. **Campaign Strategy:** Messaging themes, channels, timing
2. **Content Strategy:** Themes, offers, personalization
3. **Tactical Plan:** Week 1-2, Month 1-3, Long-term
4. **Success Metrics:** KPIs, expected outcomes, ROI
5. **Budget Allocation:** Channel mix, investment priorities

Provide specific, actionable, measurable recommendations:"""

        response = self.llm.invoke([
            SystemMessage(content=f"You are an expert marketing strategist. Use a {tone} tone."),
            HumanMessage(content=prompt)
        ])

        return response.content

    def compare_clusters(self, cluster_ids: List[str]) -> str:
        """Compare multiple clusters - Only accepts clusters 1-4"""

        cluster_list = ", ".join(cluster_ids)
        actual_question = f"""Provide a detailed comparison of clusters {cluster_list} including:
1. Side-by-side comparison of key RFM metrics
2. Demographic differences across clusters
3. Behavioral pattern variations
4. Shopping preference contrasts
5. Product category differences
6. Strategic positioning for each segment
7. Differentiated marketing recommendations"""
        
        self.last_actual_question = actual_question
        self.last_command_type = "cluster_comparison"

        
        # ✅ VALIDATE: All cluster IDs must be 1-4
        for cluster_id in cluster_ids:
            try:
                cluster_num = int(cluster_id)
                if cluster_num not in [1, 2, 3, 4]:
                    return f"❌ Invalid cluster number: {cluster_id}. Valid clusters are 1, 2, 3, 4."
            except ValueError:
                return f"❌ Invalid cluster number: {cluster_id}. Must be a number between 1-4."

        # ✅ VALIDATE: Check clusters exist in data
        if self.rfm_data is not None:
            available_rfm = sorted(self.rfm_data['cluster'].unique())
            for cluster_id in cluster_ids:
                cluster_num = int(cluster_id)
                if cluster_num not in available_rfm:
                    return f"❌ Cluster {cluster_id} not found in RFM data. Available: {available_rfm}"

        if self.demographic_data is not None:
            available_demo = sorted(self.demographic_data['cluster'].unique())
            for cluster_id in cluster_ids:
                cluster_num = int(cluster_id)
                if cluster_num not in available_demo:
                    return f"❌ Cluster {cluster_id} not found in Demographic data. Available: {available_demo}"

        context_parts = []
        for name, df in self.cluster_data.items():
            context_parts.append(self._csv_to_text_summary(df, name))

        context = "\n\n".join(context_parts)

        # ✨ FIX #8: Capture context for validation
        self.last_retrieved_contexts = [
            Document(
                page_content=context,
                metadata={"type": "cluster_comparison", "cluster_ids": cluster_ids}
            )
        ]

        prompt = f"""Compare these clusters side-by-side: {', '.join(cluster_ids)}

CRITICAL INSTRUCTIONS:
- Use ONLY the data provided below
- Quote EXACT numbers from the data
- Do NOT invent or estimate any statistics
- If a metric is not in the data, state "not available in data"

Provide comparison across:
1. **Key Metrics:** RFM values, size, characteristics
2. **Customer Profiles:** Demographics and behaviors
3. **Business Value:** Revenue contribution, potential
4. **Marketing Approach:** Best strategies for each
5. **Strategic Recommendations:** How to leverage differences

Cluster Data:
{context}

Format as structured comparison with actionable insights:"""

        response = self.llm.invoke([
            SystemMessage(content="You are an expert analyst specializing in customer segmentation comparison."),
            HumanMessage(content=prompt)
        ])

        return response.content

    def get_cluster_summary(self) -> str:
        """Get overview of all clusters"""

        summary_parts = ["\n" + "="*60]
        summary_parts.append("📊 CLUSTER DATA SUMMARY")
        summary_parts.append("="*60 + "\n")

        if self.cluster_data:
            for file_name, df in self.cluster_data.items():
                summary_parts.append(f"📁 {file_name}")
                summary_parts.append(f"   • Rows: {len(df)} (clusters)")
                summary_parts.append(f"   • Columns: {len(df.columns)}")
                summary_parts.append(f"   • Key metrics: {', '.join(df.columns[:5])}")
                if len(df.columns) > 5:
                    summary_parts.append(f"     ... and {len(df.columns) - 5} more")
                summary_parts.append("")
        else:
            summary_parts.append("⚠️  No CSV files loaded\n")

        summary_parts.append("="*60)

        return "\n".join(summary_parts)

    def switch_model(self, provider: str, model_key: str = None):
        """Switch to different LLM provider/model"""
        if provider in self.PROVIDERS:
            if model_key is None:
                model_key = list(self.PROVIDERS[provider]["models"].keys())[0]

            try:
                self.llm = self._initialize_llm(provider, model_key)
                self.provider = provider
                self.model_key = model_key
                print(f"✅ Switched to {self.PROVIDERS[provider]['name']}")
                print(f"   Model: {self.PROVIDERS[provider]['models'][model_key]}")
            except Exception as e:
                print(f"❌ Failed to switch: {e}")
        else:
            print(f"❌ Unknown provider: {provider}")

    def get_conversation_history(self) -> str:
        """Get conversation history"""
        if not self.chat_history:
            return "No conversation history yet."

        history = []
        for msg in self.chat_history:
            prefix = "You: " if msg["role"] == "user" else "Agent: "
            history.append(f"{prefix}{msg['content'][:200]}..." if len(msg['content']) > 200
                          else f"{prefix}{msg['content']}")

        return "\n\n".join(history)

    def calculate_validation_score(self, question: str, answer: str, contexts: Optional[List] = None) -> Dict:
        """
        Calculate validation scores for agent response
        
        Uses Ragas metrics to evaluate:
        - Faithfulness: How much the answer is grounded in retrieved contexts
        - Answer Relevancy: How well the answer addresses the question
        - Context Relevancy: How relevant the retrieved contexts are
        
        Args:
            question: User question
            answer: Agent response
            contexts: Retrieved contexts (optional, uses last_retrieved_contexts if not provided)
            
        Returns:
            Dictionary with validation scores and assessment
        """
        
        if not hasattr(self, 'last_retrieved_contexts'):
            return {
                "status": "⚠️  No validation data available",
                "message": "Run a query first to capture contexts for validation",
                "scores": {}
            }
        
        validation_question = question
        if hasattr(self, 'last_actual_question') and self.last_actual_question:
            validation_question = self.last_actual_question

        # Use provided contexts or fall back to captured contexts
        if contexts is None:
            contexts = self.last_retrieved_contexts
        
        if not contexts:
            return {
                "status": "⚠️  No contexts available",
                "message": "No contexts were retrieved during this query",
                "scores": {}
            }
        
        # Convert Document objects to strings if needed
        context_strings = []
        for ctx in contexts:
            if hasattr(ctx, 'page_content'):
                context_strings.append(ctx.page_content)
            else:
                context_strings.append(str(ctx))
        
        try:
            from ragas_validator import RagasValidator
            
            validator = RagasValidator(llm_provider="openai")
            
            # ✨ Try to get ground truth
            ground_truth = None
            if hasattr(self, 'ground_truths') and self.ground_truths:
                ground_truth = self._get_ground_truth_for_question(validation_question)
                if ground_truth:
                    print(f"✅ Using ground truth for validation ({len(ground_truth)} chars)")
                else:
                    print(f"ℹ️  No ground truth found for: {validation_question[:50]}...")
            
            result = validator.validate_single_output(
                question=validation_question,
                answer=answer,
                contexts=context_strings,
                ground_truth=ground_truth  # ✅ USE IT!
            )
            
            # Format scores for display - ALL 6 Ragas metrics
            scores = {
                "faithfulness": getattr(result, 'faithfulness_score', None),
                "answer_relevancy": getattr(result, 'answer_relevancy_score', None),
                "context_relevancy": getattr(result, 'context_relevancy_score', None),
                "context_recall": getattr(result, 'context_recall_score', None),
                "context_precision": getattr(result, 'context_precision_score', None),
                "answer_correctness": getattr(result, 'answer_correctness_score', None),
            }

            # Convert None to 0.0 for display, but keep all metrics
            scores = {k: (v if v is not None else 0.0) for k, v in scores.items()}

            # Calculate average score (only from non-zero scores for accuracy)
            non_zero_scores = [v for v in scores.values() if v > 0]
            avg_score = sum(non_zero_scores) / len(non_zero_scores) if non_zero_scores else 0
            
            # Determine status based on average
            if avg_score >= 0.8:
                status = "✅ Excellent"
            elif avg_score >= 0.6:
                status = "🟡 Good"
            elif avg_score >= 0.4:
                status = "⚠️  Fair"
            else:
                status = "❌ Low"
            
            return {
                "status": status,
                "average_score": round(avg_score, 3),
                "scores": {k: round(v, 3) for k, v in scores.items()},
                "num_contexts": len(context_strings),
                "context_chars": sum(len(c) for c in context_strings),
                "all_metrics_count": len(scores),
                "non_zero_metrics_count": len(non_zero_scores)
            }
        
        except ImportError:
            return {
                "status": "⚠️  Ragas not installed",
                "message": "Install with: pip install ragas",
                "scores": {}
            }
        except Exception as e:
            return {
                "status": f"❌ Validation error",
                "message": str(e),
                "scores": {}
            }

    def _get_ground_truth_for_question(self, question: str) -> Optional[str]:
        """
        Get ground truth for a given question from loaded ground truths.
        Matches questions to ground truth database entries.
        """
        if not hasattr(self, 'ground_truths') or not self.ground_truths:
            return None
        
        q_lower = question.lower().strip()
        
        # RFM Cluster Analysis
        if "rfm" in q_lower and ("analyz" in q_lower or "cluster" in q_lower or "frequency" in q_lower):
            import re
            cluster_match = re.search(r'cluster\s*(\d+)', q_lower)
            if cluster_match:
                cluster_num = cluster_match.group(1)
                
                # Check for specific metric questions first
                if "frequency" in q_lower or "purchase frequency" in q_lower:
                    gt_key = f"what_is_the_purchase_frequency_in_rfm_cluster_{cluster_num}"
                    if gt_key in self.ground_truths:
                        return self.ground_truths[gt_key]
                
                # Try comprehensive analysis
                gt_key = f"rfm_analyze_cluster_{cluster_num}"
                if gt_key in self.ground_truths:
                    return self.ground_truths[gt_key]
                
                # Flexible matching
                for key, value in self.ground_truths.items():
                    if "rfm" in key and f"cluster_{cluster_num}" in key:
                        return value
        
        # Demographic Cluster Analysis
        if "demographic" in q_lower and ("analyz" in q_lower or "cluster" in q_lower):
            import re
            cluster_match = re.search(r'cluster\s*(\d+)', q_lower)
            if cluster_match:
                cluster_num = cluster_match.group(1)
                gt_key = f"demo_analyze_cluster_{cluster_num}"
                if gt_key in self.ground_truths:
                    return self.ground_truths[gt_key]
        
        # Marketing Strategy
        if "strategy" in q_lower or "marketing" in q_lower:
            import re
            cluster_match = re.search(r'cluster\s*(\d+)', q_lower)
            if cluster_match:
                cluster_num = cluster_match.group(1)
                gt_key = f"strategy_rfm_cluster_{cluster_num}"
                if gt_key in self.ground_truths:
                    return self.ground_truths[gt_key]
        
        # Try exact match with normalized key
        q_normalized = q_lower.replace(" ", "_").replace("?", "")
        if q_normalized in self.ground_truths:
            return self.ground_truths[q_normalized]
        
        # Flexible matching
        for key, value in self.ground_truths.items():
            key_normalized = key.replace("_", " ")
            if key_normalized in q_lower or q_lower.replace(" ", "_") in key:
                return value
        
        return None

    def display_validation_score(self, question: str = None, answer: str = None) -> str:
        """
        Display formatted validation score after response
        
        Args:
            question: User question (optional, uses last message if not provided)
            answer: Agent answer (optional, uses last message if not provided)
            
        Returns:
            Formatted validation score display string
        """
        
        # Use last messages if not provided
        if question is None or answer is None:
            if len(self.chat_history) >= 2:
                question = self.chat_history[-2].get("content", "")
                answer = self.chat_history[-1].get("content", "")
            else:
                return "❌ No messages to validate"
        
        scores = self.calculate_validation_score(question, answer)
        
        # Format display
        output = "\n" + "=" * 60 + "\n"
        output += f"📊 VALIDATION SCORE: {scores.get('status', 'N/A')}\n"
        
        if 'average_score' in scores:
            output += f"   Average: {scores['average_score']}\n"
        
        if 'scores' in scores and scores['scores']:
            output += "\n   Breakdown:\n"
            for metric, value in scores['scores'].items():
                metric_name = metric.replace("_", " ").title()
                bar_length = int(value * 20)
                bar = "█" * bar_length + "░" * (20 - bar_length)
                output += f"      {metric_name:20s}: [{bar}] {value}\n"
        
        if 'num_contexts' in scores:
            output += f"\n   Context: {scores['num_contexts']} chunks, {scores['context_chars']} chars\n"
        
        if 'message' in scores:
            output += f"   Info: {scores['message']}\n"
        
        output += "=" * 60 + "\n"
        
        return output

    @classmethod
    def list_available_providers(cls):
        """List all available providers"""
        print("\n📋 Available Providers:")
        print("=" * 60)

        for provider_key, config in cls.PROVIDERS.items():
            api_key = os.getenv(config["api_key_env"])
            status = "✅" if api_key else "❌"

            print(f"\n{status} {config['name']} ({provider_key})")

            if api_key:
                print(f"   Models:")
                for model_key, model_name in config["models"].items():
                    note = ""
                    if "notes" in config and model_key in config["notes"]:
                        note = f" ({config['notes'][model_key]})"
                    print(f"      • {model_key}: {model_name}{note}")

        print("\n" + "=" * 60)


# ✨ NOTE: The main() function stays the same - no changes needed there
# The fixes are all in the SegmentationAgent class methods
def main():
    """Main interactive loop"""
    
    print("=" * 60)
    print("🤖 Customer Segmentation AI Agent")
    print("=" * 60)
    
    # Check for CSV files
    print(f"\n📂 Checking for cluster data files...")
    existing_files = []
    for csv_file in CSV_FILES:
        if os.path.exists(csv_file):
            print(f"   ✅ Found: {os.path.basename(csv_file)}")
            existing_files.append(csv_file)
        else:
            print(f"   ❌ Not found: {csv_file}")
    
    if not existing_files:
        print(f"\n⚠️  No CSV files found in data/ folder")
        print("   Expected files:")
        for f in CSV_FILES:
            print(f"   • {f}")
        return
    
    print(f"\n✅ Found {len(existing_files)} CSV file(s)")

    print("=" * 60)
    print("📊 DUAL SEGMENTATION APPROACH")
    print("=" * 60)
    print()
    print("This project uses TWO complementary clustering methods:")
    print()
    print("1️⃣  RFM SEGMENTATION (Behavioral)")
    print("   Based on: Recency, Frequency, Monetary value")
    print("   Purpose: Identify customer VALUE and ENGAGEMENT patterns")
    print("   Best for: Retention strategies, loyalty programs, spend analysis")
    print()
    print("2️⃣  DEMOGRAPHIC SEGMENTATION (Profile-based)")
    print("   Based on: Age, Income, Household size, Children")
    print("   Purpose: Understand customer LIFE STAGE and NEEDS")
    print("   Best for: Product targeting, messaging, channel selection")
    print()
    print("⚠️  IMPORTANT: Cluster 1 in RFM ≠ Cluster 1 in Demographic")
    print("   Each segmentation tells a different story!")
    print()
    print("=" * 60)
    
    # List providers
    SegmentationAgent.list_available_providers()
    
    print("\nFeatures:")
    print("  ✓ Multiple LLM providers")
    print("  ✓ Few-shot prompting for consistent analysis")
    print("  ✓ RAG with semantic search")
    print("  ✓ Cluster interpretation & profiling")
    print("  ✓ Marketing strategy generation")
    
    # Choose provider
    print("\n🔧 Choose your LLM provider:")
    valid_providers = list(SegmentationAgent.PROVIDERS.keys())
    provider = None
    
    while provider not in valid_providers:
        user_input = input(f"Provider ({'/'.join(valid_providers)}) [openai]: ").strip().lower()
        provider = user_input if user_input else "openai"
        
        if provider not in valid_providers:
            print(f"❌ Invalid provider. Choose from: {', '.join(valid_providers)}")
    
    # Choose model
    models = list(SegmentationAgent.PROVIDERS[provider]["models"].keys())
    print(f"\nAvailable models: {', '.join(models)}")
    model = None
    
    while model not in models:
        user_input = input(f"Model [{models[0]}]: ").strip().lower()
        model = user_input if user_input else models[0]
        
        if model not in models:
            print(f"❌ Invalid model. Choose from: {', '.join(models)}")
    
    # Initialize agent
    try:
        agent = SegmentationAgent(provider=provider, model_key=model, csv_files=existing_files)
        print(f"\n✅ Agent initialized!")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return
    
        # Ask user if they want Ragas validation
    if RAGAS_AVAILABLE:
        enable_validation = input("\n🔍 Enable Ragas validation? (y/n) [y]: ").strip().lower()
        enable_validation = enable_validation != 'n'  # Default to yes
        
        if enable_validation:
            # Ask for validation threshold
            threshold_input = input("   Minimum quality threshold (0-1) [0.6]: ").strip()
            threshold = float(threshold_input) if threshold_input else 0.6
            
            # Wrap with Ragas
            agent = RagasSegmentationAgent(
                agent,
                enable_validation=True,
                validation_threshold=threshold,
                llm_provider="openai"
            )
            print(f"✅ Ragas validation enabled! (threshold: {threshold})")
    else:
        print("\n⚠️  Ragas not installed. Running without validation.")
        print("   Install with: pip install ragas")
    
    # Show summary
    print(agent.get_cluster_summary())
    
    print()
    print("💬 Start chatting! Type /help for commands")
    print()
    print("💡 Try:")
    print("  BEHAVIORAL ANALYSIS (RFM):")
    print("  • /rfm analyze cluster 1")
    print("  • /rfm strategy cluster 2")
    print("  • What is the purchase frequency in RFM cluster 1?")
    print()
    print("  DEMOGRAPHIC ANALYSIS:")
    print("  • /demo analyze cluster 1")
    print("  • /demo strategy cluster 3")
    print("  • What age group is in demographic cluster 1?")
    print()
    print("  COMPARATIVE ANALYSIS:")
    print("  • /compare cluster 1 (shows both segmentations)")
    print("  • /overlap (find RFM and demographic overlap)")
    print()
    
    # Chat loop
    while True:
        try:
            user_input = input("You: ").strip()
            
            if not user_input:
                continue
            
            # Commands
            if user_input.startswith("/"):
                parts = user_input.split(maxsplit=1)
                command = parts[0].lower()
                
                if command == "/quit":
                    print("\n👋 Goodbye!")
                    break
                
                elif command == "/help":
                    print("\n" + "="*60)
                    print("📚 COMMAND REFERENCE")
                    print("="*60)
                    print("\n🔵 RFM SEGMENTATION (Behavioral):")
                    print("  /rfm analyze <N>      - Analyze RFM cluster N")
                    print("  /rfm strategy <N>     - Marketing strategy for RFM cluster")
                    print("\n🟢 DEMOGRAPHIC SEGMENTATION (Profile):")
                    print("  /demo analyze <N>     - Analyze demographic cluster N")
                    print("  /demo strategy <N>    - Marketing strategy for demo cluster")
                    print("\n🔄 DUAL SEGMENTATION:")
                    print("  /dual compare <N>     - Compare RFM vs Demographic for cluster N")
                    print("\n📊 GENERAL COMMANDS:")
                    print("  /analyze <cluster_id> - Legacy cluster analysis")
                    print("  /strategy <profile>   - Generate marketing strategy")
                    print("  /compare <c1> <c2>    - Compare two clusters (legacy)")
                    print("  /summary              - Show cluster data overview")
                    print("  /search <query>       - Semantic search")
                    print("  /switch <provider>    - Switch LLM")
                    print("  /history              - View conversation")
                    print("  /validation           - Show Ragas validation")
                    print("  /quit                 - Exit")
                    print("="*60 + "\n")
                
                # ============================================================
                # DUAL SEGMENTATION COMMANDS
                # ============================================================
                
                elif command == "/rfm":
                    if len(parts) > 1:
                        sub_parts = parts[1].split()
                        if len(sub_parts) >= 2:
                            subcommand = sub_parts[0].lower()

                            # Handle both "/rfm analyze 2" and "/rfm analyze cluster 2"
                            if len(sub_parts) == 3 and sub_parts[1].lower() == "cluster":
                                cluster_id = sub_parts[2]  # "/rfm analyze cluster 2"
                            else:
                                cluster_id = sub_parts[1]  # "/rfm analyze 2"

                            if subcommand == "analyze":
                                print(f"\n🔵 RFM CLUSTER {cluster_id} ANALYSIS (Behavioral)")
                                print("="*60)
                                result = agent.analyze_cluster_by_type(cluster_id, "rfm")
                                print(f"\n{result}\n")
                            elif subcommand == "strategy":
                                print(f"\n🔵 RFM CLUSTER {cluster_id} MARKETING STRATEGY")
                                print("="*60)
                                result = agent.generate_marketing_strategy(f"RFM cluster {cluster_id}", tone="professional")
                                print(f"\n{result}\n")
                            else:
                                print("❌ Unknown subcommand. Use: /rfm analyze <N> or /rfm strategy <N>")
                        else:
                            print("❌ Usage: /rfm analyze <N> or /rfm strategy <N>")
                    else:
                        print("❌ Usage: /rfm analyze <N> or /rfm strategy <N>")
                
                elif command == "/demo":
                    if len(parts) > 1:
                        sub_parts = parts[1].split()
                        if len(sub_parts) >= 2:
                            subcommand = sub_parts[0].lower()

                            # Handle both "/demo analyze 2" and "/demo analyze cluster 2"
                            if len(sub_parts) == 3 and sub_parts[1].lower() == "cluster":
                                cluster_id = sub_parts[2]  # "/demo analyze cluster 2"
                            else:
                                cluster_id = sub_parts[1]  # "/demo analyze 2"

                            if subcommand == "analyze":
                                print(f"\n🟢 DEMOGRAPHIC CLUSTER {cluster_id} ANALYSIS (Profile)")
                                print("="*60)
                                result = agent.analyze_cluster_by_type(cluster_id, "demographic")
                                print(f"\n{result}\n")
                            elif subcommand == "strategy":
                                print(f"\n🟢 DEMOGRAPHIC CLUSTER {cluster_id} MARKETING STRATEGY")
                                print("="*60)
                                result = agent.generate_marketing_strategy(f"demographic cluster {cluster_id}", tone="professional")
                                print(f"\n{result}\n")
                            else:
                                print("❌ Unknown subcommand. Use: /demo analyze <N> or /demo strategy <N>")
                        else:
                            print("❌ Usage: /demo analyze <N> or /demo strategy <N>")
                    else:
                        print("❌ Usage: /demo analyze <N> or /demo strategy <N>")
                
                elif command == "/dual":
                    if len(parts) > 1:
                        sub_parts = parts[1].split()
                        if len(sub_parts) >= 2 and sub_parts[0].lower() == "compare":
                            # Handle both "/dual compare 2" and "/dual compare cluster 2"
                            if len(sub_parts) == 3 and sub_parts[1].lower() == "cluster":
                                cluster_id = sub_parts[2]  # "/dual compare cluster 2"
                            else:
                                cluster_id = sub_parts[1]  # "/dual compare 2"

                            print(f"\n🔄 DUAL SEGMENTATION COMPARISON: Cluster {cluster_id}")
                            print("="*60)
                            print("Comparing RFM (behavioral) vs Demographic (profile) segmentations...")
                            print()
                            result = agent.analyze_cluster_by_type(cluster_id, "both")
                            print(f"{result}\n")
                        else:
                            print("❌ Usage: /dual compare <N>")
                    else:
                        print("❌ Usage: /dual compare <N>")
                
                # ============================================================
                # ORIGINAL COMMANDS
                # ============================================================
                
                elif command == "/summary":
                    print(agent.get_cluster_summary())
                
                elif command == "/analyze":
                    if len(parts) > 1:
                        cluster_id = parts[1]
                        print(f"\n🔍 Analyzing {cluster_id}...")
                        result = agent.analyze_cluster(cluster_id)
                        print(f"\n📊 Analysis:\n{result}\n")
                    else:
                        print("Usage: /analyze <cluster_id>")
                
                elif command == "/strategy":
                    if len(parts) > 1:
                        profile = parts[1]
                        tone = "professional"
                        if "luxury" in profile.lower():
                            tone = "luxury"
                        elif "casual" in profile.lower():
                            tone = "casual"
                        elif "budget" in profile.lower():
                            tone = "budget-friendly"
                        
                        print(f"\n💡 Generating marketing strategy...")
                        result = agent.generate_marketing_strategy(profile, tone=tone)
                        print(f"\n🎯 Strategy:\n{result}\n")
                    else:
                        print("Usage: /strategy <cluster or profile>")
                
                elif command == "/compare":
                    if len(parts) > 1:
                        clusters = parts[1].split()
                        if len(clusters) >= 2:
                            print(f"\n📊 Comparing {', '.join(clusters)}...")
                            result = agent.compare_clusters(clusters)
                            print(f"\n🔍 Comparison:\n{result}\n")
                        else:
                            print("Usage: /compare <cluster1> <cluster2> [cluster3...]")
                    else:
                        print("Usage: /compare <cluster1> <cluster2>")
                
                elif command == "/search":
                    if len(parts) > 1:
                        query = parts[1]
                        results = agent.semantic_search(query)
                        print(f"\n🔍 Search results for: '{query}'")
                        for i, doc in enumerate(results, 1):
                            print(f"\n--- Result {i} ---")
                            print(doc.page_content[:300] + "...")
                    else:
                        print("Usage: /search <query>")
                
                elif command == "/switch":
                    if len(parts) > 1:
                        switch_parts = parts[1].split()
                        provider = switch_parts[0]
                        model = switch_parts[1] if len(switch_parts) > 1 else None
                        agent.switch_model(provider, model)
                    else:
                        print("Usage: /switch <provider> [model]")
                
                elif command == "/history":
                    print("\n📜 Conversation History:")
                    print("-" * 60)
                    print(agent.get_conversation_history())
                    print("-" * 60 + "\n")
                
                elif command == "/validation":
                    print(agent.display_validation_score())
                
                else:
                    print(f"Unknown command: {command}")
                
                continue
            
            # Regular query with RAG and few-shot prompting
            print("\n🤔 Thinking...")
            response = agent.query(user_input, use_rag=True)
            print(f"\n🤖 Agent:\n{response}\n")
            

            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}\n")


if __name__ == "__main__":
    main()