import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys
import os
from typing import List, Dict
import json

# Add the current directory to the path to import the agent
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from segmentation_agent import SegmentationAgent

# Check if Ragas validation is available
try:
    from ragas_integration import RagasSegmentationAgent
    RAGAS_AVAILABLE = True
except ImportError:
    RAGAS_AVAILABLE = False

# Page configuration
st.set_page_config(
    page_title="Customer Segmentation AI Agent",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 8rem !important;
        font-weight: 900 !important;
        color: #1f77b4 !important;
        text-align: center !important;
        margin-bottom: 2rem !important;
        margin-top: 1rem !important;
        text-shadow: 3px 3px 6px rgba(0,0,0,0.2) !important;
        line-height: 1.2 !important;
        padding: 1rem 0 !important;
    }
    /* Ensure all text is visible */
    .stMarkdown, .stText, p, div {
        color: inherit !important;
    }
    .metric-card {
        background-color: rgba(255, 255, 255, 0.05);
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin-bottom: 1rem;
    }
    .stButton>button {
        width: 100%;
    }
    /* Fix text visibility in text inputs */
    .stTextInput input, .stTextArea textarea {
        color: inherit !important;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
def init_session_state():
    """Initialize all session state variables"""
    if 'agent' not in st.session_state:
        st.session_state.agent = None
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    if 'uploaded_files' not in st.session_state:
        st.session_state.uploaded_files = []
    if 'cluster_data' not in st.session_state:
        st.session_state.cluster_data = {}
    if 'initialization_complete' not in st.session_state:
        st.session_state.initialization_complete = False
    if 'validation_enabled' not in st.session_state:
        st.session_state.validation_enabled = False
    if 'segmentation_type' not in st.session_state:
        st.session_state.segmentation_type = 'both'
    if 'show_contexts' not in st.session_state:
        st.session_state.show_contexts = False
    if 'auto_show_validation' not in st.session_state:
        st.session_state.auto_show_validation = True

# Note: Agent uses hardcoded CSV files from data/ folder
# No file upload needed - files are pre-configured

def initialize_agent(provider, model_key):
    """Initialize the segmentation agent with hardcoded CSV files"""
    try:
        with st.spinner("🚀 Initializing AI Agent..."):
            # Agent uses hardcoded CSV files
            CSV_FILES = [
                "data/demographic_kmeans_posthoc_table.csv",
                "data/rfm_kmeans_posthoc_table.csv"
            ]
            base_agent = SegmentationAgent(
                provider=provider,
                model_key=model_key,
                csv_files=CSV_FILES
            )
            # ✨ WRAP WITH RAGAS (loads ground_truths automatically!)
            try:
                from ragas_integration import RagasSegmentationAgent
                agent = RagasSegmentationAgent(
                    base_agent,
                    enable_validation=True,
                    validation_threshold=0.6,
                    llm_provider="openai"
                )
                st.success("✅ Ragas validation with ground truths enabled!")
            except Exception as e:
                st.warning(f"⚠️  Ragas unavailable: {e}")
                agent = base_agent

        st.session_state.agent = agent
        st.session_state.initialization_complete = True
        
        # Load cluster data for visualization
        for file_path in CSV_FILES:
            if os.path.exists(file_path):
                df = pd.read_csv(file_path)
                file_name = os.path.basename(file_path)
                st.session_state.cluster_data[file_name] = df
        
        return agent
    except Exception as e:
        st.error(f"❌ Error initializing agent: {str(e)}")
        st.error(f"Make sure CSV files exist in data/ folder")
        return None

def create_cluster_visualizations(df, file_name):
    """Create visualizations for cluster data"""
    st.subheader(f"📊 Visualizations: {file_name}")
    
    try:
        # Identify cluster column
        cluster_col = None
        for col in df.columns:
            if 'cluster' in col.lower():
                cluster_col = col
                break
        
        if cluster_col is None:
            st.warning("No cluster column found in the data")
            return
        
        # Convert cluster column to string for categorical plotting
        df = df.copy()
        df[cluster_col] = df[cluster_col].astype(str)
        
        # Get numeric columns
        numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
        
        if len(numeric_cols) == 0:
            st.warning("No numeric columns found for visualization")
            return
        
        # Create tabs for different visualizations
        tab1, tab2, tab3 = st.tabs(["📊 Cluster Distribution", "📈 Metrics Comparison", "🎯 Detailed View"])
        
        with tab1:
            # Cluster size distribution
            cluster_counts = df[cluster_col].value_counts().sort_index()
            fig = px.bar(
                x=cluster_counts.index,
                y=cluster_counts.values,
                labels={'x': 'Cluster', 'y': 'Number of Records'},
                title='Cluster Size Distribution',
                color=cluster_counts.values,
                color_continuous_scale='Blues'
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        
        with tab2:
            # Metrics comparison across clusters
            if len(numeric_cols) >= 2:
                col1, col2 = st.columns(2)
                
                with col1:
                    metric1 = st.selectbox("Select first metric", numeric_cols, key=f"{file_name}_metric1")
                with col2:
                    metric2 = st.selectbox("Select second metric", 
                                          [col for col in numeric_cols if col != metric1], 
                                          key=f"{file_name}_metric2")
                
                # Scatter plot
                fig = px.scatter(
                    df,
                    x=metric1,
                    y=metric2,
                    color=cluster_col,
                    title=f'{metric1} vs {metric2} by Cluster',
                    labels={cluster_col: 'Cluster'},
                    color_discrete_sequence=px.colors.qualitative.Set2
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Box plot for each metric
                col1, col2 = st.columns(2)
                with col1:
                    fig = px.box(df, x=cluster_col, y=metric1, 
                               title=f'{metric1} Distribution by Cluster',
                               color=cluster_col,
                               color_discrete_sequence=px.colors.qualitative.Pastel)
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    fig = px.box(df, x=cluster_col, y=metric2, 
                               title=f'{metric2} Distribution by Cluster',
                               color=cluster_col,
                               color_discrete_sequence=px.colors.qualitative.Set3)
                    st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Need at least 2 numeric columns for metric comparison")
        
        with tab3:
            # Detailed cluster statistics
            st.write("### Cluster Statistics")
            
            # Group by cluster and calculate statistics
            cluster_stats = df.groupby(cluster_col)[numeric_cols].agg(['mean', 'median', 'std'])
            
            # Display as formatted table
            st.dataframe(cluster_stats.style.format("{:.2f}"), use_container_width=True)
            
            # Heatmap of means
            means_df = df.groupby(cluster_col)[numeric_cols].mean()
            
            if len(means_df) > 0 and len(numeric_cols) > 0:
                fig = px.imshow(
                    means_df.T,
                    labels=dict(x="Cluster", y="Metric", color="Value"),
                    title="Cluster Characteristics Heatmap (Mean Values)",
                    color_continuous_scale="RdYlGn",
                    aspect="auto"
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Not enough data for heatmap visualization")
    
    except Exception as e:
        st.error(f"Error creating visualizations: {str(e)}")
        st.info("Please check your data format and try again.")

def display_chat_message(role, content):
    """Display a chat message using Streamlit's native chat component"""
    with st.chat_message(role):
        st.markdown(content)

def display_validation_score_ui(agent, question: str, answer: str):
    """Display validation score in a consistent format across the UI"""
    # Check if auto-show is enabled
    if not st.session_state.get('auto_show_validation', True):
        return

    if not hasattr(agent, 'calculate_validation_score'):
        return

    try:
        # ✨ NEW: Use actual question if available
        validation_question = question
        if hasattr(agent, 'last_actual_question') and agent.last_actual_question:
            validation_question = agent.last_actual_question
            # Show debug info
            if st.session_state.get('show_validation_debug', False):
                st.caption(f"🔍 Validating with actual question (not simplified command)")
        
        # Calculate scores with the CORRECT question
        scores = agent.calculate_validation_score(validation_question, answer)

        if 'average_score' in scores:
            # Determine if expander should be expanded based on score
            avg_score = scores['average_score']
            expanded = avg_score < 0.6  # Auto-expand if score is low

            # Create expandable section for validation scores
            with st.expander(f"📊 Validation Score: {scores.get('status', 'N/A')}", expanded=expanded):
                # Display status with color
                status = scores.get('status', 'N/A')
                if '✅' in status:
                    st.success(f"**{status}** - Average: {scores['average_score']:.3f}")
                elif '🟡' in status:
                    st.info(f"**{status}** - Average: {scores['average_score']:.3f}")
                elif '⚠️' in status:
                    st.warning(f"**{status}** - Average: {scores['average_score']:.3f}")
                else:
                    st.error(f"**{status}** - Average: {scores['average_score']:.3f}")

                # Display individual metrics with progress bars
                if 'scores' in scores and scores['scores']:
                    # Filter out context_relevancy metric (not used in this implementation)
                    filtered_scores = {k: v for k, v in scores['scores'].items() if k != 'context_relevancy'}
                    
                    # Show metric count info
                    total_metrics = len(filtered_scores)
                    non_zero = len([v for v in filtered_scores.values() if v > 0])
                    st.markdown(f"**Breakdown (All {total_metrics} Ragas Metrics):** {non_zero} active")

                    for metric, value in filtered_scores.items():
                        metric_name = metric.replace("_", " ").title()
                        col1, col2 = st.columns([3, 1])
                        with col1:
                            st.progress(value, text=metric_name)
                        with col2:
                            # Color-code based on value
                            if value >= 0.8:
                                st.markdown(f"<span style='color: green;'><b>{value:.3f}</b></span>", unsafe_allow_html=True)
                            elif value >= 0.6:
                                st.markdown(f"<span style='color: blue;'><b>{value:.3f}</b></span>", unsafe_allow_html=True)
                            elif value >= 0.4:
                                st.markdown(f"<span style='color: orange;'><b>{value:.3f}</b></span>", unsafe_allow_html=True)
                            elif value > 0:
                                st.markdown(f"<span style='color: red;'><b>{value:.3f}</b></span>", unsafe_allow_html=True)
                            else:
                                st.markdown(f"<span style='color: gray;'>{value:.3f}</span>", unsafe_allow_html=True)

                # Display context information
                if 'num_contexts' in scores:
                    st.caption(f"📚 Retrieved {scores['num_contexts']} context(s), {scores['context_chars']} characters")

                # Display any messages
                if 'message' in scores:
                    st.info(scores['message'])

                # Add metric explanations
                with st.expander("ℹ️ What do these metrics mean?", expanded=False):
                    st.markdown("""
                    **Faithfulness** (0-1): How well the answer is grounded in the retrieved context
                    - Higher is better. Score > 0.8 means highly factual.

                    **Answer Relevancy** (0-1): How relevant the answer is to the question
                    - Higher is better. Score > 0.8 means highly relevant.

                    **Context Recall** (0-1): How much of the ground truth is covered by contexts
                    - Requires ground truth. 0 = no ground truth provided.

                    **Context Precision** (0-1): Precision of context retrieval
                    - Higher is better. Measures if relevant contexts are ranked higher.

                    **Answer Correctness** (0-1): Overall correctness of the answer
                    - Requires ground truth. 0 = no ground truth provided.

                    **Note:** Metrics showing 0.000 require ground truth data to be calculated.
                    
                    **Active Metrics:** The system tracks 5 RAGAS metrics. Context Recall, Context Precision, and Answer Correctness require ground truth data.
                    """)
        else:
            # No scores available
            if 'message' in scores:
                with st.expander("📊 Validation Score", expanded=False):
                    st.info(scores.get('message', 'Validation not available'))
    except Exception as e:
        st.error(f"Error displaying validation score: {str(e)}")

def main():
    """Main application"""
    init_session_state()
    
    # Header
    st.markdown('''
        <div style="display: flex; justify-content: center; width: 100%; margin: 0; padding: 0;">
            <h1 style="
                font-size: 8rem !important; 
                font-weight: 900 !important; 
                color: #1f77b4 !important; 
                text-align: center !important; 
                margin: 2rem 0 !important;
                text-shadow: 3px 3px 6px rgba(0,0,0,0.2) !important;
                line-height: 1.2 !important;
            ">
                Customer Segmentation AI Agent
            </h1>
        </div>
    ''', unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Data files info
        st.subheader("📁 Data Source")
        st.info("✅ Agent uses pre-configured CSV files from data/ folder")
        
        CSV_FILES_INFO = [
            "data/demographic_kmeans_posthoc_table.csv",
            "data/rfm_kmeans_posthoc_table.csv"
        ]
        
        # Check if files exist
        files_status = []
        for csv_file in CSV_FILES_INFO:
            exists = os.path.exists(csv_file)
            status = "✅" if exists else "❌"
            files_status.append((csv_file, exists))
            st.text(f"{status} {os.path.basename(csv_file)}")
        
        st.markdown("---")
        
        # LLM Configuration
        st.subheader("🤖 LLM Settings")
        
        provider = st.selectbox(
            "Provider",
            options=["openai", "openrouter", "google"],
            help="Select your LLM provider"
        )
        
        # Get available models for selected provider
        available_models = list(SegmentationAgent.PROVIDERS[provider]["models"].keys())
        model_key = st.selectbox(
            "Model",
            options=available_models,
            help="Select the model to use"
        )
        
        # API Key status
        api_key_env = SegmentationAgent.PROVIDERS[provider]["api_key_env"]
        api_key = os.getenv(api_key_env)
        if api_key:
            st.success(f"✅ {api_key_env} configured")
        else:
            st.error(f"❌ {api_key_env} not found")
            st.info("Please set your API key in the environment variables")
        
        st.markdown("---")
        
        # Initialize button
        if st.button("🚀 Initialize Agent", use_container_width=True):
            # Check if CSV files exist
            missing_files = [f for f, exists in files_status if not exists]
            
            if missing_files:
                st.error(f"⚠️ Missing CSV files: {', '.join(os.path.basename(f) for f in missing_files)}")
                st.info("Please ensure these files exist in the data/ folder")
            elif not api_key:
                st.error(f"⚠️ Please set {api_key_env} environment variable")
            else:
                agent = initialize_agent(provider, model_key)
                if agent:
                    st.success("✅ Agent initialized successfully!")
        
        # Reset button
        if st.button("🔄 Reset", use_container_width=True):
            st.session_state.clear()
            st.rerun()
        
        st.markdown("---")

        # Validation settings
        st.subheader("🔍 Validation Settings")
        st.session_state.auto_show_validation = st.checkbox(
            "Auto-show validation scores",
            value=True,
            help="Automatically display validation scores after each response"
        )
        st.session_state.show_validation_debug = st.checkbox(
        "Show validation debug info",
        value=False,
        help="Display the actual question used for validation"
        )
        if st.session_state.show_validation_debug:
            st.info("Debug mode: Shows what question Ragas receives for validation")
        
        st.markdown("---")

        # Information
        st.subheader("ℹ️ Capabilities")
        st.markdown("""
        **Analysis Methods:**
        - 🔵 RFM Segmentation (Behavioral - Recency, Frequency, Monetary)
        - 🟢 Demographic Segmentation (Profile - Age, Income, Household)
        - 🔄 Dual Comparison (Compare both approaches)
        
        **Features:**
        - 💬 Chat with RAG semantic search
        - 📊 Cluster comparison (clusters 1-4)
        - 🎯 Marketing strategy generation
        - 📈 Customer insights & personas
        
        **Configuration:**
        - Temperature: 0.1 (grounded responses)
        - RAG: Enabled with semantic search
        - Context: Captured for validation
        """)
    
    # Main content area
    if not st.session_state.initialization_complete:
        # Welcome screen
        st.info("👋 Welcome! Please configure and initialize the agent using the sidebar.")
        
        # Quick start guide
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("### 1️⃣ Upload Data")
            st.write("Upload your cluster analysis CSV files")
        
        with col2:
            st.markdown("### 2️⃣ Configure")
            st.write("Select your LLM provider and model")
        
        with col3:
            st.markdown("### 3️⃣ Initialize")
            st.write("Click 'Initialize Agent' to start")
        
        # Features overview
        st.markdown("---")
        st.subheader("🚀 Key Features")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            **🔵 RFM Segmentation (Behavioral)**
            - Analyze purchase patterns
            - Identify customer value tiers
            - Recency, Frequency, Monetary metrics
            """)
        
        with col2:
            st.markdown("""
            **🟢 Demographic Segmentation (Profile)**
            - Understand life stages
            - Age, income, household insights
            - Target messaging by profile
            """)
        
        st.markdown("**🔄 Dual Comparison**")
        st.markdown("Compare behavioral and demographic views of the same cluster number")
        
        # Sample questions
        st.markdown("---")
        st.subheader("💡 Example Questions You Can Ask:")
        st.markdown("""
        **RFM Analysis:**
        - "Analyze RFM cluster 1"
        - "What's the purchase frequency in cluster 2?"
        
        **Demographic Analysis:**
        - "Analyze demographic cluster 1"
        - "What age group is in demographic cluster 3?"
        
        **Comparative Analysis:**
        - "Compare RFM vs Demographic for cluster 1"
        - "Compare clusters 1 and 2"
        - "Create a marketing strategy for cluster 2"
        """)
        
    else:
        # Create tabs for different sections
        tab1, tab2, tab3 = st.tabs(["💬 Chat", "📊 Data Explorer", "📈 Analytics"])
        
        with tab1:
            # Chat interface
            st.subheader("💬 Chat with Your Segmentation Agent")
            
            # Display chat history
            chat_container = st.container()
            with chat_container:
                for message in st.session_state.chat_history:
                    display_chat_message(message['role'], message['content'])
            
            # Quick action buttons
            st.markdown("### Quick Actions")
            col1, col2, col3, col4, col5 = st.columns(5)
            
            with col1:
                if st.button("📊 RFM Analysis", use_container_width=True):
                    st.session_state.quick_action = "rfm_analyze"
            
            with col2:
                if st.button("🟢 Demographics", use_container_width=True):
                    st.session_state.quick_action = "demo_analyze"
            
            with col3:
                if st.button("🔄 Dual Compare", use_container_width=True):
                    st.session_state.quick_action = "dual_compare"
            
            with col4:
                if st.button("⚖️ Compare", use_container_width=True):
                    st.session_state.quick_action = "compare"
            
            with col5:
                if st.button("💡 Strategy", use_container_width=True):
                    st.session_state.quick_action = "strategy"
            
            # Handle quick actions
            if 'quick_action' in st.session_state:
                if st.session_state.quick_action == "rfm_analyze":
                    cluster_id = st.text_input("Enter cluster ID (1-4) for RFM analysis:")
                    if st.button("Analyze RFM", key="rfm_analyze_btn"):
                        if cluster_id:
                            with st.spinner("🔵 Analyzing RFM Cluster..."):
                                result = st.session_state.agent.analyze_cluster_by_type(cluster_id, "rfm")
                                user_query = f'/rfm analyze {cluster_id}'
                                st.session_state.chat_history.append({
                                    'role': 'user',
                                    'content': user_query
                                })
                                st.session_state.chat_history.append({
                                    'role': 'assistant',
                                    'content': result
                                })

                                # Display validation score
                                display_validation_score_ui(st.session_state.agent, user_query, result)
                            del st.session_state.quick_action
                            st.rerun()
                        else:
                            st.warning("Please enter a cluster ID")
                
                elif st.session_state.quick_action == "demo_analyze":
                    cluster_id = st.text_input("Enter cluster ID (1-4) for Demographic analysis:")
                    if st.button("Analyze Demographics", key="demo_analyze_btn"):
                        if cluster_id:
                            with st.spinner("🟢 Analyzing Demographic Cluster..."):
                                result = st.session_state.agent.analyze_cluster_by_type(cluster_id, "demographic")
                                user_query = f'/demo analyze {cluster_id}'
                                st.session_state.chat_history.append({
                                    'role': 'user',
                                    'content': user_query
                                })
                                st.session_state.chat_history.append({
                                    'role': 'assistant',
                                    'content': result
                                })

                                # Display validation score
                                display_validation_score_ui(st.session_state.agent, user_query, result)
                            del st.session_state.quick_action
                            st.rerun()
                        else:
                            st.warning("Please enter a cluster ID")
                
                elif st.session_state.quick_action == "dual_compare":
                    cluster_id = st.text_input("Enter cluster ID (1-4) to compare RFM vs Demographic:")
                    if st.button("Compare Dual Segmentations", key="dual_compare_btn"):
                        if cluster_id:
                            with st.spinner("🔄 Comparing Segmentations..."):
                                result = st.session_state.agent.analyze_cluster_by_type(cluster_id, "both")
                                user_query = f'/dual compare {cluster_id}'
                                st.session_state.chat_history.append({
                                    'role': 'user',
                                    'content': user_query
                                })
                                st.session_state.chat_history.append({
                                    'role': 'assistant',
                                    'content': result
                                })

                                # Display validation score
                                display_validation_score_ui(st.session_state.agent, user_query, result)
                            del st.session_state.quick_action
                            st.rerun()
                        else:
                            st.warning("Please enter a cluster ID")
                
                elif st.session_state.quick_action == "analyze":
                    cluster_id = st.text_input("Enter cluster ID to analyze:")
                    if st.button("Analyze", key="analyze_btn"):
                        if cluster_id:
                            with st.spinner("🤔 Analyzing..."):
                                result = st.session_state.agent.analyze_cluster(cluster_id)
                                if hasattr(st.session_state.agent, 'last_actual_question'):
                                    user_query = st.session_state.agent.last_actual_question
                                else:
                                    # Fallback to simple version
                                    user_query = f'Analyze cluster {cluster_id}'
                                st.session_state.chat_history.append({
                                    'role': 'user',
                                    'content': user_query
                                })
                                st.session_state.chat_history.append({
                                    'role': 'assistant',
                                    'content': result
                                })

                                # Display validation score
                                display_validation_score_ui(st.session_state.agent, user_query, result)
                            del st.session_state.quick_action
                            st.rerun()

                elif st.session_state.quick_action == "compare":
                    clusters = st.text_input("Enter cluster IDs to compare (comma-separated):")
                    if st.button("Compare", key="compare_btn"):
                        if clusters:
                            cluster_list = [c.strip() for c in clusters.split(',')]
                            with st.spinner("🤔 Comparing..."):
                                result = st.session_state.agent.compare_clusters(cluster_list)
                                user_query = f'Compare clusters: {", ".join(cluster_list)}'
                                st.session_state.chat_history.append({
                                    'role': 'user',
                                    'content': user_query
                                })
                                st.session_state.chat_history.append({
                                    'role': 'assistant',
                                    'content': result
                                })

                                # Display validation score
                                display_validation_score_ui(st.session_state.agent, user_query, result)
                            del st.session_state.quick_action
                            st.rerun()
                
                elif st.session_state.quick_action == "strategy":
                    profile = st.text_input("Enter customer profile or cluster ID:")
                    tone = st.selectbox("Select tone:", ["professional", "casual", "luxury", "budget-friendly"])
                    if st.button("Generate", key="strategy_btn"):
                        if profile:
                            with st.spinner("🤔 Generating strategy..."):
                                result = st.session_state.agent.generate_marketing_strategy(profile, tone=tone)
                                if hasattr(st.session_state.agent, 'last_actual_question'):
                                    user_query = st.session_state.agent.last_actual_question
                                else:
                                    user_query = f'Create marketing strategy for {profile} with {tone} tone'
                                st.session_state.chat_history.append({
                                    'role': 'user',
                                    'content': user_query
                                })
                                st.session_state.chat_history.append({
                                    'role': 'assistant',
                                    'content': result
                                })

                                # Display validation score
                                display_validation_score_ui(st.session_state.agent, user_query, result)
                            del st.session_state.quick_action
                            st.rerun()
            
            # Chat input
            st.markdown("---")
            user_input = st.text_area("💭 Ask anything about your customer segments:", 
                                     placeholder="e.g., What are the characteristics of high-value customers?",
                                     key="chat_input")
            
            col1, col2, col3, col4 = st.columns([2, 1, 1, 1])
            with col1:
                send_button = st.button("📤 Send", use_container_width=True, type="primary")
            with col2:
                validate_button = st.button("📊 Validate", use_container_width=True,
                                           help="Show validation score for last response")
            with col3:
                show_context_button = st.button("📚 Contexts", use_container_width=True)
            with col4:
                clear_button = st.button("🗑️ Clear", use_container_width=True)
            
            if validate_button:
                # Show validation for last response
                if len(st.session_state.chat_history) >= 2:
                    last_question = st.session_state.chat_history[-2].get('content', '')
                    last_answer = st.session_state.chat_history[-1].get('content', '')
                    if last_question and last_answer:
                        display_validation_score_ui(st.session_state.agent, last_question, last_answer)
                else:
                    st.info("No responses to validate yet. Send a message first!")

            if show_context_button:
                st.session_state.show_contexts = not st.session_state.show_contexts
            
            # Display retrieved contexts if enabled
            if st.session_state.show_contexts:
                if hasattr(st.session_state.agent, 'last_retrieved_contexts'):
                    contexts = st.session_state.agent.last_retrieved_contexts
                    if contexts:
                        st.expander("📚 Retrieved Contexts (for Ragas Validation)", expanded=False).write(
                            f"Retrieved {len(contexts)} context(s):\n\n" + 
                            "\n\n---\n\n".join([f"**Context {i+1}** (Type: {ctx.metadata.get('type', 'unknown')})\n\n{ctx.page_content[:500]}..." 
                                              for i, ctx in enumerate(contexts)])
                        )
                    else:
                        st.info("No contexts retrieved yet")
                else:
                    st.info("Agent doesn't have context tracking enabled")
            
            if send_button and user_input:
                # Add user message
                st.session_state.chat_history.append({
                    'role': 'user',
                    'content': user_input
                })

                # Get agent response
                with st.spinner("🤔 Thinking..."):
                    response = st.session_state.agent.query(user_input, use_rag=True)

                # Add assistant response
                st.session_state.chat_history.append({
                    'role': 'assistant',
                    'content': response
                })

                # Display validation score
                display_validation_score_ui(st.session_state.agent, user_input, response)

                st.rerun()
            
            if clear_button:
                st.session_state.chat_history = []
                st.rerun()
        
        with tab2:
            # Data Explorer
            st.subheader("📊 Cluster Data Explorer")
            
            if st.session_state.initialization_complete and st.session_state.cluster_data:
                # Select dataset
                selected_file = st.selectbox(
                    "Select dataset to explore:",
                    options=list(st.session_state.cluster_data.keys())
                )
                
                if selected_file:
                    df = st.session_state.cluster_data[selected_file]
                    
                    # Display basic info
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Total Rows", len(df))
                    with col2:
                        st.metric("Total Columns", len(df.columns))
                    with col3:
                        cluster_col = None
                        for col in df.columns:
                            if 'cluster' in col.lower():
                                cluster_col = col
                                break
                        if cluster_col:
                            st.metric("Number of Clusters", df[cluster_col].nunique())
                    
                    st.markdown("---")
                    
                    # Data table
                    st.subheader("📋 Raw Data")
                    st.dataframe(df, use_container_width=True)
                    
                    # Download button
                    csv = df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download as CSV",
                        data=csv,
                        file_name=selected_file,
                        mime="text/csv"
                    )
            else:
                st.info("📁 Initialize the agent first to load cluster data.")
        
        with tab3:
            # Analytics and Visualizations
            st.subheader("📈 Cluster Analytics & Visualizations")
            
            if st.session_state.initialization_complete and st.session_state.cluster_data:
                selected_file = st.selectbox(
                    "Select dataset to visualize:",
                    options=list(st.session_state.cluster_data.keys()),
                    key="viz_select"
                )
                
                if selected_file:
                    df = st.session_state.cluster_data[selected_file]
                    create_cluster_visualizations(df, selected_file)
            else:
                st.info("📁 Initialize the agent first to load cluster data.")

if __name__ == "__main__":
    main()