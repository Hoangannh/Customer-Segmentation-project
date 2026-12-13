# Household Customer Segmentation with an LLM Marketing Agent

Grouping grocery households into customer segments with machine learning, then using a RAG-based AI agent to explain each segment and suggest marketing strategies.

![Demo of the Streamlit AI agent](assets/demo.gif)

*The AI agent analyses an RFM segment, writes a profile and scores its own answer with RAGAS.*

---

## At a glance

| | |
|---|---|
| **Data** | Dunnhumby "The Complete Journey": about 2.5 million transactions from 2,500 households over two years, across 8 tables |
| **Clustering** | 35 models compared: K-Means, Hierarchical (Ward, Average, Complete), DBSCAN, HDBSCAN, Gaussian Mixture Model, Self-Organizing Map |
| **Best models** | K-Means on RFM features and K-Means on demographic features, 4 segments each |
| **AI agent** | LangChain RAG agent with few-shot prompting, RAGAS validation and a Streamlit app |
| **Agent quality** | Faithfulness 0.93, context precision 1.00 on cluster analysis questions |
| **Team** | 3 people, DATA601 Applied Data Science Project, Nov 2025 to Feb 2026 |

## The business problem

Marketing to all customers the same way wastes budget, and marketing to each customer one by one does not scale. Customer segmentation sits in between: it groups customers who behave alike so each group can get its own offer.

There is a second problem. Even good clusters are hard for a marketing team to read. Turning RFM numbers and demographic tables into a strategy takes time and expertise. This project tackles both steps: find meaningful segments, then explain them automatically in plain business language.

## Approach

```
8 raw tables ──► Merge (Dask) ──► Clean and engineer features ──► Transform and scale
                                                                         │
     Streamlit app ◄── AI agent (RAG + RAGAS) ◄── Segment profiles ◄── 35 clustering models
```

1. **Merge.** Joined the transaction table with 7 metadata tables (demographics, products, campaigns, coupons and more) using Dask, because pandas ran out of memory on Google Colab.
2. **Preprocess.** Created RFM (recency, frequency, monetary), time-of-day, discount usage and product category features. Dropped variables with too much missing data instead of imputing them. Aggregated to one row per household, then applied a centred log-ratio transform, Yeo-Johnson and RobustScaler.
3. **Cluster.** Tried 6 algorithm families on several variable groups (RFM, demographic, behavioural, product preference and combinations). Compared models with Silhouette, Davies-Bouldin and Calinski-Harabasz scores, cluster balance and how easy the segments were to explain.
4. **Profile.** Described each segment with post hoc statistics, parallel coordinate plots and t-SNE, and compared the scores with published studies.
5. **Explain with AI.** Built an agent that retrieves the segment statistics, writes a profile or a marketing strategy, and checks its own answer with RAGAS before showing it.

## Results

### Final segmentation models

| Model | Features | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---|---|---|---|---|
| Model 1: K-Means | Recency, frequency, monetary | 0.30 | 1.03 | 452.85 |
| Model 7: K-Means | Age, income, household size, children | 0.38 | 0.90 | 543.31 |

Scores around 0.3 to 0.4 are moderate, which is common for real customer data where groups overlap. The models were picked because they balance these scores with clusters of sensible size that a marketing team can act on.

### Customer segments

| Cluster | RFM model | Demographic model |
|---|---|---|
| 1 | Mid-Loyal, Mid-Value | Middle-Aged Couple (Middle Income) |
| 2 | Loyal | Young Couple (Low Income) |
| 3 | Mid-Loyal, Low-Value | Middle-Aged Large Family (Middle Income) |
| 4 | Non-Loyal | Senior Couple (Low Income) |

![RFM segment profiles](assets/rfm_segment_profiles.png)

Loyal households shop most often (median 279 transactions) and spend the most (median $9,101). Non-Loyal households spend about a third of that.

<img src="assets/rfm_segments_tsne.png" alt="t-SNE plot of RFM segments" width="600">

### AI agent

![Agent architecture](assets/agent_architecture.png)

| RAGAS metric | Cluster analysis | Marketing strategy |
|---|---|---|
| Faithfulness | 0.93 | 0.79 |
| Answer relevancy | 0.63 | 0.64 |
| Context precision | 1.00 | 1.00 |
| Context recall | 1.00 | 1.00 |
| Average | 0.76 | 0.73 |

High faithfulness means the answers stick to the real segment data instead of making things up. Answer relevancy is only just above the 0.6 threshold, because the agent tends to give long, thorough answers. Answer correctness against the hand-written reference answers was low (0.24), so a larger and better reference set is the next step.

<img src="assets/ragas_scores.png" alt="RAGAS validation scores in the app" width="700">

## My contribution (Hoang Anh Nguyen, "Andy")

I designed and built the interpretation and recommendation AI agent (everything in [`ai_agent/`](ai_agent/)):

- RAG pipeline in LangChain that embeds the segment statistics with OpenAI embeddings and retrieves the most relevant ones for each question.
- Query optimizer that detects what the user is asking for (cluster analysis, comparison or strategy) and routes it to the right prompt.
- Few-shot prompt templates so answers always follow the same structure.
- Support for several LLM providers: OpenAI, OpenRouter (Claude, Llama, Mistral, DeepSeek) and Google Gemini.
- RAGAS validator with 5 metrics and a hand-written ground truth set of about 50 reference answers.
- Streamlit app with a chat, quick action buttons, a data explorer and validation scores.

## Team

| Member | Main work |
|---|---|
| Chang Hui Chan (Benjamin) | Data merging, preprocessing, clustering models and cluster profiling |
| Minh Tien Cao (Tony) | Gaussian Mixture Model and Self-Organizing Map models (Models 32 to 35) |
| Hoang Anh Nguyen (Andy) | AI agent, RAGAS validation, Streamlit app |

All three of us wrote the final report together.

## Repository structure

```
├── notebooks/
│   ├── 01_data_merging_part1.ipynb   join the 8 raw tables
│   ├── 02_data_merging_part2.ipynb   add coupon data
│   ├── 03_preprocessing.ipynb        feature engineering, transforms, scaling
│   └── 04_clustering_models.ipynb    35 models, evaluation and profiling
├── ai_agent/                         RAG agent, RAGAS validator, Streamlit app
├── reports/final_report.pdf          full 71-page project report
├── data/README.md                    how to get the dataset
└── assets/                           images used in this README
```

The clustering notebook is large (about 20 MB, with 119 charts). If GitHub does not show it, open it on [nbviewer](https://nbviewer.org/github/Hoangannh/Customer-Segmentation-project/blob/main/notebooks/04_clustering_models.ipynb).

## How to run

**AI agent** (needs an OpenAI, OpenRouter or Google AI Studio API key):

```bash
cd ai_agent
pip install -r requirements.txt
cp .env.template .env        # then add your API key to .env
streamlit run streamlit_app.py
```

See [`ai_agent/README.md`](ai_agent/README.md) for details.

**Notebooks:** they were written for Google Colab and read data from Google Drive. Download the dataset (see [`data/README.md`](data/README.md)), upload it to your Drive, update the file paths at the top of each notebook, and run them in order. Packages are listed in [`requirements.txt`](requirements.txt).

## Tech stack

Python, pandas, Dask, NumPy, scikit-learn, HDBSCAN, MiniSom, SciPy, Matplotlib, Seaborn, Plotly, LangChain, OpenAI API, RAGAS, Streamlit, Google Colab

## Limitations and next steps

- Try continuous age and income values for the demographic model, which gave better scores in other studies.
- Test cluster ensemble methods that combine the labels of several algorithms.
- Grow and refine the RAGAS ground truth set to measure answer correctness better.
- Add market trends and past campaign results to the agent's knowledge base.

## Full report

[reports/final_report.pdf](reports/final_report.pdf) covers the methods, all 35 models, segment profiles and the agent evaluation in detail.

## Acknowledgements

Thanks to Phil Davies and Yiwen Lyu for their weekly guidance. Data: [Dunnhumby, The Complete Journey](https://www.kaggle.com/datasets/frtgnn/dunnhumby-the-complete-journey).
