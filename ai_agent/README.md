# Customer Segmentation AI Agent

A Streamlit app where a marketing user can ask questions about customer segments in plain English. The agent answers using the real segment statistics, suggests marketing strategies, and scores every answer with RAGAS so the user can see how much to trust it.

Built by Hoang Anh Nguyen (Andy) as part of the team project described in the [main README](../README.md).

![App interface](../assets/app_interface.png)

## How it works

![Agent architecture](../assets/agent_architecture.png)

1. **Query optimizer** (`query_optimizer.py`) reads the question, decides its type (single cluster analysis, comparison, strategy or metric question) and pulls out the cluster number and dataset.
2. **Retrieval** (`segmentation_agent.py`) turns each segment's statistics into text documents, embeds them with OpenAI `text-embedding-3-small` and finds the most similar ones with cosine similarity. The number of documents retrieved depends on the question type.
3. **LLM engine** (`segmentation_agent.py`) builds a few-shot prompt with the retrieved data and sends it to the chosen model. Default: `gpt-4o-mini`. Also supports other OpenAI models, OpenRouter (Claude, Llama, Mistral, DeepSeek) and Google Gemini.
4. **RAGAS validator** (`ragas_validator.py`, `ragas_integration.py`) scores the answer on faithfulness, answer relevancy, context recall, context precision and answer correctness. Answer correctness uses the reference answers in `ground_truth_database.json`.
5. **Streamlit app** (`streamlit_app.py`) has a chat with quick action buttons (RFM analysis, demographics, compare, strategy), a data explorer, analytics charts and a panel with the validation scores.

## Files

| File | Purpose |
|---|---|
| `streamlit_app.py` | The user interface |
| `segmentation_agent.py` | Main agent: data loading, retrieval, prompts, LLM calls |
| `query_optimizer.py` | Question type detection and prompt routing |
| `ragas_validator.py` | RAGAS metrics |
| `ragas_integration.py` | Wraps the agent so every answer is validated |
| `ground_truth_database.json` | Reference answers for RAGAS answer correctness |
| `data/rfm_kmeans_posthoc_table.csv` | Statistics for the 4 RFM segments |
| `data/demographic_kmeans_posthoc_table.csv` | Statistics for the 4 demographic segments |
| `.env.template` | Template for API keys |

## Run it

Python 3.10 or newer.

```bash
cd ai_agent
python -m venv venv
venv\Scripts\activate          # on Mac or Linux: source venv/bin/activate
pip install -r requirements.txt
cp .env.template .env          # on Windows: copy .env.template .env
```

Open `.env` and add at least one key: `OPENAI_API_KEY`, `OPENROUTER_API_KEY` or `GGAI_API_KEY` (Google AI Studio). RAGAS validation uses OpenAI or Google models, so an OpenAI or Google key is needed for the scores.

```bash
streamlit run streamlit_app.py
```

The app opens at http://localhost:8501. Pick a provider in the sidebar, click **Initialize Agent**, then try a quick action or ask something like *"Generate a loyalty program for RFM cluster 2"*.

## Example questions

- What are the characteristics of the Loyal customers?
- Compare RFM cluster 1 and cluster 4.
- Which demographic group responds most to coupons?
- Suggest a marketing strategy for young couples with low income.

## Results

| RAGAS metric | Cluster analysis | Marketing strategy |
|---|---|---|
| Faithfulness | 0.93 | 0.79 |
| Answer relevancy | 0.63 | 0.64 |
| Context precision | 1.00 | 1.00 |
| Context recall | 1.00 | 1.00 |

The agent stays close to the data (high faithfulness), but its answers are long, which keeps answer relevancy just above the 0.6 threshold. When retrieval finds the wrong context, low context precision warns the user. More examples and failure cases are in section 4.9 of the [report](../reports/final_report.pdf).
