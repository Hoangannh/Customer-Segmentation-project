# Data

The raw data is not stored in this repository because it is about 900 MB.

**Dataset:** Dunnhumby, The Complete Journey
**Download:** https://www.kaggle.com/datasets/frtgnn/dunnhumby-the-complete-journey

It holds about 2.5 million grocery transactions from 2,500 households over two years, in 8 CSV files:

| File | What it contains |
|---|---|
| transaction_data.csv | Every product bought, one row per receipt line (main table) |
| hh_demographic.csv | Age, income, household size and children for each household |
| product.csv | Department, brand and category for each product |
| causal_data.csv | Whether a product was in the weekly mailer or on display |
| coupon.csv | Coupons sent in each campaign and the products they cover |
| coupon_redempt.csv | Coupons redeemed by each household |
| campaign_table.csv | Campaigns received by each household |
| campaign_desc.csv | Start and end day of each campaign |

The notebooks were run on Google Colab with the files stored in Google Drive. After downloading, upload the CSV files to your Drive and update the paths at the top of each notebook.

The small cluster summary tables the AI agent needs are already included in `ai_agent/data/`.
