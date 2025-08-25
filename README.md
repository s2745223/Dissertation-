# Delay-Aware LOB Analysis (EM-GMM Soft Pairing)

This project builds state–action pairs from LOBSTER order book + message data, clusters them with a Gaussian Mixture Model (GMM), and analyzes how delay impacts return contribution across regimes (clusters). It implements your dissertation pipeline: trade-time clubbing, LOB feature construction, soft pairing over lags, model selection for GMM, and per-cluster delay–return analysis.

How to run
## 1) Prerequisites & install
### Python 3.9+ recommended
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -U pip
pip install numpy pandas matplotlib scikit-learn statsmodels
### optional: pip install seaborn

## 2) Configure data paths

Edit the bottom of main.py and set your LOBSTER CSV paths:

order_book_file = "LOBSTER_SampleFile_AAPL_2012-06-21_10/AAPL_2012-06-21_34200000_57600000_orderbook_10.csv"
message_file    = "LOBSTER_SampleFile_AAPL_2012-06-21_10/AAPL_2012-06-21_34200000_57600000_message_10.csv"


Expected formats:

Order book: 4×N columns per level → Ask_Price_i, Ask_Size_i, Bid_Price_i, Bid_Size_i for i=1..N.

Message: Time, Event, Order_ID, Size, Price, Direction (LOBSTER convention, Time in seconds).

## 3) Run the three steps
### (1) Build features + aligned actions
python main.py
#### → writes processed_data/state_data.csv and processed_data/action_data.csv

### (2) Pair (action_t, state_{t-i}), sweep K for GMM, then fit final model
python main2.py
#### → saves GMM_A_<nrows>.png with AIC/BIC/Silhouette/CH/DB
####   then prompts: Enter the number of clusters (e.g., 13)
####   writes processed_data/temp_data.csv

### (3) Generate figures, tables, and regressions used in the dissertation
python main3.py
#### → saves outputs under ./delay_return_figures/


Notes
• The code treats “Time” as seconds from midnight (LOBSTER).
• Event encoding is handled robustly (string/enum/int).
• Rolling normalization window = 100.
• Lags used for pairing: pair_type ∈ {1..5}.
• Delay = |Time_t − Time_{t−i}| per candidate pair.

## Algorithm flow (overview)
<h4>Pipeline Overview</h2>
<pre>
[RAW LOBSTER CSVs]
    ├─ orderbook (ask/bid prices & sizes at each depth)
    └─ messages  (Time, Event, Order_ID, Size, Price, Direction)
        |
        v
(1) main.py  — feature building + alignment
    • Club trades at identical timestamps (sum Size), keep row alignment with LOB.
    • Compute snapshot features:
        - CVI_Depth1 = (Bid1 - Ask1) / (Bid1 + Ask1)
        - Spread, Micro_Price (weighted mid)
        - CVI_DepthK, WAP_Diff_DepthK (K=5 by default)
    • Compute recent-flow features per snapshot over a lookback window:
        - Recent_Signed_Trade_Volume
        - Recent_Liquidity_Absorb_Cancel_Imbalance
    → outputs: processed_data/state_data.csv, processed_data/action_data.csv

        |
        v
(2) main2.py  — soft pairing + clustering
    • Rolling-z normalize selected fields; for trades, set action Price = prev Micro_Price.
    • Build candidate pairs (action_t, state_{t−i}) for i=1..5.
    • Compute per-pair Delay = |Time_t − Time_{t−i}|.
    • Sweep K for GMM → inspect AIC/BIC & quality metrics; choose K.
    • Fit final GMM; attach Cluster + Max_Probability per pair.
    → output: processed_data/temp_data.csv (clustered, confidence-weighted pairs)

        |
        v
(3) main3.py  — impact analysis & figures
    • Competing pairs at the same Time:
        Prob_Norm = Max_Probability / Σ Max_Probability (per Time).
    • Per-row weighted contribution:
        Return_Contribution = (Micro_Price − Price) · Direction · Size · Prob_Norm
    • Summarize by Cluster + visualize (bars/boxplots/histograms/scatter).
    • Regress Return_Contribution ~ Delay per cluster (OLS).
    → outputs: CSV summaries + publication-ready figures in ./delay_return_figures/
</pre>

  
