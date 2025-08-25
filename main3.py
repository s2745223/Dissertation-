
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from typing import Tuple


def Provide_analysis(result):
    """
    Quick EDA by cluster:
      - Bar chart of pair_type counts per cluster
      - Histogram of Delay per cluster
    """
    clusters = result['Cluster'].unique()
    for i in clusters:
        result_trim = result[result['Cluster'] == i]
        result_trim['pair_type'].value_counts().plot(kind='bar')
        plt.title('Count of Column Values')
        plt.xlabel('Values')
        plt.ylabel('Count')
        plt.show()
    
        
        plt.figure(figsize=(10, 6))
        temp = result_trim
        plt.hist(temp['Delay'], bins=100, alpha=0.7, edgecolor='black')
        plt.title('Distribution of Feature Values')
        plt.xlabel('Feature Value')
        plt.ylabel('Frequency')
        plt.grid(True, alpha=0.3)
        plt.show()
    
    return result

def calculate_delay_return_impact(result) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute per-row weighted return contribution and aggregate to cluster statistics.

    Per-row:
      Prob_Norm = Max_Probability / sum(Max_Probability) within the same Time (competing delays)
      Return_Contribution = (Micro_Price - Price) * Direction * Size * Prob_Norm

    Aggregates per Cluster:
      mean/median/std of Return_Contribution, count, and mean/median Delay.

    Returns:
        (cluster_stats, df_with_contrib)
    """
    df = result.copy()
    
    df['Prob_Norm'] = df.groupby('Time')['Max_Probability'].transform(lambda x: x / x.sum())

    df['Return_Contribution'] = (df['Micro_Price'] - df['Price']) * df['Direction'] * df['Size'] * df['Prob_Norm']

    cluster_stats = df.groupby('Cluster').agg(
        Mean_Return_Impact = ('Return_Contribution', 'mean'),
        Median_Return_Impact = ('Return_Contribution', 'median'),
        Std_Return_Impact = ('Return_Contribution', 'std'),
        Count = ('Return_Contribution', 'count'),
        Mean_Delay = ('Delay', 'mean'),
        Median_Delay = ('Delay', 'median')
    ).reset_index().sort_values('Cluster').reset_index(drop=True)

    return cluster_stats, df

def display_delay_return_figures(df: pd.DataFrame, outdir: str = "./delay_return_figures"):
    
    """
    Generates and saves:
      - cluster_return_impact_summary.csv
      - bar: Mean Return Impact by Cluster
      - scatter: Delay vs Return Contribution (sampled)
      - boxplot: Return Contribution by Cluster
      - histograms: one per cluster
      - per_trade_weighted_return.csv

    """
    
    cluster_stats, df = calculate_delay_return_impact(df)

    
    print("\nCluster Return Impact Summary:\n", cluster_stats)
    cluster_stats.to_csv("cluster_return_impact_summary.csv", index=False)

    
    table_path = os.path.join(outdir, "cluster_return_impact_summary.csv")
    cluster_stats.to_csv(table_path, index=False)

    
    plt.figure()
    plt.bar(cluster_stats['Cluster'].astype(str), cluster_stats['Mean_Return_Impact'])
    plt.title("Mean Return Impact by Cluster")
    plt.xlabel("Cluster")
    plt.ylabel("Mean Return Impact")
    bar_path = os.path.join(outdir, "mean_return_impact_by_cluster.png")
    plt.tight_layout()
    plt.savefig(bar_path, dpi=150)
    plt.show()

    
    plt.figure()
    
    df_scatter = df[['Delay', 'Return_Contribution', 'Cluster']].dropna()
    if len(df_scatter) > 100_000:
        df_scatter = df_scatter.sample(100_000, random_state=42)
    plt.scatter(df_scatter['Delay'], df_scatter['Return_Contribution'], alpha=0.3, s=6)
    plt.title("Delay vs Return Contribution (All Clusters)")
    plt.xlabel("Delay")
    plt.ylabel("Return Contribution")
    scatter_path = os.path.join(outdir, "delay_vs_return_contribution_scatter.png")
    plt.tight_layout()
    plt.savefig(scatter_path, dpi=150)
    plt.show()

    
    plt.figure()
    
    clusters_sorted = sorted(df['Cluster'].dropna().unique())
    data_by_cluster = [df[df['Cluster'] == c]['Return_Contribution'].dropna().values for c in clusters_sorted]
    plt.boxplot(data_by_cluster, labels=[str(c) for c in clusters_sorted], showfliers=False)
    plt.title("Return Contribution by Cluster (Boxplot)")
    plt.xlabel("Cluster")
    plt.ylabel("Return Contribution")
    box_path = os.path.join(outdir, "return_contribution_by_cluster_boxplot.png")
    plt.tight_layout()

    plt.savefig(box_path, dpi=150)
    plt.show()

    
    histogram_paths = []
    for c in clusters_sorted:
        plt.figure()
        vals = df[df['Cluster'] == c]['Return_Contribution'].dropna().values
        if len(vals) == 0:
            continue
        plt.hist(vals, bins=50)
        plt.title(f"Return Contribution Distribution – Cluster {c}")
        plt.xlabel("Return Contribution")
        plt.ylabel("Frequency")
        hpath = os.path.join(outdir, f"return_contribution_hist_cluster_{c}.png")
        plt.tight_layout()
        plt.savefig(hpath, dpi=150)
        plt.show()
        histogram_paths.append(hpath)
        
    per_trade = df.groupby(['Order_ID', 'Cluster'], as_index=False).agg(
        Weighted_Return=('Return_Contribution', 'sum'),
        Delay=('Delay', 'mean')
    )
    per_trade_path = os.path.join(outdir, "per_trade_weighted_return.csv")
    per_trade.to_csv(per_trade_path, index=False)

    
    
    print("\nPer-Trade Weighted Return (by Cluster)\n", per_trade.head(20))
    cluster_stats.to_csv("Per-Trade.csv", index=False)
    return {
        "table_csv": table_path,
        "bar_chart": bar_path,
        "scatter_all": scatter_path,
        "boxplot": box_path,
        "histograms": histogram_paths,
        "per_trade_csv": per_trade_path,
    }




def regression_return_vs_delay(df: pd.DataFrame, outdir: str = "./delay_return_figures"):
    """
    For each cluster, regress Return_Contribution ~ const + Delay (OLS) and save the text summary.

    Args:
        df: DataFrame compatible with calculate_delay_return_impact (will recompute contributions).
        outdir: directory to save regression .txt files.

    Output:
        The details of regression.
    """
    cluster_stats, df = calculate_delay_return_impact(df)

    os.makedirs(outdir, exist_ok=True)
    results_paths = {}

    clusters = sorted(df['Cluster'].dropna().unique())

    for c in clusters:
        sub = df[df['Cluster'] == c][['Delay', 'Return_Contribution']].dropna()
        if len(sub) < 10:
            continue  
        
        X = sm.add_constant(sub['Delay'])  
        y = sub['Return_Contribution']

        model = sm.OLS(y, X).fit()
        summary_str = model.summary().as_text()

        
        fname = os.path.join(outdir, f"regression_return_vs_delay_cluster_{c}.txt")
        with open(fname, "w") as f:
            f.write(summary_str)
        results_paths[c] = fname

    return results_paths



result = pd.read_csv('processed_data/temp_data.csv',index_col=0)
print(result.columns)
Provide_analysis(result)
display_delay_return_figures(result)
regression_return_vs_delay(result)

