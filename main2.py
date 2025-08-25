import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from enum import Enum

class OrderEvent(Enum):
    """LOBSTER-like event codes mapped to human-readable names."""
    SUBMISSION = 1
    CANCELLATION = 2
    DELETION = 3
    EXECUTION = 4
    HIDDEN_EXECUTION =5
    CROSS_TRADE = 6
    TRADING_HALT  = 7
    OTHER = 8

__EventMap = {}
Trade = ['OrderEvent.EXECUTION', 'OrderEvent.HIDDEN_EXECUTION', 'OrderEvent.CROSS_TRADE']
for e in OrderEvent:
    __EventMap[e.value] = e


window_size = 100
def make_action_state_pairs(actions,states):
    """
    Create candidate (action_t, state_{t-i}, delay) pairs for i=1...5 by aligning them based on the index 
    (we have one to one time mapping based on the index)

    Args:
        actions: DataFrame with at least ['Time','Event','Order_ID','Price','Size'].
        states:  DataFrame with at least ['Time', <state features...>].
        
    Returns:
        DataFrame of concatenated pairs ordered by action index and pair_type.
    """
    states = states.drop('Time', axis=1)
    actions_indexed = actions.reset_index().rename(columns={'index': 'original_idx'})
    states_indexed = states.reset_index().rename(columns={'index': 'original_idx'})
    
    for i in range(1,6):
        states_shifted = states_indexed.copy()
        states_shifted['original_idx'] = states_shifted['original_idx'] + i
        current_pairs = pd.merge(actions_indexed, states_shifted, on='original_idx', how='inner')
        current_pairs['pair_type'] = i
        current_pairs['Delay'] =   abs(actions_indexed['Time'].shift(i) - actions_indexed['Time'])
        if(i == 1):
            result = current_pairs
        else:
            result = pd.concat([current_pairs, result], ignore_index=True)

    result = result.sort_values(['original_idx', 'pair_type'])
    result = result.drop('original_idx', axis=1)
    
    return result.reset_index(drop=True)


def normalize_data(actions,states):
    """
    Applying rolling normalization. Also, maintain micro_price properly as it is needed for return_contribution. 

    Args:
        actions: DataFrame with at least ['Time','Event','Order_ID','Price','Size'].
        states:  DataFrame with at least ['Time', <state features...>].
        
    Returns:
        Normalized DataFrame
    """
    print("Rolling Normalization with window size 100")
    actions['Price_norm'] = (actions['Price'] - actions['Price'].rolling(window_size).mean()) / actions['Price'].rolling(window_size).std()
    actions['Size_norm'] = (actions['Size'] - actions['Size'].rolling(window_size).mean()) / actions['Size'].rolling(window_size).std()
    
    trade_mask = actions['Event'].isin(Trade)
    actions['Price'] = actions['Price'].astype(float)
    
    
    actions.loc[trade_mask, 'Price'] = states['Micro_Price'].shift(1)
    actions.fillna(0, inplace=True)
    
    states['CVI_Depth1'] = (states['CVI_Depth1'] - states['CVI_Depth1'].rolling(window_size).mean()) / states['CVI_Depth1'].rolling(window_size).std()
    states['Spread'] = (states['Spread'] - states['Spread'].rolling(window_size).mean()) / states['Spread'].rolling(window_size).std()
    states['Micro_Price_norm'] = (states['Micro_Price'] - states['Micro_Price'].rolling(window_size).mean()) / states['Micro_Price'].rolling(window_size).std()
    states['CVI_Depth5'] = (states['CVI_Depth5'] - states['CVI_Depth5'].rolling(window_size).mean()) / states['CVI_Depth5'].rolling(window_size).std()
    states['WAP_Diff_Depth5'] = (states['WAP_Diff_Depth5'] - states['WAP_Diff_Depth5'].rolling(window_size).mean()) / states['WAP_Diff_Depth5'].rolling(window_size).std()
    states['Recent_Signed_Trade_Volume'] = (states['Recent_Signed_Trade_Volume'] - states['Recent_Signed_Trade_Volume'].rolling(window_size).mean()) / states['Recent_Signed_Trade_Volume'].rolling(window_size).std()
    states['Recent_Liquidity_Absorb_Cancel_Imbalance'] = (states['Recent_Liquidity_Absorb_Cancel_Imbalance'] - states['Recent_Liquidity_Absorb_Cancel_Imbalance'].rolling(window_size).mean()) / states['Recent_Liquidity_Absorb_Cancel_Imbalance'].rolling(window_size).std()
    states.fillna(0, inplace=True)
    return actions,states



def finding_optimal_cluster_number(data):
    """
    Fit GMMs across a range of component counts and plot AIC/BIC and clustering quality metrics.

    Args:
        data: dataframe of paired rows (action + state features) filtered to your modeling subset.
    
    Output:
        An image with graphs of all metrics saved to 'GMM_A_<nrows>.png'.
    """
    data_extra = data[['Event','Time','Order_ID','pair_type','Delay','Price','Size','Micro_Price']].copy()
    data = data.drop(columns = ['Event','Time','Order_ID','pair_type','Delay','Price','Size','Micro_Price'],axis = 1)
    gmm_aic_scores = []
    gmm_bic_scores = []
    gmm_silhouette_scores = []
    gmm_calinski_harabasz_scores = []
    gmm_davies_bouldin_scores = []
    max_n_components = 25 
    n_components_range = range(5, max_n_components + 1)

    for n_comp in n_components_range:
        print(f"Calculating metrics for GMM with {n_comp} components...")
        
        gmm_model = GaussianMixture(n_components=n_comp, random_state=42, n_init=50, covariance_type='full')


        gmm_model.fit(data)
        gmm_labels = gmm_model.predict(data)
        temp_data = data

        score = silhouette_score(temp_data, gmm_labels)
        gmm_silhouette_scores.append(score)

        
        gmm_aic_scores.append(gmm_model.aic(temp_data))
        gmm_bic_scores.append(gmm_model.bic(temp_data))


        if len(np.unique(gmm_labels)) > 1:
            
            gmm_calinski_harabasz_scores.append(calinski_harabasz_score(temp_data, gmm_labels))
            gmm_davies_bouldin_scores.append(davies_bouldin_score(temp_data, gmm_labels))
        else:
            
            
            gmm_calinski_harabasz_scores.append(np.nan)
            gmm_davies_bouldin_scores.append(np.nan)


    
    plt.figure(figsize=(15, 10))

    plt.subplot(2, 2, 1)
    plt.plot(list(n_components_range), gmm_aic_scores, marker='o', label='AIC')
    plt.plot(list(n_components_range), gmm_bic_scores, marker='o', label='BIC')
    plt.title('GMM: AIC and BIC')
    plt.xlabel('Number of Components')
    plt.ylabel('Score')
    plt.legend()
    plt.grid(True)
    plt.xticks(list(n_components_range))

    plt.subplot(2, 2, 2)
    plt.plot(list(n_components_range), gmm_silhouette_scores, marker='o')
    plt.title('GMM: Silhouette Score')
    plt.xlabel('Number of Components')
    plt.ylabel('Silhouette Score')
    plt.grid(True)
    plt.xticks(list(n_components_range))

    plt.subplot(2, 2, 3)
    plt.plot(list(n_components_range), gmm_calinski_harabasz_scores, marker='o')
    plt.title('GMM: Calinski-Harabasz Index')
    plt.xlabel('Number of Components')
    plt.ylabel('Score')
    plt.grid(True)
    plt.xticks(list(n_components_range))

    plt.subplot(2, 2, 4)
    plt.plot(list(n_components_range), gmm_davies_bouldin_scores, marker='o')
    plt.title('GMM: Davies-Bouldin Index')
    plt.xlabel('Number of Components')
    plt.ylabel('Score')
    plt.grid(True)
    plt.xticks(list(n_components_range))

    plt.tight_layout()
    plt.savefig(f"GMM_A_{len(data)}")


def get_appropiate_state_action_pair(data,n_comp):
    """
    Fit a GMM with n_comp, attach cluster labels and max component probability to rows.


    Args:
        data: dataframe of paired rows (action + state features) filtered to your modeling subset.
        n_comp: no. of clusters
    
    Return:
        Write the fitted dataframe with cluster info.
    
    """
    data_extra = data[['Event','Time','Order_ID','pair_type','Delay','Price','Size','Micro_Price']].copy()
    data = data.drop(columns = ['Event','Time','Order_ID','pair_type','Delay','Price','Size','Micro_Price'],axis = 1)
    
    print(f"GMM with {n_comp} components...")
    gmm_model = GaussianMixture(n_components=n_comp, random_state=42, n_init=50, covariance_type='full')
    gmm_model.fit(data)
    gmm_labels = gmm_model.predict(data)
    gmm_probabilities = gmm_model.predict_proba(data)  
    
    temp_data = data.copy()  
    
    temp_data['Cluster'] = gmm_labels


    temp_data['Max_Probability'] = gmm_probabilities.max(axis=1)
        
    result = temp_data.join(data_extra, how='inner')
    result.to_csv('processed_data/temp_data.csv')
    return


actions = pd.read_csv('processed_data/action_data.csv',index_col=0)
states = pd.read_csv('processed_data/state_data.csv',index_col=0)

states.fillna(0, inplace=True)
actions.fillna(0, inplace=True)
actions, states = normalize_data(actions,states)

action_state_pairs = make_action_state_pairs(actions,states)

data = action_state_pairs[action_state_pairs['Event'].isin(Trade)]

finding_optimal_cluster_number(data)

no_of_cluster = int(input("Enter the number of cluster based on analysis (Recommended value after studing the graphs of indicator is 13)"))
get_appropiate_state_action_pair(data,no_of_cluster)

