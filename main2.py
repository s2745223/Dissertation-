import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from enum import Enum
class OrderEvent(Enum):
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
    # read about this !
    print("Rolling Normalization with window size 100")
    actions['Price_norm'] = (actions['Price'] - actions['Price'].rolling(window_size).mean()) / actions['Price'].rolling(window_size).std()
    actions['Size_norm'] = (actions['Size'] - actions['Size'].rolling(window_size).mean()) / actions['Size'].rolling(window_size).std()
    
    trade_mask = actions['Event'].isin(Trade)
    actions['Price'] = actions['Price'].astype(float)
    
    # For trade rows, use previous (t-1) Micro_Price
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

def finding_optimal_cluster_number_extra(data):
    # --- Evaluation Metrics for K-Means ---
    print("\n--- Evaluating K-Means Clustering ---")
    data_extra = data[['Event','Time','Order_ID','pair_type']].copy()
    
    data = data.drop(columns = ['Event','Time','Order_ID','pair_type'],axis = 1)

    max_k = 20 # You can adjust this based on your Elbow plot, maybe up to 15 or 20
    k_range = range(5, max_k + 1) # Metrics like Silhouette are not defined for K=1
    inertia = []
    kmeans_calinski_harabasz_scores = []
    kmeans_davies_bouldin_scores = []

    for k in k_range:
        print(f"Calculating metrics for K-Means with K = {k}...")
        kmeans_model = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans_labels = kmeans_model.fit_predict(data)

        # Calculate metrics
        
        #ch_score = calinski_harabasz_score(data, kmeans_labels)
        #db_score = davies_bouldin_score(data, kmeans_labels)

        #inertia.append(kmeans_model.inertia_)
        #kmeans_calinski_harabasz_scores.append(ch_score)
        #kmeans_davies_bouldin_scores.append(db_score)

        cluster_labels = kmeans_model.labels_

        
        cluster_centers = kmeans_model.cluster_centers_

        temp_data = pd.DataFrame(columns=data.columns)
        temp_distance = []
        temp_min_distane = -1
        
        previous_order_ID = 0
        t = 1
        j=0
        for i, row in data.iterrows():
            if(i >= t*100000):
                
                t = t + 1
                print(f'Completed till {i}')
            
            if(previous_order_ID != data_extra.loc[i,'Order_ID'] or len(temp_distance) == 5):
                previous_order_ID = data_extra.loc[i,'Order_ID']
                if(temp_distance):                    
                    temp_data.loc[temp_selected_index] = temp_selected
                    
                    
                temp_selected = data.loc[i]
                temp_selected_index = i
                temp_distance = []
                temp_min_distane = -1

            
            assigned_cluster_id = cluster_labels[j]
            j = j + 1
            centroid = cluster_centers[assigned_cluster_id]
            
            distance = np.linalg.norm(row.values - centroid) 
            
            if(temp_min_distane == -1 or distance < temp_min_distane):
                temp_selected = data.loc[i]
                temp_selected_index = i
                temp_min_distane = distance
            temp_distance.append(distance)
        
        kmeans_model = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans_labels = kmeans_model.fit_predict(temp_data)

        #Calculate metrics
        
        ch_score = calinski_harabasz_score(temp_data, kmeans_labels)
        db_score = davies_bouldin_score(temp_data, kmeans_labels)

        inertia.append(kmeans_model.inertia_)
        kmeans_calinski_harabasz_scores.append(ch_score)
        kmeans_davies_bouldin_scores.append(db_score)
            

    # Plotting K-Means Evaluation Metrics
    plt.figure(figsize=(15, 5))
    plt.subplot(1, 3, 1)
    plt.plot(list(k_range), inertia, marker='o')
    
    plt.title('Elbow Method for Optimal K (K-Means)')
    plt.xlabel('Number of Clusters (K)')
    plt.ylabel('Inertia (Sum of Squared Distances)')
    plt.xticks(list(k_range))
    plt.grid(True)
    


    plt.subplot(1, 3, 2)
    plt.plot(list(k_range), kmeans_calinski_harabasz_scores, marker='o')
    plt.title('K-Means: Calinski-Harabasz Index')
    plt.xlabel('Number of Clusters (K)')
    plt.ylabel('Score')
    plt.grid(True)
    plt.xticks(list(k_range))

    plt.subplot(1, 3, 3)
    plt.plot(list(k_range), kmeans_davies_bouldin_scores, marker='o')
    plt.title('K-Means: Davies-Bouldin Index')
    plt.xlabel('Number of Clusters (K)')
    plt.ylabel('Score')
    plt.grid(True)
    plt.xticks(list(k_range))

    plt.tight_layout()
    plt.savefig(f'KM_B_{len(data)}')

def finding_optimal_cluster_number(data):
    
    data_extra = data[['Event','Time','Order_ID','pair_type','Delay','Price','Size','Micro_Price']].copy()
    data = data.drop(columns = ['Event','Time','Order_ID','pair_type','Delay','Price','Size','Micro_Price'],axis = 1)
    gmm_aic_scores = []
    gmm_bic_scores = []
    gmm_silhouette_scores = []
    gmm_calinski_harabasz_scores = []
    gmm_davies_bouldin_scores = []
    max_n_components = 25 # Adjust this based on your previous Elbow/AIC/BIC plots if you have a narrower range
    n_components_range = range(5, max_n_components + 1)

    for n_comp in n_components_range:
        print(f"Calculating metrics for GMM with {n_comp} components...")
        # Initialize GMM model
        # n_init=10 is good practice to run multiple initializations and pick the best one
        # You can experiment with different covariance_type ('full', 'tied', 'diag', 'spherical')
        # 'full' is most flexible but also most complex.
        gmm_model = GaussianMixture(n_components=n_comp, random_state=42, n_init=50, covariance_type='full')

        # Fit the model
        # Use the full data for fitting the model if computational resources allow
        gmm_model.fit(data)
        # Get hard cluster assignments for metrics that require them
        # This predicts the most likely cluster for each data point
        gmm_labels = gmm_model.predict(data)
        temp_data = data

        score = silhouette_score(temp_data, gmm_labels)
        gmm_silhouette_scores.append(score)

        # Calculate AIC and BIC using the full data
        gmm_aic_scores.append(gmm_model.aic(temp_data))
        gmm_bic_scores.append(gmm_model.bic(temp_data))

        # Calculate other metrics
        # Ensure there's more than one unique cluster label predicted for metrics
        # like Silhouette. If GMM collapses components, np.unique(gmm_labels) might be < 2.
        if len(np.unique(gmm_labels)) > 1:
            
            gmm_calinski_harabasz_scores.append(calinski_harabasz_score(temp_data, gmm_labels))
            gmm_davies_bouldin_scores.append(davies_bouldin_score(temp_data, gmm_labels))
        else:
            # Append NaN or 0 if the metric is not applicable (e.g., only one cluster found)
            
            gmm_calinski_harabasz_scores.append(np.nan)
            gmm_davies_bouldin_scores.append(np.nan)


    # Plotting GMM Evaluation Metrics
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
    data_extra = data[['Event','Time','Order_ID','pair_type','Delay','Price','Size','Micro_Price']].copy()
    data = data.drop(columns = ['Event','Time','Order_ID','pair_type','Delay','Price','Size','Micro_Price'],axis = 1)
    
    print(f"GMM with {n_comp} components...")
    gmm_model = GaussianMixture(n_components=n_comp, random_state=42, n_init=50, covariance_type='full')
    gmm_model.fit(data)
    gmm_labels = gmm_model.predict(data)
    gmm_probabilities = gmm_model.predict_proba(data)  # Get probabilities
    
    temp_data = data.copy()  # Add .copy() to avoid potential issues
    
    temp_data['Cluster'] = gmm_labels

    # Add probability columns for each component
    #for i in range(n_comp):
    #    temp_data[f'Prob_Cluster_{i}'] = gmm_probabilities[:, i]
    
    # Optional: Add the maximum probability (probability of assigned cluster)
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
#finding_optimal_cluster_number_extra(data)
no_of_cluster = int(input("Enter the number of cluster based on analysis (Recommended value after studing the graphs of indicator is 13)"))
get_appropiate_state_action_pair(data,no_of_cluster)

