
from os import path
import numpy as np
import pandas as pd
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

for e in OrderEvent:
    __EventMap[e.value] = e

def get_orderEvent(eventid):
    return __EventMap[eventid]

def club_trade_data(lob_df, tick_df):
    lob_mod = pd.DataFrame(columns=lob_df.columns)
    tick_mod = pd.DataFrame(columns=tick_df.columns)
    updated_row = None
    current_time = None
    current_lob_row = None
    
    for index, row in tick_df.iterrows():
        if(len(tick_mod) != len(lob_mod)): 
            print("ERROR")
        if(index%1000 == 0 ):
            print(f'Completed for {index} Entries')
            
        if row['Event'] in [OrderEvent.EXECUTION, OrderEvent.HIDDEN_EXECUTION, OrderEvent.CROSS_TRADE]:
            if row['Time'] != current_time:
                # If we have accumulated data for previous time, save it
                if current_time is not None:
                    tick_mod.loc[len(tick_mod)] = updated_row
                    lob_mod.loc[len(lob_mod)] = current_lob_row
            
                # Start new time group
                current_time = row['Time']
                updated_row = row.copy()  # Create a copy to modify
                
            else:
                # Same time, cumulate the Size
                updated_row['Size'] += row['Size']  # Use row instead of tick_df[index]
                

            current_lob_row = lob_df.iloc[index].copy()  # Get corresponding LOB row  
        else:
            if current_time is not None:
                tick_mod.loc[len(tick_mod)] = updated_row
                lob_mod.loc[len(lob_mod)] = current_lob_row
            current_time = None
            tick_mod.loc[len(tick_mod)] = tick_df.iloc[index].copy()
            lob_mod.loc[len(lob_mod)] = lob_df.iloc[index].copy()


    # Don't forget the last group
    if current_time is not None:
        tick_mod.loc[len(tick_mod)] = updated_row
        lob_mod.loc[len(lob_mod)] = current_lob_row
    
    return lob_mod, tick_mod


def process_data_features(lob_df, tick_df, depth_levels=10, deep_k=5, recent_window_ms=60):
    """
    Calculates LOB-based and dynamic features for each LOB update.

    Args:
        lob_df (pd.DataFrame): DataFrame containing LOB snapshots with 'Timestamp'.
        tick_df (pd.DataFrame): DataFrame containing tick-by-tick order level data with 'Time', 'Event', 'Size', 'Price', 'Direction'.
        depth_levels (int): The maximum depth of your LOB data (e.g., 10 for Ask/Bid_Price_10).
        deep_k (int): The specific depth for 'deeper' cumulative features (e.g., 5).
        recent_window_ms (int): Time window in seconds for 'recent' dynamic features.

    Returns:
        pd.DataFrame: Original LOB DataFrame with added feature columns.
    """

    lob_df, tick_df = club_trade_data(lob_df,tick_df)

    features_df = pd.DataFrame()

    # --- LOB Static Features (calculated per row/snapshot) ---

    # 1. Cumulative Volume Imbalance (Depth 1)
    features_df['CVI_Depth1'] = (lob_df['Bid_Size_1'] - lob_df['Ask_Size_1']) / \
                                (lob_df['Bid_Size_1'] + lob_df['Ask_Size_1'])

    # 2. Spread
    features_df['Spread'] = lob_df['Ask_Price_1'] - lob_df['Bid_Price_1']

    # 3. Micro-Price
    features_df['Micro_Price'] = lob_df['Bid_Price_1'] + \
                                 features_df['Spread'] * (lob_df['Ask_Size_1'] / \
                                                          (lob_df['Bid_Size_1'] + lob_df['Ask_Size_1']))

    # 4. Cumulative Volume Imbalance (Deeper Depth, k)
    features_df[f'Cum_Bid_Volume_{deep_k}'] = 0
    features_df[f'Cum_Ask_Volume_{deep_k}'] = 0
    for i in range(1, deep_k + 1):
        features_df[f'Cum_Bid_Volume_{deep_k}'] += lob_df[f'Bid_Size_{i}']
        features_df[f'Cum_Ask_Volume_{deep_k}'] += lob_df[f'Ask_Size_{i}']

    features_df[f'CVI_Depth{deep_k}'] = (features_df[f'Cum_Bid_Volume_{deep_k}'] - features_df[f'Cum_Ask_Volume_{deep_k}']) / \
                                      (features_df[f'Cum_Bid_Volume_{deep_k}'] + features_df[f'Cum_Ask_Volume_{deep_k}'])
    


    # 5. Weighted Average Price (WAP) Difference for Deeper Depth (k)
    features_df[f'WAP_Bid_{deep_k}'] = 0
    features_df[f'WAP_Ask_{deep_k}'] = 0
    features_df[f'Sum_Bid_Price_Volume_{deep_k}'] = 0
    features_df[f'Sum_Ask_Price_Volume_{deep_k}'] = 0

    for i in range(1, deep_k + 1):
        features_df[f'Sum_Bid_Price_Volume_{deep_k}'] += (lob_df[f'Bid_Price_{i}'] * lob_df[f'Bid_Size_{i}'])
        features_df[f'Sum_Ask_Price_Volume_{deep_k}'] += (lob_df[f'Ask_Price_{i}'] * lob_df[f'Ask_Size_{i}'])

    features_df[f'WAP_Bid_{deep_k}'] = features_df[f'Sum_Bid_Price_Volume_{deep_k}'] / features_df[f'Cum_Bid_Volume_{deep_k}']
    features_df[f'WAP_Ask_{deep_k}'] = features_df[f'Sum_Ask_Price_Volume_{deep_k}'] / features_df[f'Cum_Ask_Volume_{deep_k}']

    features_df[f'WAP_Diff_Depth{deep_k}'] = features_df[f'WAP_Ask_{deep_k}'] - features_df[f'WAP_Bid_{deep_k}']
    # Drop temporary columns
    features_df = features_df.drop(columns=[
        f'Sum_Bid_Price_Volume_{deep_k}', f'Sum_Ask_Price_Volume_{deep_k}',
        f'WAP_Bid_{deep_k}', f'WAP_Ask_{deep_k}',f'Cum_Bid_Volume_{deep_k}', f'Cum_Ask_Volume_{deep_k}'
    ])
    

    # --- Dynamic Features (calculated by looking back in tick_df for each LOB row) ---

    features_df['Recent_Signed_Trade_Volume'] = np.nan
    features_df['Recent_Liquidity_Absorb_Cancel_Imbalance'] = np.nan
    features_df['Time'] = tick_df['Time']
    Trade = [OrderEvent.EXECUTION, OrderEvent.HIDDEN_EXECUTION, OrderEvent.CROSS_TRADE]
    Cancel = [OrderEvent.CANCELLATION, OrderEvent.DELETION]
    for idx, lob_row in features_df.iterrows():
        current_lob_time = lob_row['Time']
        window_start_time = current_lob_time - recent_window_ms

        # Filter tick data for the current window
        recent_ticks = tick_df[(tick_df['Time'] > window_start_time) & (tick_df['Time'] <= current_lob_time)].copy()
        
        if not recent_ticks.empty:
            # 6. Recent Signed Trade Volume
            executed_trades = recent_ticks[recent_ticks['Event'].isin(Trade)].copy()
            
            if not executed_trades.empty:
                
                # Determine trade direction based on LOB best prices at the moment of the trade
                # (Simplified: using the current LOB snapshot's best prices.
                # For high precision, you'd need the LOB state at *each trade's timestamp*.)
                # Here, we use a simple heuristic for direction based on price relative to LOB mid.
                # A more robust way would be to align trade price with corresponding LOB ask/bid at that trade's time.
                # For simplicity in this example, we'll classify based on the trade price vs mid price from the LOB snapshot.
                # For true accuracy, you'd need the LOB state *at the trade time*.
                # Given we're trying to compute FOR *each LOB update*, we use that LOB update's prices as context.

                # Let's simplify and assume Direction 'BUY' / 'SELL' from tick data is correct.
                # If not, you'd apply a tick/quote rule here using recent_lob_state.
                executed_trades['Signed_Volume'] = executed_trades.apply(
                    lambda x: x['Size'] if x['Direction'] == 1 else -x['Size'], axis=1
                )
                total_abs_trade_volume = executed_trades['Size'].sum()
                if total_abs_trade_volume > 0:
                    features_df.loc[idx, 'Recent_Signed_Trade_Volume'] = \
                        executed_trades['Signed_Volume'].sum() / total_abs_trade_volume
                else:
                    features_df.loc[idx, 'Recent_Signed_Trade_Volume'] = 0 # No trades in window

            # 7. Recent Liquidity Absorption/Cancellation Imbalance
            # This is more complex and depends on understanding LOB 'events'.
            # A common proxy: compare cancellations vs. new additions or just total volume removed from LOB.
            # Let's use 'cancellations' as a proxy for 'liquidity removal/cancellation'
            # And 'ADD' events as 'liquidity addition'

            # This calculation will be simplified, as true absorption requires tracking LOB changes.
            # We'll use 'CANCEL' events as a proxy for liquidity being "removed" from the book without a trade.
            # And 'ADD' events as liquidity "added".

            # A more robust "Liquidity Absorption" needs to track (prev_size - current_size)
            # at a price level if no price change.
            # For this example, we'll focus on 'CANCEL' events and 'ADD' events.

            # Simplified: Net volume of cancellations (negative) vs additions (positive)
            net_liquidity_change_by_event = 0
            total_abs_liquidity_change = 0
            
            for _, tick_row in recent_ticks.iterrows():
                if tick_row['Event'] == OrderEvent.CANCELLATION or tick_row['Event'] == OrderEvent.DELETION:
                    # Assuming 'Direction' for CANCEL indicates which side it was on.
                    # Or infer from price relative to LOB snapshot's mid
                    if tick_row['Direction'] == 1: # Bid side cancel
                        net_liquidity_change_by_event -= tick_row['Size'] # Removal of buy liquidity
                    elif tick_row['Direction'] == -1: # Ask side cancel
                        net_liquidity_change_by_event += tick_row['Size'] # Removal of sell liquidity
                    total_abs_liquidity_change += tick_row['Size']
                elif tick_row['Event'] ==  OrderEvent.SUBMISSION:
                    if tick_row['Direction'] == 1: # Bid side add
                        net_liquidity_change_by_event += tick_row['Size'] # Addition of buy liquidity
                    elif tick_row['Direction'] == -1: # Ask side add
                        net_liquidity_change_by_event -= tick_row['Size'] # Addition of sell liquidity
                    total_abs_liquidity_change += tick_row['Size']

            if total_abs_liquidity_change > 0:
                features_df.loc[idx, 'Recent_Liquidity_Absorb_Cancel_Imbalance'] = \
                    net_liquidity_change_by_event / total_abs_liquidity_change
            else:
                features_df.loc[idx, 'Recent_Liquidity_Absorb_Cancel_Imbalance'] = 0
        if(idx%1000 == 0 ):
            print(f'Completed for {idx} Entries')
            print(features_df.loc[idx])

    return tick_df,features_df

def read_single_day_data( order_book_file, message_file):
        file_name = path.basename(order_book_file)
        file_base = path.splitext(file_name)[0]
        

        myorderbooks = pd.read_csv(order_book_file, header=None)
        mymessages = pd.read_csv(message_file, header=None)
        columns = []
        for iCol in range(int(len(myorderbooks.columns) / 4 + 0.5)):
            columns.append('Ask_Price_{0}'.format(iCol + 1))
            columns.append('Ask_Size_{0}'.format(iCol + 1))
            columns.append('Bid_Price_{0}'.format(iCol + 1))
            columns.append('Bid_Size_{0}'.format(iCol + 1))
        myorderbooks.columns = columns
        mymessages.columns = ['Time', 'Event', 'Order_ID', 'Size', 'Price', 'Direction']
        mymessages.Event = mymessages['Event'].map(get_orderEvent)
        return myorderbooks,mymessages
order_book_file = "LOBSTER_SampleFile_AAPL_2012-06-21_10/AAPL_2012-06-21_34200000_57600000_orderbook_10.csv"
message_file = "LOBSTER_SampleFile_AAPL_2012-06-21_10/AAPL_2012-06-21_34200000_57600000_message_10.csv"
myorderbooks,mymessages = read_single_day_data(order_book_file, message_file)

print(mymessages.head())
print(myorderbooks.head())

actions, features_df = process_data_features(myorderbooks,mymessages)
print(features_df.head())
features_df.to_csv('processed_data/state_data.csv')
actions.to_csv('processed_data/action_data.csv')

