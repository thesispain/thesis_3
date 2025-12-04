import pandas as pd
import numpy as np

# --- CONFIGURATION ---
MY_FLOWS_FILE = "unsw_1_labelled_flows.csv"
GROUND_TRUTH_FILE = "UNSW-NB15_GT.csv" 
OUTPUT_FILE = "unsw_1_labelled_flows_TRUE.csv"

def main():
    print("1. Loading your flows...")
    try:
        df_flows = pd.read_csv(MY_FLOWS_FILE)
    except FileNotFoundError:
        print("Error: Flow file not found.")
        return

    print("2. Loading Ground Truth...")
    try:
        df_gt = pd.read_csv(GROUND_TRUTH_FILE)
    except FileNotFoundError:
        print("Error: GT file not found.")
        return

    # --- CRITICAL OPTIMIZATION: Sort by Time ---
    print("3. Optimizing data structure (Sorting matches)...")
    if '_ws.col.Time' not in df_flows.columns:
        print("Error: '_ws.col.Time' column missing.")
        return
        
    # Sort the flows by time so we can use binary search
    df_flows = df_flows.sort_values(by='_ws.col.Time').reset_index(drop=True)
    
    # Convert columns to numpy arrays for super-fast access
    flow_times = df_flows['_ws.col.Time'].values
    flow_src = df_flows['ip.src'].values
    flow_dst = df_flows['ip.dst'].values
    
    # Create an array to store labels (default to current values)
    # We work on a separate array to avoid Pandas overhead in the loop
    flow_labels = df_flows['Attack category'].values.copy()
    
    print(f"4. Mapping {len(df_gt)} attack events using Binary Search...")
    
    attack_count = 0
    
    for i, row in df_gt.iterrows():
        try:
            # Get Attack Info
            t_start = float(row['Start time']) - 1.0 # 1s Buffer
            t_end = float(row['Last time']) + 1.0
            src_ip = row['Source IP']
            dst_ip = row['Destination IP']
            cat = row['Attack category'].strip()
            
            # --- BINARY SEARCH (The Speed Fix) ---
            # Find the index where this time window starts and ends
            # searchsorted is O(log N) - instant compared to scanning
            idx_start = np.searchsorted(flow_times, t_start, side='left')
            idx_end = np.searchsorted(flow_times, t_end, side='right')
            
            # If the range is valid
            if idx_start < idx_end:
                # Slice ONLY the relevant arrays
                slice_src = flow_src[idx_start:idx_end]
                slice_dst = flow_dst[idx_start:idx_end]
                
                # Check IPs only in this small time window
                # (A->B OR B->A)
                ip_match = (
                    ((slice_src == src_ip) & (slice_dst == dst_ip)) |
                    ((slice_src == dst_ip) & (slice_dst == src_ip))
                )
                
                # Apply labels where IPs matched
                if np.any(ip_match):
                    # We map the local slice indices back to global indices
                    global_indices = np.arange(idx_start, idx_end)[ip_match]
                    flow_labels[global_indices] = cat
                    attack_count += np.sum(ip_match)

        except Exception as e:
            pass # Skip malformed rows
            
        if i % 10000 == 0:
            print(f"Processed {i} / {len(df_gt)} events...")

    print("-" * 30)
    print(f"DONE! Labeled {attack_count} packets as Attacks.")
    
    # Assign the numpy array back to the DataFrame
    df_flows['Attack category'] = flow_labels
    
    print(f"Saving to {OUTPUT_FILE}...")
    df_flows.to_csv(OUTPUT_FILE, index=False)
    print("Finished.")

if __name__ == "__main__":
    main()