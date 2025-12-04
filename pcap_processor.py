import pandas as pd
from scapy.all import rdpcap, PcapReader, IP, TCP, UDP
import os
import hashlib
import numpy as np

# --- CONFIGURATION ---
# The root folder containing your subfolders of PCAPs
PCAP_ROOT_FOLDER = "./pcap_data/" 
OUTPUT_CSV = "unsw_1_labelled_flows.csv"
LOG_FILE = "processed_files.log"

MAX_PACKETS = 32
FLOW_TIMEOUT = 120.0

def get_flow_id(src_ip, dst_ip, src_port, dst_port, proto):
    """
    Generates a unique flow_id for a 5-tuple.
    Sorts IPs/Ports to ensure bidirectional flows have the same ID.
    """
    if src_ip < dst_ip:
        key = f"{src_ip}:{src_port}-{dst_ip}:{dst_port}-{proto}"
    else:
        key = f"{dst_ip}:{dst_port}-{src_ip}:{src_port}-{proto}"
    
    # Create a deterministic integer hash (simulating uint64)
    return int(hashlib.md5(key.encode()).hexdigest()[:15], 16)

def process_pcap(pcap_file):
    print(f"--> Processing {pcap_file} ...")
    
    # Dictionary to store active flows: {flow_id: [packet_list]}
    flows = {}
    # Dictionary to store start time of flows: {flow_id: start_timestamp}
    flow_start_times = {}
    
    # Columns expected by the notebook
    packet_data = []

    try:
        # PcapReader is memory efficient for large files
        for pkt in PcapReader(pcap_file):
            
            # Filter: Must have IP layer (Paper Requirement)
            if not pkt.haslayer(IP):
                continue
                
            ip_layer = pkt[IP]
            timestamp = float(pkt.time)
            
            # Extract basic 5-tuple info
            src_ip = ip_layer.src
            dst_ip = ip_layer.dst
            proto = int(ip_layer.proto)
            
            # Handle Transport Layer (TCP/UDP)
            src_port = 0
            dst_port = 0
            tcp_flags = 0
            tcp_seq = 0
            tcp_ack = 0
            
            if pkt.haslayer(TCP):
                tcp = pkt[TCP]
                src_port = int(tcp.sport)
                dst_port = int(tcp.dport)
                tcp_flags = int(tcp.flags) 
                tcp_seq = int(tcp.seq)
                tcp_ack = int(tcp.ack)
                
            elif pkt.haslayer(UDP):
                udp = pkt[UDP]
                src_port = int(udp.sport)
                dst_port = int(udp.dport)
            
            # Generate Flow ID
            fid = get_flow_id(src_ip, dst_ip, src_port, dst_port, proto)
            
            # Initialize flow tracking
            if fid not in flow_start_times:
                flow_start_times[fid] = timestamp
                flows[fid] = {
                    'count': 0, 
                    'src_ip_init': src_ip 
                }
            
            # --- TRUNCATION RULES ---
            if flows[fid]['count'] >= MAX_PACKETS:
                continue
                
            if (timestamp - flow_start_times[fid]) > FLOW_TIMEOUT:
                continue

            flows[fid]['count'] += 1
            
            # Determine Direction
            direction = 1 if src_ip == flows[fid]['src_ip_init'] else 0

            # --- MAP TO NOTEBOOK COLUMNS ---
            row = {
                '_ws.col.Time': timestamp,
                'ip.src': src_ip,
                'ip.dst': dst_ip,
                'ip.hdr_len': int(ip_layer.ihl * 4),
                'ip.dsfield': int(ip_layer.tos),
                'ip.flags': int(ip_layer.flags),
                'ip.len': int(ip_layer.len),
                'ip.ttl': int(ip_layer.ttl),
                'ip.proto': proto,
                'packet.len': int(len(pkt)),
                'tcp.dstport': dst_port,
                'tcp.srcport': src_port,
                'tcp.flags': tcp_flags,
                'tcp.seq': tcp_seq,
                'tcp.ack': tcp_ack,
                'tcp.window_size_value': 0, 
                'tcp.payload': "",
                'tcp.label': 0,
                'flow_id': fid,
                'subflow': 0,
                'direction': direction,
                'payload_0': 0, 'payload_1': 0, 'payload_2': 0, 
                'payload_3': 0, 'payload_4': 0, 'payload_5': 0,
                'Attack category': 'Benign' 
            }
            packet_data.append(row)

    except Exception as e:
        print(f"Error reading {pcap_file}: {e}")
        return pd.DataFrame() # Return empty DF on failure

    return pd.DataFrame(packet_data)

def main():
    if not os.path.exists(PCAP_ROOT_FOLDER):
        print(f"Error: Folder '{PCAP_ROOT_FOLDER}' not found.")
        return

    # 1. Load list of already processed files to avoid double counting
    processed_files = set()
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, 'r') as f:
            processed_files = set(line.strip() for line in f)
        print(f"Found log file. Resuming... ({len(processed_files)} files already done).")

    # 2. Walk through all subfolders
    for root, dirs, files in os.walk(PCAP_ROOT_FOLDER):
        for file in files:
            if file.endswith(".pcap") or file.endswith(".pcapng"):
                full_path = os.path.join(root, file)
                
                # CHECK: Has this file been done already?
                if full_path in processed_files:
                    print(f"Skipping {file} (already processed).")
                    continue
                
                # PROCESS: Extract data
                df = process_pcap(full_path)
                
                # SAVE: Append to CSV immediately
                if not df.empty:
                    # Check if CSV exists to decide if we need to write the header
                    file_exists = os.path.isfile(OUTPUT_CSV)
                    
                    # specific mode 'a' means APPEND
                    df.to_csv(OUTPUT_CSV, mode='a', header=not file_exists, index=False)
                    print(f"   Saved {len(df)} packets from {file}")
                    
                    # LOG: Mark this file as done
                    with open(LOG_FILE, 'a') as log:
                        log.write(full_path + "\n")
                        processed_files.add(full_path)
                else:
                    print(f"   Warning: No packets extracted from {file}")

    print("All files processed!")

if __name__ == "__main__":
    main()