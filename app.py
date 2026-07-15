import streamlit as st
import pandas as pd
import re
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

st.set_page_config(layout="centered", page_title="Server Log Anomaly Dashboard")
st.title("Welcome! This dashboard will parse logs and detect anomalies.")

def parse_log_file(uploaded_file):
    bytes_data = uploaded_file.read()
    raw_text = bytes_data.decode("utf-8")

    raw_lines = [line.strip() for line in raw_text.split('\n') if line.strip()]
    lines = []
    ip_start_pattern = re.compile(r'^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}')

    for line in raw_lines:
        # If line starts with an IP address, it is a healthy new entry
        if ip_start_pattern.match(line):
            lines.append(line)
        else:
            # If it doesn't start with an IP, stitch it to the tail of the previous line
            if lines:
                lines[-1] = lines[-1] + " " + line
            else:
                lines.append(line)

    log_pattern = re.compile(
        r'(?P<ip>\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})(?:\s+-\s+-)?\s+\['
        r'(?P<timestamp>[^\]]+)\]\s+"'
        r'(?P<method>[A-Z]+)\s+'
        r'(?P<endpoint>[^\s"]+)\s+[^"]+"\s+'
        r'(?P<status>\d{3})\s+'
        r'(?P<size>\d+)'
    )

    parsed_records = []

    for line in lines:
        match = log_pattern.search(line)
        if match:
            data = match.groupdict()
            data['status'] = int(data['status'])
            data['size'] = int(data['size'])
            parsed_records.append(data)

    df = pd.DataFrame(parsed_records)

    if not df.empty:
        df['timestamp'] = pd.to_datetime(df['timestamp'], format='%d/%b/%Y:%H:%M:%S %z', errors='coerce')
        
    return df, len(lines)
    
def detect_anomalies(df):
    if df.empty:
        return pd.DataFrame(), []
    
    ip_groups = df.groupby('ip').size().to_frame('total_requests')

    ip_groups['4xx_count'] = df[df['status'].between(400, 499)].groupby('ip').size()
    ip_groups['4xx_count'] = ip_groups['4xx_count'].fillna(0)

    ip_groups['4xx_ratio'] = ip_groups['4xx_count'] / ip_groups['total_requests']

    ip_groups['max_bytes'] = df.groupby('ip')['size'].max()

    time_span = df.groupby('ip')['timestamp'].agg(lambda x: (x.max() - x.min()).total_seconds())
    time_span = time_span.apply(lambda x : 1.0 if x<=0 else x)
    ip_groups['requests_per_minute'] = (ip_groups['total_requests'] / time_span) * 60

    feature_cols = ['total_requests', '4xx_ratio', 'max_bytes', 'requests_per_minute']
    X = ip_groups[feature_cols].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(contamination=0.25, random_state=42)
    ip_groups['anomaly_flag'] = model.fit_predict(X_scaled)

    anomalous_ips = ip_groups[ip_groups['anomaly_flag'] == -1].index.tolist()

    return ip_groups.reset_index(), anomalous_ips

with st.expander("Quick Guide: How it Works", expanded=True):
    col_guide1, col_guide2, col_guide3 = st.columns(3)
    with col_guide1:
        st.markdown("##### 1. Parse & Clean")
        st.write("The engine automatically accepts raw server text files, irons out formatting fragments, and extracts structural variables (IP, status codes, size).")
    with col_guide2:
        st.markdown("##### 2. Behavioral Profiling")
        st.write("Traffic metadata gets compiled by user IP to track activity speed, single file byte footprints, and authentication failure loops.")
    with col_guide3:
        st.markdown("##### 3. AI Threat Hunting")
        st.write("An Unsupervised **Isolation Forest** model standardizes data and isolates statistical outliers instantly without relying on hardcoded rules.")
uploaded_file = st.file_uploader("Upload access.log", type=['log', 'txt'])


if uploaded_file is not None:

    parsed_df, total_lines = parse_log_file(uploaded_file)

    if(parsed_df.empty):
        st.error("No valid server log lines could be read. Please check your data format.")
    else:
        st.subheader("Cleaned & Structured Log Database (parsed_df)")
        st.write("This is how your unstructured text looks after our RegEx pipeline organizes it into columns:")
        st.dataframe(parsed_df, use_container_width=True)
        st.markdown("---")
        analysis_df, flagged_list = detect_anomalies(parsed_df)

        bad_traffic_df = analysis_df[analysis_df['ip'].isin(flagged_list)].copy()

        st.subheader("High-Level Metrics")
        col1, col2, col3 = st.columns(3)

        col1.metric(label="Total Lines Extracted", value=total_lines)
        col2.metric(label="Unique IPs Found", value=parsed_df['ip'].nunique())
        col3.metric(
            label="Anomalies Identified",
            value=len(flagged_list),
            delta="Action Recommended" if len(flagged_list) > 0 else "Clear", 
            delta_color="inverse"
        )

        st.markdown("---")

        st.subheader("Visual Traffic Analytics")
        
        chart_col1 = st.columns(1)[0]
            
        with chart_col1:
            st.markdown("##### Top 5 Most Active IP Addresses")
            
            top_5_ips = analysis_df.sort_values(by='total_requests', ascending=False).head(5)
            
            st.bar_chart(
                top_5_ips,
                x='ip',
                y='total_requests',
                color='#ff4b4b',  
                use_container_width=True
            )

        st.markdown("---")

        st.subheader("Security Behavioral Map")
        st.write("This interactive multi-variable chart maps overall user volume against auth failure behavior:")
        
        # We rename columns specifically to look pleasant as axis labels on a chart
        chart_df = analysis_df.rename(columns={
            'total_requests': 'Total Actions Volume',
            '4xx_count': 'Total Server Failures (4xx Count)'
        })
        
        # Renders an interactive native scatter chart mapping volume vs errors per user
        st.scatter_chart(
            chart_df,
            x='Total Actions Volume',
            y='Total Server Failures (4xx Count)',
            color='ip',
            use_container_width=True
        )
        
        st.markdown("---")

        st.subheader("High-Risk IPs Flagged for Investigation")

        if not bad_traffic_df.empty:

            clean_display = bad_traffic_df.rename(columns={
                'ip' : 'IP Address',
                'total_requests' : 'Total Actions',
                '4xx_ratio' : 'Failed Login Rate (4xx)',
                'max_bytes' : 'Max File Sent (Bytes)',
                'requests_per_minute': 'Actions / Minute'
            })

            st.dataframe(
                clean_display[['IP Address', 'Total Actions', 'Failed Login Rate (4xx)', 'Max File Sent (Bytes)', 'Actions / Minute']],
                use_container_width=True,
                hide_index=True
            )
        else:
            st.success("No critical security outliers caught.")
