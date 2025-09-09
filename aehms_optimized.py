import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import io
import time

# Page configuration
st.set_page_config(
    page_title="AEHMS - Prototype",
    page_icon="🔧",
    layout="wide"
)

# Function to generate initial sample data with descriptive names
def generate_sample_data(num_equipment=3, points_per_equipment=30):
    """Generate initial sample equipment data for demonstration purposes"""
    np.random.seed(42)
    # Descriptive equipment names instead of codes
    equipment_names = [
        "Hydraulic Pump A", 
        "Centrifugal Compressor B", 
        "Gearbox Assembly C",
        "Belt Conveyor D",
        "Cooling Tower E",
        "Air Handling Unit F"
    ]
    equipment_ids = equipment_names[:num_equipment]
    data = []
    
    for equipment_id in equipment_ids:
        # Generate data points for each equipment
        for i in range(points_per_equipment):
            # Base values with some randomness
            temp = np.random.normal(70, 10)  # Normal temp around 70°C
            vibration = np.random.normal(0.5, 0.2)  # Normal vibration around 0.5 mm/s
            pressure = np.random.normal(100, 15)  # Normal pressure around 100 psi
            oil_level = np.random.normal(80, 10)  # Normal oil level around 80%
            
            # Introduce some anomalies for maintenance required cases
            maintenance_required = 0
            if temp > 90 or vibration > 1.0 or pressure > 130 or oil_level < 30:
                maintenance_required = 1
            elif temp > 85 or vibration > 0.8 or pressure > 120 or oil_level < 40:
                # Random chance of maintenance required for borderline cases
                maintenance_required = np.random.choice([0, 1], p=[0.7, 0.3])
            
            data.append({
                "EquipmentID": equipment_id,
                "Timestamp": str(pd.Timestamp.now() - pd.Timedelta(seconds=(points_per_equipment-i)*5)),
                "Temperature": max(0, temp),  # Ensure non-negative values
                "Vibration": max(0, vibration),
                "Pressure": max(0, pressure),
                "Oil_Level": max(0, min(100, oil_level)),  # Between 0-100%
                "Hours_of_Operation": i * 0.08,  # Assuming 5 minutes per data point
                "Maintenance_Required": maintenance_required
            })
    
    return pd.DataFrame(data)

# Function to generate live data points with descriptive names
def generate_live_data_points(equipment_ids, points_per_equipment=5):
    """Generate multiple live data points for each equipment"""
    data = []
    base_time = pd.Timestamp.now()
    
    for equipment_id in equipment_ids:
        # Generate multiple data points for each equipment
        for i in range(points_per_equipment):
            # Base values with some randomness
            temp = np.random.normal(70, 10)  # Normal temp around 70°C
            vibration = np.random.normal(0.5, 0.2)  # Normal vibration around 0.5 mm/s
            pressure = np.random.normal(100, 15)  # Normal pressure around 100 psi
            oil_level = np.random.normal(80, 10)  # Normal oil level around 80%
            
            # Introduce some anomalies for maintenance required cases
            maintenance_required = 0
            if temp > 90 or vibration > 1.0 or pressure > 130 or oil_level < 30:
                maintenance_required = 1
            elif temp > 85 or vibration > 0.8 or pressure > 120 or oil_level < 40:
                # Random chance of maintenance required for borderline cases
                maintenance_required = np.random.choice([0, 1], p=[0.7, 0.3])
            
            # Slight time offset for multiple points
            timestamp_offset = pd.Timedelta(milliseconds=i*200)
            
            data.append({
                "EquipmentID": equipment_id,
                "Timestamp": str(base_time - timestamp_offset),
                "Temperature": max(0, temp),  # Ensure non-negative values
                "Vibration": max(0, vibration),
                "Pressure": max(0, pressure),
                "Oil_Level": max(0, min(100, oil_level)),  # Between 0-100%
                "Hours_of_Operation": np.random.uniform(0, 100),  # Random hours for demo
                "Maintenance_Required": maintenance_required
            })
    
    return pd.DataFrame(data)

# Function to train the machine learning model
def train_model(data):
    """Train a Random Forest Classifier model on the provided data"""
    # Select features and target
    features = ['Temperature', 'Vibration', 'Pressure', 'Oil_Level', 'Hours_of_Operation']
    X = data[features]
    y = data['Maintenance_Required']
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train the model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Make predictions and calculate accuracy
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    return model, accuracy, features

# Function to create gauge chart for sensor readings
def create_gauge_chart(value, title, min_val, max_val, warning_threshold, critical_threshold):
    """Create a gauge chart for sensor readings with color-coded ranges"""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title={'text': title},
        gauge={
            'axis': {'range': [min_val, max_val]},
            'bar': {'color': "black"},
            'steps': [
                {'range': [min_val, warning_threshold], 'color': "green"},
                {'range': [warning_threshold, critical_threshold], 'color': "yellow"},
                {'range': [critical_threshold, max_val], 'color': "red"}
            ],
            'threshold': {
                'line': {'color': "black", 'width': 4},
                'thickness': 0.75,
                'value': value
            }
        }
    ))
    fig.update_layout(height=200)
    return fig

# Function to generate maintenance report
def generate_report(flagged_equipment, summary_stats):
    """Generate a maintenance report as a downloadable CSV"""
    report_data = {
        "Report Generated": [pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")],
        "Total Equipment Flagged": [len(flagged_equipment)],
        "Average Temperature of Flagged": [flagged_equipment['Temperature'].mean() if len(flagged_equipment) > 0 else 0],
        "Average Vibration of Flagged": [flagged_equipment['Vibration'].mean() if len(flagged_equipment) > 0 else 0],
        "Average Pressure of Flagged": [flagged_equipment['Pressure'].mean() if len(flagged_equipment) > 0 else 0]
    }
    
    report_df = pd.DataFrame(report_data)
    csv_buffer = io.StringIO()
    report_df.to_csv(csv_buffer, index=False)
    return csv_buffer.getvalue()

# Main application
def main():
    st.title("Automated Equipment Health Monitoring System (AEHMS)")
    st.markdown("""
    **Prototype Version** - Real-time equipment health monitoring and predictive maintenance system.
    """)
    
    # Initialize session state for live data
    if 'live_data' not in st.session_state:
        st.session_state.live_data = pd.DataFrame()
    
    if 'is_generating_live_data' not in st.session_state:
        st.session_state.is_generating_live_data = False
    
    # Sidebar for user inputs
    with st.sidebar:
        st.title("⚙️ Controls")
        
        # File uploader
        uploaded_file = st.file_uploader("Upload Equipment Data (CSV)", type=["csv"])
        
        # Checkbox for using sample data
        use_sample_data = st.checkbox("Use Sample Data", value=False)
        
        # Live data generation controls
        st.subheader("Live Data Simulation")
        if st.button("▶️ Start Live Data", use_container_width=True):
            st.session_state.is_generating_live_data = True
            # Initialize with some sample data
            st.session_state.live_data = generate_sample_data(3, 20)
            st.success("Live data generation started!")
        
        if st.button("⏹️ Stop Live Data", use_container_width=True):
            st.session_state.is_generating_live_data = False
            st.info("Live data generation stopped.")
        
        # Show live data status
        if st.session_state.is_generating_live_data:
            st.success("Live data active")
        else:
            st.info("Live data inactive")
    
    # Load data based on user selection
    data = None
    if uploaded_file is not None:
        try:
            data = pd.read_csv(uploaded_file)
            st.sidebar.success("Data loaded!")
        except Exception as e:
            st.sidebar.error(f"Error loading data: {e}")
    elif use_sample_data:
        data = generate_sample_data()
        st.sidebar.info("Using sample data")
    elif not st.session_state.live_data.empty:
        data = st.session_state.live_data
        st.sidebar.info("Using live data")
    
    # Generate live data points if enabled
    if st.session_state.is_generating_live_data and not st.session_state.live_data.empty:
        # Generate 10 new data points for each equipment every cycle
        equipment_ids = st.session_state.live_data['EquipmentID'].unique()
        new_data = generate_live_data_points(equipment_ids, 10)
        
        # Add new points to existing data
        st.session_state.live_data = pd.concat([st.session_state.live_data, new_data], ignore_index=True)
        
        # Keep only the latest 200 data points to prevent memory issues
        if len(st.session_state.live_data) > 200:
            st.session_state.live_data = st.session_state.live_data.tail(200)
        
        # Update the data variable
        data = st.session_state.live_data
    
    # Navigation
    section = st.sidebar.radio("Go to", ["Dashboard", "Equipment Comparison", "Predictive Maintenance", "Maintenance Alerts"])
    
    # Dashboard Section
    if section == "Dashboard":
        st.header("📊 Equipment Dashboard")
        
        if data is not None:
            # Show data metrics
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Total Records", len(data))
            col2.metric("Equipment Count", len(data['EquipmentID'].unique()))
            col3.metric("Avg. Temperature", f"{data['Temperature'].mean():.1f}°C")
            col4.metric("Maintenance Alerts", len(data[data['Maintenance_Required'] == 1]))
            
            # Time-series plots
            st.subheader("Sensor Data Trends")
            equipment_ids = data['EquipmentID'].unique()
            selected_equipment = st.selectbox("Select Equipment", equipment_ids)
            
            # Filter data for selected equipment
            equipment_data = data[data['EquipmentID'] == selected_equipment].sort_values('Timestamp')
            
            # Create subplot for all sensors
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=equipment_data['Timestamp'], y=equipment_data['Temperature'], 
                                   mode='lines+markers', name='Temperature (°C)'))
            fig.add_trace(go.Scatter(x=equipment_data['Timestamp'], y=equipment_data['Vibration'], 
                                   mode='lines+markers', name='Vibration (mm/s)', yaxis='y2'))
            fig.add_trace(go.Scatter(x=equipment_data['Timestamp'], y=equipment_data['Pressure'], 
                                   mode='lines+markers', name='Pressure (psi)', yaxis='y3'))
            fig.add_trace(go.Scatter(x=equipment_data['Timestamp'], y=equipment_data['Oil_Level'], 
                                   mode='lines+markers', name='Oil Level (%)', yaxis='y4'))
            
            fig.update_layout(
                title=f"Sensor Data for {selected_equipment}",
                xaxis=dict(title="Time"),
                yaxis=dict(title="Temperature (°C)", side='left'),
                yaxis2=dict(title="Vibration (mm/s)", side='right', overlaying='y'),
                yaxis3=dict(title="Pressure (psi)", side='right', overlaying='y', anchor='free', position=0.9),
                yaxis4=dict(title="Oil Level (%)", side='right', overlaying='y', anchor='free', position=0.1),
                legend=dict(x=0, y=1.2, orientation='h')
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Current status gauges
            st.subheader("Current Equipment Status")
            if not equipment_data.empty:
                latest_data = equipment_data.iloc[-1]  # Most recent reading
                
                gauge_col1, gauge_col2, gauge_col3, gauge_col4 = st.columns(4)
                
                with gauge_col1:
                    st.plotly_chart(create_gauge_chart(
                        latest_data['Temperature'], "Temperature (°C)", 0, 150, 80, 100), 
                        use_container_width=True)
                
                with gauge_col2:
                    st.plotly_chart(create_gauge_chart(
                        latest_data['Vibration'], "Vibration (mm/s)", 0, 2, 0.7, 1.2), 
                        use_container_width=True)
                
                with gauge_col3:
                    st.plotly_chart(create_gauge_chart(
                        latest_data['Pressure'], "Pressure (psi)", 0, 200, 120, 150), 
                        use_container_width=True)
                
                with gauge_col4:
                    st.plotly_chart(create_gauge_chart(
                        latest_data['Oil_Level'], "Oil Level (%)", 0, 100, 40, 20), 
                        use_container_width=True)
        else:
            st.info("Please upload data, use sample data, or start live data generation.")
    
    # Equipment Comparison Dashboard
    elif section == "Equipment Comparison":
        st.header("🔄 Equipment Comparison Dashboard")
        
        if data is not None:
            # Get unique equipment names
            equipment_ids = data['EquipmentID'].unique()
            
            if len(equipment_ids) > 1:
                # Side-by-side comparison
                st.subheader("Side-by-Side Equipment Comparison")
                
                # Allow user to select equipment for comparison (default to first 3)
                selected_equipment = st.multiselect(
                    "Select Equipment to Compare", 
                    equipment_ids, 
                    default=equipment_ids[:min(3, len(equipment_ids))]
                )
                
                if len(selected_equipment) >= 2:
                    # Filter data for selected equipment
                    comparison_data = data[data['EquipmentID'].isin(selected_equipment)]
                    
                    # Calculate latest metrics for each selected equipment
                    latest_metrics = comparison_data.groupby('EquipmentID').tail(1)[[
                        'EquipmentID', 'Temperature', 'Vibration', 'Pressure', 'Oil_Level'
                    ]].reset_index(drop=True)
                    
                    # Calculate fleet averages for benchmarking
                    fleet_averages = data[[
                        'Temperature', 'Vibration', 'Pressure', 'Oil_Level'
                    ]].mean().to_dict()
                    
                    # Display comparison table
                    st.subheader("Current Metrics Comparison")
                    st.dataframe(latest_metrics.set_index('EquipmentID'), use_container_width=True)
                    
                    # Benchmarking against fleet averages
                    st.subheader("Performance Benchmarking")
                    
                    # Create benchmarking visualization
                    benchmark_data = []
                    for equipment in selected_equipment:
                        equipment_data = latest_metrics[latest_metrics['EquipmentID'] == equipment].iloc[0]
                        for metric in ['Temperature', 'Vibration', 'Pressure', 'Oil_Level']:
                            benchmark_data.append({
                                'Equipment': equipment,
                                'Metric': metric,
                                'Value': equipment_data[metric],
                                'Fleet_Average': fleet_averages[metric],
                                'Deviation': equipment_data[metric] - fleet_averages[metric],
                                'Deviation_Percent': ((equipment_data[metric] - fleet_averages[metric]) / fleet_averages[metric]) * 100
                            })
                    
                    benchmark_df = pd.DataFrame(benchmark_data)
                    
                    # Display benchmarking table
                    st.dataframe(benchmark_df.pivot(index='Equipment', columns='Metric', values=['Value', 'Fleet_Average', 'Deviation_Percent']).round(2), 
                               use_container_width=True)
                    
                    # Visualization of benchmarking
                    fig_benchmark = px.bar(benchmark_df, x='Equipment', y='Deviation_Percent', color='Metric',
                                         title='Deviation from Fleet Averages (%)',
                                         labels={'Deviation_Percent': 'Deviation from Average (%)'})
                    st.plotly_chart(fig_benchmark, use_container_width=True)
                    
                    # Deviation analysis
                    st.subheader("Deviation Analysis")
                    
                    # Identify equipment with significant deviations (>10% from average)
                    significant_deviations = benchmark_df[abs(benchmark_df['Deviation_Percent']) > 10]
                    
                    if not significant_deviations.empty:
                        st.warning("⚠️ Significant Deviations Detected")
                        st.dataframe(significant_deviations[['Equipment', 'Metric', 'Value', 'Fleet_Average', 'Deviation_Percent']].round(2),
                                   use_container_width=True)
                        
                        # Group by equipment to show which ones have multiple issues
                        equipment_issues = significant_deviations.groupby('Equipment').size().sort_values(ascending=False)
                        st.subheader("Equipment with Multiple Deviations")
                        for equipment, count in equipment_issues.items():
                            st.write(f"🔧 {equipment}: {count} parameters significantly deviating from normal")
                    else:
                        st.success("✅ All equipment operating within normal ranges")
                    
                    # Radar chart for multi-parameter comparison
                    st.subheader("Multi-Parameter Performance Radar")
                    
                    # Normalize values for radar chart (0-1 scale)
                    normalized_data = []
                    for equipment in selected_equipment:
                        equipment_data = latest_metrics[latest_metrics['EquipmentID'] == equipment].iloc[0]
                        normalized_row = {'Equipment': equipment}
                        for metric in ['Temperature', 'Vibration', 'Pressure', 'Oil_Level']:
                            # Normalize to 0-1 range (assuming reasonable ranges)
                            if metric == 'Temperature':
                                normalized_row[metric] = min(1, max(0, equipment_data[metric] / 150))
                            elif metric == 'Vibration':
                                normalized_row[metric] = min(1, max(0, equipment_data[metric] / 2))
                            elif metric == 'Pressure':
                                normalized_row[metric] = min(1, max(0, equipment_data[metric] / 200))
                            elif metric == 'Oil_Level':
                                normalized_row[metric] = min(1, max(0, equipment_data[metric] / 100))
                        normalized_data.append(normalized_row)
                    
                    normalized_df = pd.DataFrame(normalized_data)
                    
                    # Create radar chart
                    fig_radar = go.Figure()
                    
                    for i, equipment in enumerate(selected_equipment):
                        equipment_data = normalized_df[normalized_df['Equipment'] == equipment].iloc[0]
                        fig_radar.add_trace(go.Scatterpolar(
                            r=[equipment_data['Temperature'], equipment_data['Vibration'], 
                               equipment_data['Pressure'], equipment_data['Oil_Level']],
                            theta=['Temperature', 'Vibration', 'Pressure', 'Oil Level'],
                            fill='toself',
                            name=equipment
                        ))
                    
                    fig_radar.update_layout(
                        polar=dict(
                            radialaxis=dict(
                                visible=True,
                                range=[0, 1]
                            )),
                        showlegend=True,
                        title="Normalized Equipment Performance Comparison"
                    )
                    
                    st.plotly_chart(fig_radar, use_container_width=True)
                else:
                    st.info("Please select at least 2 equipment for comparison")
            else:
                st.info("Need at least 2 different equipment to compare. Start live data generation or upload data with multiple equipment.")
        else:
            st.info("Please upload data, use sample data, or start live data generation.")
    
    # Predictive Maintenance Section
    elif section == "Predictive Maintenance":
        st.header("🔮 Predictive Maintenance")
        
        if data is not None:
            # Train the model
            with st.spinner("Training predictive model..."):
                model, accuracy, features = train_model(data)
            
            # Display model accuracy
            st.metric(label="Model Accuracy", value=f"{accuracy:.2%}")
            
            # Feature importance
            st.subheader("Feature Importance")
            feature_importance = pd.DataFrame({
                'feature': features,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=True)
            
            fig_importance = px.bar(feature_importance, 
                                  x='importance', 
                                  y='feature', 
                                  orientation='h',
                                  title="Feature Importance in Predicting Maintenance Requirements")
            st.plotly_chart(fig_importance, use_container_width=True)
            
            # Real-time prediction interface
            st.subheader("Real-time Prediction")
            with st.form("prediction_form"):
                col1, col2 = st.columns(2)
                
                with col1:
                    temp = st.number_input("Temperature (°C)", value=70.0, min_value=0.0, max_value=150.0)
                    vibration = st.number_input("Vibration (mm/s)", value=0.5, min_value=0.0, max_value=5.0)
                    pressure = st.number_input("Pressure (psi)", value=100.0, min_value=0.0, max_value=300.0)
                
                with col2:
                    oil_level = st.number_input("Oil Level (%)", value=80.0, min_value=0.0, max_value=100.0)
                    hours_operation = st.number_input("Hours of Operation", value=100.0, min_value=0.0)
                
                submitted = st.form_submit_button("Predict Maintenance")
                
                if submitted:
                    # Prepare input data for prediction
                    input_data = np.array([[temp, vibration, pressure, oil_level, hours_operation]])
                    
                    # Make prediction
                    prediction = model.predict(input_data)[0]
                    probability = model.predict_proba(input_data)[0]
                    
                    # Display results
                    if prediction == 1:
                        st.error("⚠️ Maintenance Required")
                        st.progress(float(probability[1]))
                        st.write(f"Probability: {probability[1]:.2%}")
                    else:
                        st.success("✅ Equipment OK")
                        st.progress(float(probability[0]))
                        st.write(f"Probability: {probability[0]:.2%}")
        else:
            st.info("Please upload data, use sample data, or start live data generation.")
    
    # Maintenance Alerts Section
    elif section == "Maintenance Alerts":
        st.header("🚨 Maintenance Alerts")
        
        if data is not None:
            # Train the model
            with st.spinner("Analyzing equipment data..."):
                model, accuracy, features = train_model(data)
            
            # Get latest data for each equipment
            latest_data = data.groupby('EquipmentID').tail(1).reset_index(drop=True)
            
            # Predict maintenance for all equipment
            prediction_features = ['Temperature', 'Vibration', 'Pressure', 'Oil_Level', 'Hours_of_Operation']
            X_latest = latest_data[prediction_features]
            maintenance_predictions = model.predict(X_latest)
            maintenance_probabilities = model.predict_proba(X_latest)[:, 1]  # Probability of maintenance required
            
            # Add predictions to the data
            latest_data['Maintenance_Prediction'] = maintenance_predictions
            latest_data['Maintenance_Probability'] = maintenance_probabilities
            
            # Filter equipment that requires maintenance
            flagged_equipment = latest_data[latest_data['Maintenance_Prediction'] == 1]
            
            # Display maintenance alerts
            if not flagged_equipment.empty:
                st.warning(f"⚠️ {len(flagged_equipment)} equipment need attention")
                display_columns = ['EquipmentID', 'Temperature', 'Vibration', 'Pressure', 'Oil_Level', 
                                 'Maintenance_Probability']
                st.dataframe(flagged_equipment[display_columns].sort_values('Maintenance_Probability', ascending=False),
                           use_container_width=True)
            else:
                st.success("✅ All equipment are in good condition")
                st.dataframe(latest_data[['EquipmentID', 'Maintenance_Probability']].sort_values('Maintenance_Probability'),
                           use_container_width=True)
            
            # Generate report
            if st.button("📥 Generate Report"):
                report_content = generate_report(flagged_equipment, data.describe())
                st.download_button(
                    label="Download CSV Report",
                    data=report_content,
                    file_name="maintenance_report.csv",
                    mime="text/csv"
                )
        else:
            st.info("Please upload data, use sample data, or start live data generation.")

if __name__ == "__main__":
    # Run the main function
    main()
    
    # Auto-refresh the app every 3 seconds when live data is enabled
    if 'is_generating_live_data' in st.session_state and st.session_state.is_generating_live_data:
        time.sleep(1)
        st.rerun()