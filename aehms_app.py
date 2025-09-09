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
    page_title="Automated Equipment Health Monitoring System",
    page_icon="🔧",
    layout="wide"
)

# Function to generate initial sample data
def generate_sample_data(num_equipment=3, points_per_equipment=30):
    """Generate initial sample equipment data for demonstration purposes"""
    np.random.seed(42)
    equipment_ids = [f"EQ-{i:03d}" for i in range(1, num_equipment + 1)]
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

# Function to generate live data points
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
            timestamp_offset = pd.Timedelta(milliseconds=i*100)
            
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
    This system helps monitor equipment health by analyzing sensor data to predict potential failures 
    and recommend preventive maintenance. Upload your equipment data or use the sample data to get started.
    """)
    
    # Initialize session state for live data
    if 'live_data' not in st.session_state:
        st.session_state.live_data = pd.DataFrame()
    
    if 'is_generating_live_data' not in st.session_state:
        st.session_state.is_generating_live_data = False
    
    # Sidebar for user inputs
    st.sidebar.title("Navigation & Settings")
    
    # File uploader
    uploaded_file = st.sidebar.file_uploader("Upload Equipment Data (CSV)", type=["csv"])
    
    # Checkbox for using sample data
    use_sample_data = st.sidebar.checkbox("Use Sample Data", value=False)
    
    # Live data generation controls
    st.sidebar.subheader("Live Data Simulation")
    if st.sidebar.button("Start Live Data Generation"):
        st.session_state.is_generating_live_data = True
        # Initialize with some sample data
        st.session_state.live_data = generate_sample_data(3, 20)
        st.sidebar.success("Live data generation started!")
    
    if st.sidebar.button("Stop Live Data Generation"):
        st.session_state.is_generating_live_data = False
        st.sidebar.info("Live data generation stopped.")
    
    # Load data based on user selection
    data = None
    if uploaded_file is not None:
        try:
            data = pd.read_csv(uploaded_file)
            st.sidebar.success("Data successfully loaded!")
        except Exception as e:
            st.sidebar.error(f"Error loading data: {e}")
    elif use_sample_data:
        data = generate_sample_data()
        st.sidebar.info("Using sample data for demonstration")
    elif not st.session_state.live_data.empty:
        data = st.session_state.live_data
        st.sidebar.info("Using live simulated data")
    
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
        st.sidebar.info(f"Generated {len(new_data)} new data points")
    
    # Navigation
    section = st.sidebar.radio("Go to", ["Dashboard", "Predictive Maintenance", "Maintenance Alerts & Reporting"])
    
    # Dashboard Section
    if section == "Dashboard":
        st.header("Equipment Dashboard")
        
        # Show live data status
        if st.session_state.is_generating_live_data:
            st.success("Live data generation is active! New data points are being generated every few seconds.")
        elif data is not None:
            st.info("Live data generation is not active. Displaying static data.")
        
        if data is not None:
            # Display raw data
            st.subheader("Equipment Data Overview")
            st.dataframe(data.tail(10))  # Show latest 10 rows
            
            # Summary statistics
            st.subheader("Summary Statistics")
            st.write(data.describe())
            
            # Equipment selection
            equipment_ids = data['EquipmentID'].unique()
            selected_equipment = st.selectbox("Select Equipment to Analyze", equipment_ids)
            
            # Filter data for selected equipment
            equipment_data = data[data['EquipmentID'] == selected_equipment].sort_values('Timestamp')
            
            # Time-series plots
            st.subheader(f"Sensor Data for {selected_equipment}")
            col1, col2 = st.columns(2)
            
            with col1:
                # Temperature plot
                fig_temp = px.line(equipment_data, x='Timestamp', y='Temperature', 
                                 title='Temperature Over Time')
                fig_temp.update_layout(xaxis_title="Time", yaxis_title="Temperature (°C)")
                st.plotly_chart(fig_temp, use_container_width=True)
                
                # Pressure plot
                fig_pressure = px.line(equipment_data, x='Timestamp', y='Pressure', 
                                     title='Pressure Over Time')
                fig_pressure.update_layout(xaxis_title="Time", yaxis_title="Pressure (psi)")
                st.plotly_chart(fig_pressure, use_container_width=True)
            
            with col2:
                # Vibration plot
                fig_vibration = px.line(equipment_data, x='Timestamp', y='Vibration', 
                                      title='Vibration Over Time')
                fig_vibration.update_layout(xaxis_title="Time", yaxis_title="Vibration (mm/s)")
                st.plotly_chart(fig_vibration, use_container_width=True)
                
                # Oil Level plot
                fig_oil = px.line(equipment_data, x='Timestamp', y='Oil_Level', 
                                title='Oil Level Over Time')
                fig_oil.update_layout(xaxis_title="Time", yaxis_title="Oil Level (%)")
                st.plotly_chart(fig_oil, use_container_width=True)
            
            # Gauge charts for current status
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
            
            # Correlation heatmap
            st.subheader("Sensor Data Correlation")
            numeric_columns = ['Temperature', 'Vibration', 'Pressure', 'Oil_Level', 'Hours_of_Operation']
            correlation_matrix = data[numeric_columns].corr()
            fig_corr = px.imshow(correlation_matrix, 
                               text_auto=True, 
                               aspect="auto",
                               color_continuous_scale='RdBu_r',
                               title="Correlation Matrix of Sensor Data")
            st.plotly_chart(fig_corr, use_container_width=True)
            
        else:
            st.info("Please upload a CSV file, select 'Use Sample Data', or start 'Live Data Generation' to view the dashboard.")
    
    # Predictive Maintenance Section
    elif section == "Predictive Maintenance":
        st.header("Predictive Maintenance Analysis")
        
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
            st.subheader("Real-time Maintenance Prediction")
            st.markdown("Enter current sensor readings to predict maintenance requirements:")
            
            with st.form("prediction_form"):
                col1, col2 = st.columns(2)
                
                with col1:
                    temp = st.number_input("Temperature (°C)", value=70.0, min_value=0.0, max_value=150.0)
                    vibration = st.number_input("Vibration (mm/s)", value=0.5, min_value=0.0, max_value=5.0)
                    pressure = st.number_input("Pressure (psi)", value=100.0, min_value=0.0, max_value=300.0)
                
                with col2:
                    oil_level = st.number_input("Oil Level (%)", value=80.0, min_value=0.0, max_value=100.0)
                    hours_operation = st.number_input("Hours of Operation", value=100.0, min_value=0.0)
                
                submitted = st.form_submit_button("Predict Maintenance Requirement")
                
                if submitted:
                    # Prepare input data for prediction
                    input_data = np.array([[temp, vibration, pressure, oil_level, hours_operation]])
                    
                    # Make prediction
                    prediction = model.predict(input_data)[0]
                    probability = model.predict_proba(input_data)[0]
                    
                    # Display results
                    if prediction == 1:
                        st.error("⚠️ Maintenance Likely Required")
                        st.progress(float(probability[1]))
                        st.write(f"Probability of maintenance required: {probability[1]:.2%}")
                    else:
                        st.success("✅ Equipment in Good Condition")
                        st.progress(float(probability[0]))
                        st.write(f"Probability of good condition: {probability[0]:.2%}")
        else:
            st.info("Please upload a CSV file, select 'Use Sample Data', or start 'Live Data Generation' to perform predictive maintenance analysis.")
    
    # Maintenance Alerts & Reporting Section
    elif section == "Maintenance Alerts & Reporting":
        st.header("Maintenance Alerts & Reporting")
        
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
            st.subheader("Equipment Requiring Maintenance")
            if not flagged_equipment.empty:
                st.warning(f"⚠️ {len(flagged_equipment)} pieces of equipment flagged for maintenance")
                display_columns = ['EquipmentID', 'Temperature', 'Vibration', 'Pressure', 'Oil_Level', 
                                 'Hours_of_Operation', 'Maintenance_Probability']
                st.dataframe(flagged_equipment[display_columns].sort_values('Maintenance_Probability', ascending=False))
            else:
                st.success("✅ All equipment is in good condition")
                st.dataframe(latest_data[['EquipmentID', 'Maintenance_Probability']].sort_values('Maintenance_Probability'))
            
            # Generate report
            st.subheader("Maintenance Report")
            if st.button("Generate Maintenance Report"):
                report_content = generate_report(flagged_equipment, data.describe())
                st.download_button(
                    label="Download Report (CSV)",
                    data=report_content,
                    file_name="maintenance_report.csv",
                    mime="text/csv"
                )
        else:
            st.info("Please upload a CSV file, select 'Use Sample Data', or start 'Live Data Generation' to view maintenance alerts.")

if __name__ == "__main__":
    # Run the main function
    main()
    
    # Auto-refresh the app every 5 seconds when live data is enabled
    if 'is_generating_live_data' in st.session_state and st.session_state.is_generating_live_data:
        time.sleep(1)
        st.rerun()
