# Automated Equipment Health Monitoring System (AEHMS)

This is a Streamlit web application for monitoring equipment health through sensor data analysis, predictive maintenance modeling, and maintenance reporting.

## Features

- **File Uploader**: Upload CSV files with equipment sensor data
- **Interactive Dashboard**: Visualize sensor data and equipment health metrics
- **Predictive Maintenance**: Machine learning model to predict maintenance requirements
- **Maintenance Alerts**: Identify equipment that requires attention
- **Reporting**: Generate downloadable maintenance reports

## Installation

1. Clone or download this repository
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Running the Application

To run the AEHMS application, use the following command:

```bash
streamlit run aehms_app.py
```

The application will open in your default web browser. If it doesn't, navigate to `http://localhost:8501` in your browser.

## Using the Application

1. **Upload Data**: Use the sidebar to upload a CSV file with equipment data or select "Use Sample Data" for demonstration
2. **Navigate Sections**: Use the radio buttons in the sidebar to navigate between:
   - Dashboard: View equipment data and visualizations
   - Predictive Maintenance: See model accuracy and make real-time predictions
   - Maintenance Alerts & Reporting: View flagged equipment and generate reports

## Data Format

The application expects CSV files with the following columns:
- `EquipmentID`: Unique identifier for each piece of equipment
- `Timestamp`: Date and time of the reading
- `Temperature`: Temperature reading in Celsius
- `Vibration`: Vibration measurement in mm/s
- `Pressure`: Pressure reading in psi
- `Oil_Level`: Oil level percentage
- `Hours_of_Operation`: Total hours the equipment has been in operation
- `Maintenance_Required`: Target variable (0 for No, 1 for Yes)

## Sample Data

If you don't have data to upload, the application can generate sample data for demonstration purposes. Simply check the "Use Sample Data" checkbox in the sidebar.