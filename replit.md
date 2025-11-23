# Computer Laboratory Predictive Maintenance System

## Overview
AI-powered predictive maintenance system for computer laboratories using Random Forest machine learning models to predict equipment failures and estimate remaining useful life.

## Features

### Core Features (MVP)
- **Data Upload & Management**: Upload CSV files or generate sample data for testing
- **Random Forest Classification**: Predicts equipment failure risk (Low/Medium/High)
- **Random Forest Regression**: Estimates remaining useful life in days
- **Interactive Dashboard**: Visualizations of equipment health metrics and trends
- **Maintenance Scheduling**: Automated maintenance schedule generation with priority levels
- **Feature Importance Analysis**: Identify key factors predicting equipment failure
- **Model Performance Metrics**: Track accuracy, precision, recall, F1, RMSE, R²

### Advanced Features
- **PostgreSQL Database**: Persistent storage of equipment data, predictions, alerts, and model history
- **REST API**: Real-time data ingestion from lab monitoring systems
- **Anomaly Detection**: Isolation Forest algorithm to detect unusual equipment behavior
- **Alert System**: Automated alert generation based on configurable thresholds
- **Email Notifications**: SMTP-based email alerts for critical equipment conditions
- **Model Retraining**: Incremental learning with accumulated data, version tracking

## Technology Stack
- **Frontend**: Streamlit
- **Backend**: Python, Flask (API server)
- **Database**: PostgreSQL (via Replit)
- **ML Libraries**: scikit-learn (Random Forest, Isolation Forest)
- **Visualization**: Plotly, Matplotlib, Seaborn
- **Data Processing**: Pandas, NumPy

## Project Structure
```
├── app.py                 # Main Streamlit application
├── database.py            # Database models and operations
├── api_server.py          # REST API server for data ingestion
├── .streamlit/config.toml # Streamlit configuration
└── replit.md              # Project documentation
```

## Database Schema

### Tables
1. **equipment**: Equipment records with metrics (CPU temp, usage, errors, etc.)
2. **predictions**: Classification and regression predictions with timestamps
3. **model_metadata**: Model training history and performance metrics
4. **alerts**: Equipment alerts with severity levels and resolution status
5. **anomaly_detections**: Anomaly detection results with scores

## API Endpoints

### Base URL: http://localhost:8000

- `GET /health` - Health check
- `POST /api/equipment/add` - Add/update single equipment record
- `POST /api/equipment/batch` - Batch add/update equipment records
- `GET /api/equipment/list` - List all equipment
- `GET /api/equipment/{id}` - Get equipment by ID

## Usage Instructions

### 1. Data Upload
- Navigate to **Data Upload** page
- Option 1: Upload CSV with equipment metrics
- Option 2: Generate sample data for testing

### 2. Model Training
- Navigate to **Model Training & Predictions**
- Train Classification model for failure risk prediction
- Train Regression model for remaining life estimation
- View model performance metrics and feature importance

### 3. Dashboard Analytics
- Navigate to **Dashboard & Analytics**
- View real-time equipment health metrics
- Analyze risk distribution and health trends
- Identify critical equipment requiring attention

### 4. Maintenance Scheduling
- Navigate to **Maintenance Schedule**
- Filter by priority, risk level, and equipment type
- Download maintenance schedule as CSV
- View maintenance timeline

### 5. Anomaly Detection
- Navigate to **Anomaly Detection**
- Run Isolation Forest algorithm
- Identify equipment with unusual behavior patterns
- View anomaly scores and distributions

### 6. Alerts & Notifications
- Navigate to **Alerts & Notifications**
- Generate alerts based on equipment conditions
- Configure SMTP email notifications
- Manage and resolve active alerts

### 7. API Integration
- Navigate to **API Documentation**
- View API endpoints and examples
- Integrate with lab monitoring systems
- Track model training history

## API Integration Example

```python
import requests

# Add equipment data via API
equipment_data = {
    "equipment_id": "PC-001",
    "equipment_type": "Desktop",
    "age_days": 365,
    "cpu_temp_avg": 65.5,
    "cpu_usage_avg": 45.2,
    "memory_usage_avg": 60.0,
    "disk_usage_percent": 75.0,
    "boot_time_seconds": 45.0,
    "error_count_last_week": 2,
    "crash_count_last_month": 0,
    "power_cycles_per_day": 2.5,
    "fan_speed_rpm": 2500.0,
    "disk_read_errors": 1,
    "network_errors": 0,
    "last_maintenance_days_ago": 90
}

response = requests.post(
    'http://localhost:8000/api/equipment/add',
    json=equipment_data
)
```

## Alert Thresholds

The system automatically generates alerts based on:
- **High Temperature**: CPU > 80°C (Warning), > 85°C (Critical)
- **High Errors**: > 8 errors per week (Critical)
- **Critical Life**: < 60 days RUL (Warning), < 30 days (Critical)
- **High Risk**: Equipment classified as high failure risk
- **Overdue Maintenance**: > 180 days since last maintenance

## Model Retraining

Models automatically retrain with all accumulated data in the database:
1. Add new equipment data via CSV upload or API
2. Navigate to Model Training page
3. Click "Train Model" button
4. New model version created with timestamp
5. Performance metrics saved to database
6. View training history in API Documentation page

## Required Equipment Metrics

All equipment records must include:
- `equipment_id`: Unique identifier
- `equipment_type`: Desktop/Laptop/Server
- `age_days`: Age in days
- `cpu_temp_avg`: Average CPU temperature (°C)
- `cpu_usage_avg`: Average CPU usage (%)
- `memory_usage_avg`: Average memory usage (%)
- `disk_usage_percent`: Disk usage (%)
- `boot_time_seconds`: Boot time (seconds)
- `error_count_last_week`: Error count
- `crash_count_last_month`: Crash count
- `power_cycles_per_day`: Power cycles per day
- `fan_speed_rpm`: Fan speed (RPM)
- `disk_read_errors`: Disk read errors
- `network_errors`: Network errors
- `last_maintenance_days_ago`: Days since maintenance

## Environment Variables

- `DATABASE_URL`: PostgreSQL connection string (auto-configured by Replit)
- `PGHOST`, `PGPORT`, `PGUSER`, `PGPASSWORD`, `PGDATABASE`: Database credentials

## Recent Changes

### 2024-11-23: Advanced Features Implementation
- Added PostgreSQL database integration for persistent storage
- Created REST API server for real-time data ingestion
- Implemented Isolation Forest anomaly detection
- Built automated alert system with configurable thresholds
- Added SMTP email notification support
- Created comprehensive API documentation
- Implemented model retraining with version tracking
- Added model training history tracking

## Future Enhancements
- Machine learning model persistence (pickle/joblib)
- Advanced visualization dashboards
- Multi-user authentication and role-based access
- Integration with popular monitoring tools (Nagios, Zabbix)
- Mobile app for alert notifications
- Predictive maintenance scheduling optimization
