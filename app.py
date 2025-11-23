import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_squared_error, r2_score
import json
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import seaborn as sns
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import io
import database as db
import model_storage

st.set_page_config(page_title="Computer Lab Predictive Maintenance", layout="wide", page_icon="🖥️")

# Initialize database
db.init_db()

def generate_sample_data(n_samples=200):
    """Generate realistic sample data for computer lab equipment"""
    np.random.seed(42)
    
    equipment_ids = [f"PC-{str(i).zfill(3)}" for i in range(1, n_samples + 1)]
    equipment_types = np.random.choice(['Desktop', 'Laptop', 'Server'], n_samples, p=[0.6, 0.3, 0.1])
    
    data = {
        'equipment_id': equipment_ids,
        'equipment_type': equipment_types,
        'age_days': np.random.randint(30, 1825, n_samples),
        'cpu_temp_avg': np.random.uniform(40, 85, n_samples),
        'cpu_usage_avg': np.random.uniform(20, 95, n_samples),
        'memory_usage_avg': np.random.uniform(30, 90, n_samples),
        'disk_usage_percent': np.random.uniform(40, 95, n_samples),
        'boot_time_seconds': np.random.uniform(15, 180, n_samples),
        'error_count_last_week': np.random.poisson(3, n_samples),
        'crash_count_last_month': np.random.poisson(1, n_samples),
        'power_cycles_per_day': np.random.uniform(0.5, 8, n_samples),
        'fan_speed_rpm': np.random.uniform(1500, 4500, n_samples),
        'disk_read_errors': np.random.poisson(2, n_samples),
        'network_errors': np.random.poisson(1, n_samples),
        'last_maintenance_days_ago': np.random.randint(0, 365, n_samples)
    }
    
    df = pd.DataFrame(data)
    
    # Calculate failure risk based on multiple factors
    risk_score = (
        (df['cpu_temp_avg'] - 40) / 45 * 0.2 +
        (df['age_days'] / 1825) * 0.15 +
        (df['error_count_last_week'] / 10) * 0.2 +
        (df['crash_count_last_month'] / 5) * 0.15 +
        (df['disk_usage_percent'] / 100) * 0.1 +
        (df['boot_time_seconds'] / 180) * 0.1 +
        (df['last_maintenance_days_ago'] / 365) * 0.1
    )
    
    df['failure_risk'] = pd.cut(risk_score, bins=[0, 0.33, 0.66, 1.0], labels=['Low', 'Medium', 'High'])
    
    # Calculate remaining useful life (days) - inversely related to risk factors
    base_life = 730
    df['remaining_useful_life_days'] = (
        base_life - 
        (df['age_days'] * 0.3) -
        (df['cpu_temp_avg'] - 40) * 5 -
        (df['error_count_last_week'] * 10) -
        (df['crash_count_last_month'] * 20) -
        (df['disk_read_errors'] * 8)
    ).clip(lower=10, upper=900).astype(int)
    
    return df

def preprocess_data(df):
    """Preprocess data for model training"""
    # Handle missing values
    df = df.fillna(df.median(numeric_only=True))
    
    # Create additional features
    df['health_score'] = (
        100 - 
        (df['cpu_temp_avg'] - 40) / 0.45 -
        (df['cpu_usage_avg'] / 10) -
        (df['error_count_last_week'] * 2) -
        (df['crash_count_last_month'] * 5)
    ).clip(0, 100)
    
    df['maintenance_urgency'] = (
        df['last_maintenance_days_ago'] / 30 +
        df['error_count_last_week'] / 2
    ).clip(0, 20)
    
    return df

def train_classification_model(df):
    """Train Random Forest Classification model for failure risk prediction"""
    feature_columns = [
        'age_days', 'cpu_temp_avg', 'cpu_usage_avg', 'memory_usage_avg',
        'disk_usage_percent', 'boot_time_seconds', 'error_count_last_week',
        'crash_count_last_month', 'power_cycles_per_day', 'fan_speed_rpm',
        'disk_read_errors', 'network_errors', 'last_maintenance_days_ago',
        'health_score', 'maintenance_urgency'
    ]
    
    X = df[feature_columns]
    y = df['failure_risk']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, average='weighted'),
        'recall': recall_score(y_test, y_pred, average='weighted'),
        'f1': f1_score(y_test, y_pred, average='weighted')
    }
    
    feature_importance = pd.DataFrame({
        'feature': feature_columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    return model, metrics, feature_importance, X_test, y_test, y_pred

def train_regression_model(df):
    """Train Random Forest Regression model for remaining useful life prediction"""
    feature_columns = [
        'age_days', 'cpu_temp_avg', 'cpu_usage_avg', 'memory_usage_avg',
        'disk_usage_percent', 'boot_time_seconds', 'error_count_last_week',
        'crash_count_last_month', 'power_cycles_per_day', 'fan_speed_rpm',
        'disk_read_errors', 'network_errors', 'last_maintenance_days_ago',
        'health_score', 'maintenance_urgency'
    ]
    
    X = df[feature_columns]
    y = df['remaining_useful_life_days']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    metrics = {
        'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
        'r2': r2_score(y_test, y_pred),
        'mae': np.mean(np.abs(y_test - y_pred))
    }
    
    feature_importance = pd.DataFrame({
        'feature': feature_columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    return model, metrics, feature_importance, X_test, y_test, y_pred

def train_anomaly_detection_model(df):
    """Train Isolation Forest model for anomaly detection"""
    feature_columns = [
        'age_days', 'cpu_temp_avg', 'cpu_usage_avg', 'memory_usage_avg',
        'disk_usage_percent', 'boot_time_seconds', 'error_count_last_week',
        'crash_count_last_month', 'power_cycles_per_day', 'fan_speed_rpm',
        'disk_read_errors', 'network_errors', 'last_maintenance_days_ago'
    ]
    
    X = df[feature_columns]
    
    # Train Isolation Forest
    model = IsolationForest(contamination=0.1, random_state=42, n_estimators=100)
    predictions = model.fit_predict(X)
    scores = model.score_samples(X)
    
    # -1 for anomalies, 1 for normal
    df['is_anomaly'] = predictions == -1
    df['anomaly_score'] = -scores  # Invert scores (higher = more anomalous)
    
    # Save anomalies to database (only if database is available)
    if db.DATABASE_AVAILABLE:
        for idx, row in df[df['is_anomaly']].iterrows():
            features_json = json.dumps({col: float(row[col]) for col in feature_columns})
            db.save_anomaly_detection(
                row['equipment_id'],
                row['anomaly_score'],
                True,
                features_json
            )
    
    return model, df

def generate_alerts(df):
    """Generate alerts based on equipment conditions"""
    if not db.DATABASE_AVAILABLE:
        return None  # Return None to indicate database not available
    
    alerts_created = []
    
    for idx, row in df.iterrows():
        equipment_id = row['equipment_id']
        
        # High temperature alert
        if row['cpu_temp_avg'] > 80:
            alert_id = db.create_alert(
                equipment_id,
                'high_temperature',
                'Critical' if row['cpu_temp_avg'] > 85 else 'Warning',
                f"CPU temperature is {row['cpu_temp_avg']:.1f}°C (threshold: 80°C)"
            )
            if alert_id:  # Only append if actually created
                alerts_created.append(alert_id)
        
        # High error count alert
        if row['error_count_last_week'] > 8:
            alert_id = db.create_alert(
                equipment_id,
                'high_errors',
                'Critical',
                f"Equipment has {row['error_count_last_week']} errors in the past week"
            )
            if alert_id:
                alerts_created.append(alert_id)
        
        # Critical remaining life alert
        if row['remaining_useful_life_days'] < 60:
            alert_id = db.create_alert(
                equipment_id,
                'critical_life',
                'Critical' if row['remaining_useful_life_days'] < 30 else 'Warning',
                f"Remaining useful life is only {row['remaining_useful_life_days']} days"
            )
            if alert_id:
                alerts_created.append(alert_id)
        
        # High failure risk alert
        if row['failure_risk'] == 'High':
            alert_id = db.create_alert(
                equipment_id,
                'high_risk',
                'Warning',
                f"Equipment classified as high failure risk"
            )
            if alert_id:
                alerts_created.append(alert_id)
        
        # Overdue maintenance alert
        if row['last_maintenance_days_ago'] > 180:
            alert_id = db.create_alert(
                equipment_id,
                'overdue_maintenance',
                'Warning',
                f"Last maintenance was {row['last_maintenance_days_ago']} days ago (>180 days)"
            )
            if alert_id:
                alerts_created.append(alert_id)
    
    return alerts_created

def send_email_alert(recipient, subject, body, smtp_config):
    """Send email alert using SMTP"""
    try:
        if not smtp_config.get('enabled'):
            return False, "Email notifications not enabled"
        
        msg = MIMEMultipart()
        msg['From'] = smtp_config['sender']
        msg['To'] = recipient
        msg['Subject'] = subject
        
        msg.attach(MIMEText(body, 'html'))
        
        server = smtplib.SMTP(smtp_config['server'], smtp_config['port'])
        server.starttls()
        server.login(smtp_config['username'], smtp_config['password'])
        server.send_message(msg)
        server.quit()
        
        return True, "Email sent successfully"
    except Exception as e:
        return False, f"Email error: {str(e)}"

def main():
    st.title("🖥️ Computer Laboratory Predictive Maintenance System")
    st.markdown("### AI-Powered Equipment Health Monitoring & Failure Prediction")
    
    # Show database status warning if not available
    if not db.DATABASE_AVAILABLE:
        st.warning("⚠️ **Database not configured.** Some features (persistence, alerts, API) will be disabled. To enable all features, configure a PostgreSQL database in the Replit database pane.")
    
    # Sidebar
    st.sidebar.title("📊 Navigation")
    page = st.sidebar.radio("Select Page", [
        "📁 Data Upload",
        "🤖 Model Training & Predictions",
        "📈 Dashboard & Analytics",
        "📋 Maintenance Schedule",
        "🔍 Anomaly Detection",
        "🚨 Alerts & Notifications",
        "🔌 API Documentation"
    ])
    
    # Initialize session state
    if 'data' not in st.session_state:
        # Try to load data from database
        st.session_state.data = db.load_equipment_data()
    if 'clf_model' not in st.session_state:
        st.session_state.clf_model = None
    if 'reg_model' not in st.session_state:
        st.session_state.reg_model = None
    if 'data_loaded_from_db' not in st.session_state:
        st.session_state.data_loaded_from_db = False
    
    # Page 1: Data Upload
    if page == "📁 Data Upload":
        st.header("Data Upload & Preparation")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Option 1: Upload Your Data")
            st.markdown("""
            Upload a CSV file with the following columns:
            - `equipment_id`: Unique identifier
            - `equipment_type`: Type of equipment
            - `age_days`: Age in days
            - `cpu_temp_avg`: Average CPU temperature (°C)
            - `cpu_usage_avg`: Average CPU usage (%)
            - `memory_usage_avg`: Average memory usage (%)
            - `disk_usage_percent`: Disk usage (%)
            - `boot_time_seconds`: Boot time (seconds)
            - `error_count_last_week`: Number of errors
            - `crash_count_last_month`: Number of crashes
            - `power_cycles_per_day`: Power cycles per day
            - `fan_speed_rpm`: Fan speed (RPM)
            - `disk_read_errors`: Disk read errors
            - `network_errors`: Network errors
            - `last_maintenance_days_ago`: Days since maintenance
            """)
            
            uploaded_file = st.file_uploader("Choose CSV file", type=['csv'])
            
            if uploaded_file is not None:
                try:
                    df = pd.read_csv(uploaded_file)
                    st.session_state.data = preprocess_data(df)
                    # Save to database
                    saved = db.save_equipment_data(st.session_state.data)
                    if saved:
                        st.success(f"✅ Data loaded and saved to database! {len(df)} records found.")
                    else:
                        st.warning(f"⚠️ Data loaded ({len(df)} records) but NOT saved to database (database not configured)")
                    st.dataframe(st.session_state.data.head(10))
                except Exception as e:
                    st.error(f"Error loading file: {str(e)}")
        
        with col2:
            st.subheader("Option 2: Generate Sample Data")
            st.markdown("Generate synthetic data for demonstration purposes.")
            
            n_samples = st.slider("Number of equipment records", 50, 500, 200)
            
            if st.button("🎲 Generate Sample Data", type="primary"):
                df = generate_sample_data(n_samples)
                st.session_state.data = preprocess_data(df)
                # Save to database
                saved = db.save_equipment_data(st.session_state.data)
                if saved:
                    st.success(f"✅ Sample data generated and saved to database! {len(df)} records created.")
                else:
                    st.warning(f"⚠️ Sample data generated ({len(df)} records) but NOT saved to database (database not configured)")
                st.dataframe(st.session_state.data.head(10))
        
        if st.session_state.data is not None:
            st.subheader("📊 Data Summary")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Equipment", len(st.session_state.data))
            with col2:
                st.metric("Features", len(st.session_state.data.columns))
            with col3:
                avg_age = st.session_state.data['age_days'].mean()
                st.metric("Avg Age (days)", f"{avg_age:.0f}")
            with col4:
                avg_temp = st.session_state.data['cpu_temp_avg'].mean()
                st.metric("Avg CPU Temp (°C)", f"{avg_temp:.1f}")
    
    # Page 2: Model Training & Predictions
    elif page == "🤖 Model Training & Predictions":
        st.header("Machine Learning Models")
        
        if st.session_state.data is None:
            st.warning("⚠️ Please upload or generate data first!")
            return
        
        tab1, tab2 = st.tabs(["🎯 Classification Model", "📉 Regression Model"])
        
        with tab1:
            st.subheader("Random Forest Classification - Failure Risk Prediction")
            st.markdown("Predicts equipment failure risk as **Low**, **Medium**, or **High**")
            
            if st.button("🚀 Train Classification Model", type="primary"):
                with st.spinner("Training model..."):
                    clf_model, clf_metrics, clf_importance, X_test, y_test, y_pred = train_classification_model(st.session_state.data)
                    st.session_state.clf_model = clf_model
                    st.session_state.clf_metrics = clf_metrics
                    st.session_state.clf_importance = clf_importance
                    st.session_state.clf_predictions = y_pred
                    st.session_state.clf_y_test = y_test
                    
                    # Save model metadata to database
                    model_version = f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                    db.save_model_metadata('classification', model_version, clf_metrics, len(st.session_state.data))
                    
                    # Save model to disk
                    model_storage.save_model(clf_model, 'classification', model_version)
                    
                    # Clean up old models (keep last 5)
                    model_storage.delete_old_models('classification', keep=5)
                    
                    st.session_state.clf_model_version = model_version
                
                st.success(f"✅ Model trained and saved! Version: {model_version}")
            
            if st.session_state.clf_model is not None:
                st.subheader("📊 Model Performance Metrics")
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Accuracy", f"{st.session_state.clf_metrics['accuracy']:.2%}")
                with col2:
                    st.metric("Precision", f"{st.session_state.clf_metrics['precision']:.2%}")
                with col3:
                    st.metric("Recall", f"{st.session_state.clf_metrics['recall']:.2%}")
                with col4:
                    st.metric("F1 Score", f"{st.session_state.clf_metrics['f1']:.2%}")
                
                st.subheader("🔍 Feature Importance - Top 10 Predictors")
                fig = px.bar(
                    st.session_state.clf_importance.head(10),
                    x='importance',
                    y='feature',
                    orientation='h',
                    title='Which factors most predict equipment failure?',
                    color='importance',
                    color_continuous_scale='Reds'
                )
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
        
        with tab2:
            st.subheader("Random Forest Regression - Remaining Useful Life Prediction")
            st.markdown("Predicts remaining useful life of equipment in **days**")
            
            if st.button("🚀 Train Regression Model", type="primary"):
                with st.spinner("Training model..."):
                    reg_model, reg_metrics, reg_importance, X_test, y_test, y_pred = train_regression_model(st.session_state.data)
                    st.session_state.reg_model = reg_model
                    st.session_state.reg_metrics = reg_metrics
                    st.session_state.reg_importance = reg_importance
                    st.session_state.reg_predictions = y_pred
                    st.session_state.reg_y_test = y_test
                    
                    # Save model metadata to database
                    model_version = f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                    db.save_model_metadata('regression', model_version, reg_metrics, len(st.session_state.data))
                    
                    # Save model to disk
                    model_storage.save_model(reg_model, 'regression', model_version)
                    
                    # Clean up old models (keep last 5)
                    model_storage.delete_old_models('regression', keep=5)
                    
                    st.session_state.reg_model_version = model_version
                
                st.success(f"✅ Model trained and saved! Version: {model_version}")
            
            if st.session_state.reg_model is not None:
                st.subheader("📊 Model Performance Metrics")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("RMSE", f"{st.session_state.reg_metrics['rmse']:.2f} days")
                with col2:
                    st.metric("R² Score", f"{st.session_state.reg_metrics['r2']:.3f}")
                with col3:
                    st.metric("MAE", f"{st.session_state.reg_metrics['mae']:.2f} days")
                
                st.subheader("🔍 Feature Importance - Top 10 Predictors")
                fig = px.bar(
                    st.session_state.reg_importance.head(10),
                    x='importance',
                    y='feature',
                    orientation='h',
                    title='Which factors most impact remaining useful life?',
                    color='importance',
                    color_continuous_scale='Blues'
                )
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
                
                st.subheader("📈 Actual vs Predicted Remaining Life")
                fig = px.scatter(
                    x=st.session_state.reg_y_test,
                    y=st.session_state.reg_predictions,
                    labels={'x': 'Actual (days)', 'y': 'Predicted (days)'},
                    title='Model Prediction Accuracy'
                )
                fig.add_trace(go.Scatter(
                    x=[st.session_state.reg_y_test.min(), st.session_state.reg_y_test.max()],
                    y=[st.session_state.reg_y_test.min(), st.session_state.reg_y_test.max()],
                    mode='lines',
                    name='Perfect Prediction',
                    line=dict(dash='dash', color='red')
                ))
                st.plotly_chart(fig, use_container_width=True)
    
    # Page 3: Dashboard & Analytics
    elif page == "📈 Dashboard & Analytics":
        st.header("Equipment Health Dashboard")
        
        if st.session_state.data is None:
            st.warning("⚠️ Please upload or generate data first!")
            return
        
        df = st.session_state.data
        
        # Key metrics
        st.subheader("🎯 Key Metrics Overview")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            high_risk = len(df[df['failure_risk'] == 'High'])
            st.metric("High Risk Equipment", high_risk, delta=f"{high_risk/len(df)*100:.1f}%")
        
        with col2:
            critical_life = len(df[df['remaining_useful_life_days'] < 90])
            st.metric("Critical (<90 days)", critical_life, delta=f"{critical_life/len(df)*100:.1f}%")
        
        with col3:
            avg_health = df['health_score'].mean()
            st.metric("Avg Health Score", f"{avg_health:.1f}/100")
        
        with col4:
            needs_maintenance = len(df[df['last_maintenance_days_ago'] > 180])
            st.metric("Overdue Maintenance", needs_maintenance)
        
        # Risk distribution
        st.subheader("⚠️ Failure Risk Distribution")
        col1, col2 = st.columns(2)
        
        with col1:
            risk_counts = df['failure_risk'].value_counts()
            fig = px.pie(
                values=risk_counts.values,
                names=risk_counts.index,
                title='Equipment by Risk Level',
                color=risk_counts.index,
                color_discrete_map={'Low': 'green', 'Medium': 'orange', 'High': 'red'}
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.histogram(
                df,
                x='remaining_useful_life_days',
                nbins=30,
                title='Remaining Useful Life Distribution',
                color_discrete_sequence=['#636EFA']
            )
            fig.add_vline(x=90, line_dash="dash", line_color="red", annotation_text="Critical Threshold")
            st.plotly_chart(fig, use_container_width=True)
        
        # Equipment health trends
        st.subheader("📊 Equipment Health Metrics")
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.scatter(
                df,
                x='age_days',
                y='cpu_temp_avg',
                color='failure_risk',
                size='error_count_last_week',
                title='Age vs Temperature by Risk Level',
                color_discrete_map={'Low': 'green', 'Medium': 'orange', 'High': 'red'},
                hover_data=['equipment_id']
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.box(
                df,
                x='equipment_type',
                y='health_score',
                color='failure_risk',
                title='Health Score by Equipment Type',
                color_discrete_map={'Low': 'green', 'Medium': 'orange', 'High': 'red'}
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Top critical equipment
        st.subheader("🚨 Top 10 Critical Equipment Requiring Immediate Attention")
        critical_equipment = df.nlargest(10, 'maintenance_urgency')[
            ['equipment_id', 'equipment_type', 'failure_risk', 'remaining_useful_life_days',
             'cpu_temp_avg', 'error_count_last_week', 'last_maintenance_days_ago', 'health_score']
        ].copy()
        
        # Style the dataframe
        def highlight_risk(row):
            if row['failure_risk'] == 'High':
                return ['background-color: #ffcccc'] * len(row)
            elif row['failure_risk'] == 'Medium':
                return ['background-color: #fff4cc'] * len(row)
            else:
                return ['background-color: #ccffcc'] * len(row)
        
        st.dataframe(
            critical_equipment.style.apply(highlight_risk, axis=1),
            use_container_width=True,
            hide_index=True
        )
        
        # Correlation heatmap
        st.subheader("🔥 Feature Correlation Heatmap")
        numeric_cols = [
            'age_days', 'cpu_temp_avg', 'cpu_usage_avg', 'memory_usage_avg',
            'error_count_last_week', 'crash_count_last_month', 'health_score'
        ]
        corr_matrix = df[numeric_cols].corr()
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=ax)
        st.pyplot(fig)
    
    # Page 4: Maintenance Schedule
    elif page == "📋 Maintenance Schedule":
        st.header("Maintenance Schedule & Recommendations")
        
        if st.session_state.data is None:
            st.warning("⚠️ Please upload or generate data first!")
            return
        
        df = st.session_state.data.copy()
        
        # Priority scoring
        df['priority_score'] = (
            df['maintenance_urgency'] * 0.4 +
            df['failure_risk'].map({'Low': 1, 'Medium': 5, 'High': 10}) * 0.3 +
            (365 - df['remaining_useful_life_days']) / 365 * 10 * 0.3
        )
        
        df['priority_level'] = pd.cut(
            df['priority_score'],
            bins=[0, 3, 6, 100],
            labels=['Normal', 'Priority', 'Critical']
        )
        
        # Maintenance recommendations
        def get_recommendation(row):
            recommendations = []
            if row['cpu_temp_avg'] > 75:
                recommendations.append("Check cooling system")
            if row['error_count_last_week'] > 5:
                recommendations.append("Investigate system errors")
            if row['disk_usage_percent'] > 85:
                recommendations.append("Free up disk space")
            if row['boot_time_seconds'] > 120:
                recommendations.append("Optimize startup programs")
            if row['last_maintenance_days_ago'] > 180:
                recommendations.append("Schedule routine maintenance")
            if row['crash_count_last_month'] > 2:
                recommendations.append("Check for hardware/software issues")
            
            return "; ".join(recommendations) if recommendations else "No immediate action required"
        
        df['recommendations'] = df.apply(get_recommendation, axis=1)
        
        # Estimated maintenance date
        today = datetime.now()
        df['suggested_maintenance_date'] = df.apply(
            lambda row: (today + timedelta(days=max(1, min(row['remaining_useful_life_days'] // 2, 30)))).strftime('%Y-%m-%d')
            if row['priority_level'] != 'Critical'
            else today.strftime('%Y-%m-%d'),
            axis=1
        )
        
        # Filter options
        st.subheader("🔍 Filter Options")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            priority_filter = st.multiselect(
                "Priority Level",
                options=['Critical', 'Priority', 'Normal'],
                default=['Critical', 'Priority']
            )
        
        with col2:
            risk_filter = st.multiselect(
                "Failure Risk",
                options=['High', 'Medium', 'Low'],
                default=['High', 'Medium']
            )
        
        with col3:
            equipment_filter = st.multiselect(
                "Equipment Type",
                options=df['equipment_type'].unique(),
                default=df['equipment_type'].unique()
            )
        
        # Apply filters
        filtered_df = df[
            (df['priority_level'].isin(priority_filter)) &
            (df['failure_risk'].isin(risk_filter)) &
            (df['equipment_type'].isin(equipment_filter))
        ].sort_values('priority_score', ascending=False)
        
        # Display maintenance schedule
        st.subheader(f"📅 Maintenance Schedule ({len(filtered_df)} items)")
        
        schedule_df = filtered_df[[
            'equipment_id', 'equipment_type', 'priority_level', 'failure_risk',
            'remaining_useful_life_days', 'suggested_maintenance_date',
            'recommendations', 'health_score'
        ]].copy()
        
        schedule_df.columns = [
            'Equipment ID', 'Type', 'Priority', 'Risk Level',
            'RUL (days)', 'Suggested Date', 'Recommendations', 'Health Score'
        ]
        
        # Color coding
        def color_priority(row):
            colors = []
            for val in row:
                if row['Priority'] == 'Critical':
                    colors.append('background-color: #ff4444; color: white')
                elif row['Priority'] == 'Priority':
                    colors.append('background-color: #ffaa44; color: black')
                else:
                    colors.append('background-color: #44ff44; color: black')
            return colors
        
        st.dataframe(
            schedule_df.style.apply(color_priority, axis=1),
            use_container_width=True,
            hide_index=True,
            height=400
        )
        
        # Summary statistics
        st.subheader("📊 Maintenance Summary")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Critical Priority", len(filtered_df[filtered_df['priority_level'] == 'Critical']))
        with col2:
            st.metric("High Priority", len(filtered_df[filtered_df['priority_level'] == 'Priority']))
        with col3:
            st.metric("Normal Priority", len(filtered_df[filtered_df['priority_level'] == 'Normal']))
        with col4:
            avg_rul = filtered_df['remaining_useful_life_days'].mean()
            st.metric("Avg RUL", f"{avg_rul:.0f} days")
        
        # Download button
        st.subheader("💾 Export Maintenance Schedule")
        
        csv = schedule_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Schedule as CSV",
            data=csv,
            file_name=f"maintenance_schedule_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            type="primary"
        )
        
        # Maintenance timeline
        st.subheader("📅 Maintenance Timeline")
        timeline_df = filtered_df.groupby('suggested_maintenance_date').size().reset_index(name='count')
        timeline_df['suggested_maintenance_date'] = pd.to_datetime(timeline_df['suggested_maintenance_date'])
        
        fig = px.bar(
            timeline_df,
            x='suggested_maintenance_date',
            y='count',
            title='Scheduled Maintenance by Date',
            labels={'suggested_maintenance_date': 'Date', 'count': 'Number of Equipment'},
            color='count',
            color_continuous_scale='Reds'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Page 5: Anomaly Detection
    elif page == "🔍 Anomaly Detection":
        st.header("Anomaly Detection System")
        st.markdown("Detect unusual equipment behavior using Isolation Forest algorithm")
        
        if st.session_state.data is None:
            st.warning("⚠️ Please upload or generate data first!")
            return
        
        if st.button("🔬 Run Anomaly Detection", type="primary"):
            with st.spinner("Detecting anomalies..."):
                anomaly_model, anomaly_df = train_anomaly_detection_model(st.session_state.data.copy())
                st.session_state.anomaly_model = anomaly_model
                st.session_state.anomaly_df = anomaly_df
                
                # Save anomaly model to disk
                model_version = f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                model_storage.save_model(anomaly_model, 'anomaly', model_version)
                model_storage.delete_old_models('anomaly', keep=5)
                
                # Show appropriate message based on database availability
                anomaly_count = anomaly_df['is_anomaly'].sum()
                if db.DATABASE_AVAILABLE:
                    st.success(f"✅ Anomaly detection completed! Model saved to disk. {anomaly_count} anomalies detected and saved to database.")
                else:
                    st.warning(f"⚠️ Anomaly detection completed! Model saved to disk. {anomaly_count} anomalies detected but NOT saved to database (database not configured).")
        
        if 'anomaly_df' in st.session_state and st.session_state.anomaly_df is not None:
            anomaly_df = st.session_state.anomaly_df
            
            # Summary metrics
            st.subheader("📊 Anomaly Detection Summary")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                total_anomalies = anomaly_df['is_anomaly'].sum()
                st.metric("Anomalies Detected", total_anomalies)
            with col2:
                anomaly_rate = (total_anomalies / len(anomaly_df)) * 100
                st.metric("Anomaly Rate", f"{anomaly_rate:.1f}%")
            with col3:
                avg_score = anomaly_df[anomaly_df['is_anomaly']]['anomaly_score'].mean()
                st.metric("Avg Anomaly Score", f"{avg_score:.3f}")
            with col4:
                max_score = anomaly_df['anomaly_score'].max()
                st.metric("Max Anomaly Score", f"{max_score:.3f}")
            
            # Anomaly visualization
            st.subheader("🎯 Anomaly Distribution")
            col1, col2 = st.columns(2)
            
            with col1:
                fig = px.histogram(
                    anomaly_df,
                    x='anomaly_score',
                    color='is_anomaly',
                    nbins=50,
                    title='Anomaly Score Distribution',
                    labels={'anomaly_score': 'Anomaly Score', 'is_anomaly': 'Is Anomaly'},
                    color_discrete_map={True: 'red', False: 'green'}
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                fig = px.scatter(
                    anomaly_df,
                    x='cpu_temp_avg',
                    y='error_count_last_week',
                    color='is_anomaly',
                    size='anomaly_score',
                    title='Anomalies by Temperature & Errors',
                    hover_data=['equipment_id'],
                    color_discrete_map={True: 'red', False: 'green'}
                )
                st.plotly_chart(fig, use_container_width=True)
            
            # Anomalous equipment table
            st.subheader("🚨 Detected Anomalies")
            anomalous_equipment = anomaly_df[anomaly_df['is_anomaly']][
                ['equipment_id', 'equipment_type', 'anomaly_score', 'cpu_temp_avg',
                 'error_count_last_week', 'crash_count_last_month', 'health_score']
            ].sort_values('anomaly_score', ascending=False)
            
            if len(anomalous_equipment) > 0:
                st.dataframe(
                    anomalous_equipment.style.background_gradient(subset=['anomaly_score'], cmap='Reds'),
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.info("✅ No anomalies detected in the current dataset!")
    
    # Page 6: Alerts & Notifications
    elif page == "🚨 Alerts & Notifications":
        st.header("Alert Management & Email Notifications")
        
        if st.session_state.data is None:
            st.warning("⚠️ Please upload or generate data first!")
            return
        
        tab1, tab2 = st.tabs(["📋 Active Alerts", "📧 Email Configuration"])
        
        with tab1:
            st.subheader("Generate Alerts from Current Data")
            
            if st.button("🔔 Generate Alerts", type="primary"):
                with st.spinner("Analyzing equipment and generating alerts..."):
                    alerts_created = generate_alerts(st.session_state.data)
                
                if alerts_created is None:
                    st.warning("⚠️ Alerts cannot be generated (database not configured). Configure PostgreSQL to enable alert persistence.")
                elif len(alerts_created) > 0:
                    st.success(f"✅ Generated {len(alerts_created)} alerts and saved to database!")
                else:
                    st.info("✅ No critical conditions detected. All equipment operating normally!")
            
            # Display active alerts
            st.subheader("🚨 Active Alerts")
            active_alerts = db.get_active_alerts()
            
            if active_alerts is not None and len(active_alerts) > 0:
                col1, col2, col3 = st.columns(3)
                with col1:
                    critical_count = len(active_alerts[active_alerts['severity'] == 'Critical'])
                    st.metric("Critical Alerts", critical_count)
                with col2:
                    warning_count = len(active_alerts[active_alerts['severity'] == 'Warning'])
                    st.metric("Warning Alerts", warning_count)
                with col3:
                    st.metric("Total Active", len(active_alerts))
                
                # Alert table with color coding
                st.dataframe(
                    active_alerts,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "severity": st.column_config.TextColumn(
                            "Severity",
                            help="Alert severity level"
                        ),
                        "created_at": st.column_config.DatetimeColumn(
                            "Created At",
                            format="YYYY-MM-DD HH:mm"
                        )
                    }
                )
                
                # Resolve alerts
                st.subheader("✅ Resolve Alerts")
                alert_id_to_resolve = st.number_input("Enter Alert ID to resolve", min_value=1, step=1)
                if st.button("Mark as Resolved"):
                    if db.resolve_alert(alert_id_to_resolve):
                        st.success(f"✅ Alert {alert_id_to_resolve} marked as resolved!")
                        st.rerun()
                    else:
                        st.error("❌ Alert not found or already resolved")
            else:
                st.info("✅ No active alerts. All equipment operating normally!")
        
        with tab2:
            st.subheader("📧 Email Notification Configuration")
            st.markdown("Configure SMTP settings for automated email alerts")
            
            # Email configuration form
            with st.form("email_config"):
                st.markdown("#### SMTP Server Configuration")
                
                col1, col2 = st.columns(2)
                with col1:
                    smtp_server = st.text_input("SMTP Server", value="smtp.gmail.com")
                    smtp_port = st.number_input("SMTP Port", value=587, step=1)
                with col2:
                    sender_email = st.text_input("Sender Email", value="")
                    smtp_username = st.text_input("SMTP Username", value="")
                
                smtp_password = st.text_input("SMTP Password", type="password", value="")
                recipient_email = st.text_input("Alert Recipient Email", value="")
                
                email_enabled = st.checkbox("Enable Email Notifications")
                
                submitted = st.form_submit_button("Save Configuration")
                
                if submitted:
                    if 'email_config' not in st.session_state:
                        st.session_state.email_config = {}
                    
                    st.session_state.email_config = {
                        'enabled': email_enabled,
                        'server': smtp_server,
                        'port': smtp_port,
                        'sender': sender_email,
                        'username': smtp_username,
                        'password': smtp_password,
                        'recipient': recipient_email
                    }
                    st.success("✅ Email configuration saved!")
            
            # Test email
            st.subheader("📨 Test Email Notification")
            if st.button("Send Test Email"):
                if 'email_config' in st.session_state and st.session_state.email_config.get('enabled'):
                    subject = "Test Alert - Computer Lab Maintenance System"
                    body = """
                    <html>
                    <body>
                        <h2>Test Alert</h2>
                        <p>This is a test email from the Computer Lab Predictive Maintenance System.</p>
                        <p>If you receive this email, your email configuration is working correctly!</p>
                        <p><strong>System Status:</strong> Operational</p>
                    </body>
                    </html>
                    """
                    
                    success, message = send_email_alert(
                        st.session_state.email_config['recipient'],
                        subject,
                        body,
                        st.session_state.email_config
                    )
                    
                    if success:
                        st.success("✅ Test email sent successfully!")
                    else:
                        st.error(f"❌ {message}")
                else:
                    st.warning("⚠️ Please configure and enable email notifications first!")
    
    # Page 7: API Documentation
    elif page == "🔌 API Documentation":
        st.header("REST API for Real-time Data Ingestion")
        st.markdown("Use these API endpoints to integrate with your lab monitoring systems")
        
        # API Server Info
        st.subheader("📡 API Server")
        st.info("To start the API server, run: `python api_server.py` (default port: 8000)")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("API Port", "8000")
        with col2:
            st.metric("Base URL", "http://localhost:8000")
        
        # Endpoint documentation
        st.subheader("📚 API Endpoints")
        
        # Health check
        with st.expander("GET /health - Health Check"):
            st.markdown("**Description:** Check if the API server is running")
            st.code("""
curl -X GET http://localhost:8000/health
            """, language="bash")
            st.markdown("**Response:**")
            st.json({
                "status": "healthy",
                "timestamp": "2024-01-01T12:00:00"
            })
        
        # Add equipment
        with st.expander("POST /api/equipment/add - Add Single Equipment"):
            st.markdown("**Description:** Add or update a single equipment record")
            st.code("""
curl -X POST http://localhost:8000/api/equipment/add \\
  -H "Content-Type: application/json" \\
  -d '{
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
  }'
            """, language="bash")
        
        # Batch add
        with st.expander("POST /api/equipment/batch - Batch Add Equipment"):
            st.markdown("**Description:** Add or update multiple equipment records at once")
            st.code("""
curl -X POST http://localhost:8000/api/equipment/batch \\
  -H "Content-Type: application/json" \\
  -d '{
    "equipment": [
      {
        "equipment_id": "PC-001",
        "equipment_type": "Desktop",
        "age_days": 365,
        ...
      },
      {
        "equipment_id": "PC-002",
        ...
      }
    ]
  }'
            """, language="bash")
        
        # List equipment
        with st.expander("GET /api/equipment/list - List All Equipment"):
            st.markdown("**Description:** Get list of all equipment in the database")
            st.code("""
curl -X GET http://localhost:8000/api/equipment/list
            """, language="bash")
        
        # Get specific equipment
        with st.expander("GET /api/equipment/{equipment_id} - Get Equipment by ID"):
            st.markdown("**Description:** Get details of a specific equipment")
            st.code("""
curl -X GET http://localhost:8000/api/equipment/PC-001
            """, language="bash")
        
        # Python example
        st.subheader("🐍 Python Integration Example")
        st.code("""
import requests
import json

# Add equipment data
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

if response.status_code == 200:
    print("Equipment added successfully!")
    print(response.json())
else:
    print(f"Error: {response.status_code}")
    print(response.text)
        """, language="python")
        
        # Model retraining info
        st.subheader("🔄 Model Retraining")
        st.markdown("""
        To retrain models with new data:
        1. Use the API to add new equipment data
        2. Go to **Model Training & Predictions** page
        3. Click **Train Classification Model** or **Train Regression Model**
        4. The model will be retrained with all accumulated data from the database
        5. New model version will be saved with timestamp
        """)
        
        # View model history
        st.subheader("📜 Model Training History")
        model_history = db.get_model_history()
        
        if model_history is not None and len(model_history) > 0:
            st.dataframe(
                model_history,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "trained_at": st.column_config.DatetimeColumn(
                        "Trained At",
                        format="YYYY-MM-DD HH:mm"
                    )
                }
            )
        else:
            st.info("No model training history available yet. Train a model to see its history here!")

if __name__ == "__main__":
    main()
