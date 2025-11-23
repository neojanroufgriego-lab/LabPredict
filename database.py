import os
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
import pandas as pd

# Get DATABASE_URL with graceful fallback
DATABASE_URL = os.getenv('DATABASE_URL')
DATABASE_AVAILABLE = False
Base = declarative_base()

if DATABASE_URL:
    try:
        engine = create_engine(DATABASE_URL)
        SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
        DATABASE_AVAILABLE = True
    except Exception as e:
        print(f"Database connection error: {e}")
        engine = None
        SessionLocal = None
else:
    engine = None
    SessionLocal = None

class Equipment(Base):
    __tablename__ = 'equipment'
    
    id = Column(Integer, primary_key=True, index=True)
    equipment_id = Column(String, unique=True, index=True)
    equipment_type = Column(String)
    age_days = Column(Integer)
    cpu_temp_avg = Column(Float)
    cpu_usage_avg = Column(Float)
    memory_usage_avg = Column(Float)
    disk_usage_percent = Column(Float)
    boot_time_seconds = Column(Float)
    error_count_last_week = Column(Integer)
    crash_count_last_month = Column(Integer)
    power_cycles_per_day = Column(Float)
    fan_speed_rpm = Column(Float)
    disk_read_errors = Column(Integer)
    network_errors = Column(Integer)
    last_maintenance_days_ago = Column(Integer)
    health_score = Column(Float)
    maintenance_urgency = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

class Prediction(Base):
    __tablename__ = 'predictions'
    
    id = Column(Integer, primary_key=True, index=True)
    equipment_id = Column(String, index=True)
    failure_risk = Column(String)
    remaining_useful_life_days = Column(Integer)
    model_version = Column(String)
    prediction_date = Column(DateTime, default=datetime.utcnow)
    confidence_score = Column(Float, nullable=True)

class ModelMetadata(Base):
    __tablename__ = 'model_metadata'
    
    id = Column(Integer, primary_key=True, index=True)
    model_type = Column(String)
    model_version = Column(String)
    accuracy = Column(Float, nullable=True)
    precision_score = Column(Float, nullable=True)
    recall_score = Column(Float, nullable=True)
    f1_score = Column(Float, nullable=True)
    rmse = Column(Float, nullable=True)
    r2_score = Column(Float, nullable=True)
    mae = Column(Float, nullable=True)
    training_samples = Column(Integer)
    trained_at = Column(DateTime, default=datetime.utcnow)
    notes = Column(Text, nullable=True)

class Alert(Base):
    __tablename__ = 'alerts'
    
    id = Column(Integer, primary_key=True, index=True)
    equipment_id = Column(String, index=True)
    alert_type = Column(String)
    severity = Column(String)
    message = Column(Text)
    is_resolved = Column(Boolean, default=False)
    email_sent = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    resolved_at = Column(DateTime, nullable=True)

class AnomalyDetection(Base):
    __tablename__ = 'anomaly_detections'
    
    id = Column(Integer, primary_key=True, index=True)
    equipment_id = Column(String, index=True)
    anomaly_score = Column(Float)
    is_anomaly = Column(Boolean)
    detected_at = Column(DateTime, default=datetime.utcnow)
    features = Column(Text)

def init_db():
    """Initialize database tables"""
    if not DATABASE_AVAILABLE:
        print("Database not configured. Features requiring database will be disabled.")
        return
    
    try:
        Base.metadata.create_all(bind=engine, checkfirst=True)
    except Exception as e:
        # Tables may already exist, that's okay
        print(f"Database initialization note: {e}")
        pass

def get_db():
    """Get database session"""
    db = SessionLocal()
    try:
        return db
    finally:
        pass

def save_equipment_data(df):
    """Save equipment data to database"""
    if not DATABASE_AVAILABLE:
        return False
    
    db = SessionLocal()
    try:
        for _, row in df.iterrows():
            existing = db.query(Equipment).filter(Equipment.equipment_id == row['equipment_id']).first()
            
            if existing:
                for column in df.columns:
                    if hasattr(existing, column):
                        setattr(existing, column, row[column])
                existing.updated_at = datetime.utcnow()
            else:
                equipment = Equipment(
                    equipment_id=row['equipment_id'],
                    equipment_type=row.get('equipment_type'),
                    age_days=int(row.get('age_days', 0)),
                    cpu_temp_avg=float(row.get('cpu_temp_avg', 0)),
                    cpu_usage_avg=float(row.get('cpu_usage_avg', 0)),
                    memory_usage_avg=float(row.get('memory_usage_avg', 0)),
                    disk_usage_percent=float(row.get('disk_usage_percent', 0)),
                    boot_time_seconds=float(row.get('boot_time_seconds', 0)),
                    error_count_last_week=int(row.get('error_count_last_week', 0)),
                    crash_count_last_month=int(row.get('crash_count_last_month', 0)),
                    power_cycles_per_day=float(row.get('power_cycles_per_day', 0)),
                    fan_speed_rpm=float(row.get('fan_speed_rpm', 0)),
                    disk_read_errors=int(row.get('disk_read_errors', 0)),
                    network_errors=int(row.get('network_errors', 0)),
                    last_maintenance_days_ago=int(row.get('last_maintenance_days_ago', 0)),
                    health_score=float(row.get('health_score', 0)),
                    maintenance_urgency=float(row.get('maintenance_urgency', 0))
                )
                db.add(equipment)
        
        db.commit()
        return True
    except Exception as e:
        db.rollback()
        raise e
    finally:
        db.close()

def load_equipment_data():
    """Load equipment data from database"""
    if not DATABASE_AVAILABLE:
        return None
    
    db = SessionLocal()
    try:
        equipment_list = db.query(Equipment).all()
        if not equipment_list:
            return None
        
        data = []
        for eq in equipment_list:
            data.append({
                'equipment_id': eq.equipment_id,
                'equipment_type': eq.equipment_type,
                'age_days': eq.age_days,
                'cpu_temp_avg': eq.cpu_temp_avg,
                'cpu_usage_avg': eq.cpu_usage_avg,
                'memory_usage_avg': eq.memory_usage_avg,
                'disk_usage_percent': eq.disk_usage_percent,
                'boot_time_seconds': eq.boot_time_seconds,
                'error_count_last_week': eq.error_count_last_week,
                'crash_count_last_month': eq.crash_count_last_month,
                'power_cycles_per_day': eq.power_cycles_per_day,
                'fan_speed_rpm': eq.fan_speed_rpm,
                'disk_read_errors': eq.disk_read_errors,
                'network_errors': eq.network_errors,
                'last_maintenance_days_ago': eq.last_maintenance_days_ago,
                'health_score': eq.health_score,
                'maintenance_urgency': eq.maintenance_urgency
            })
        
        return pd.DataFrame(data)
    finally:
        db.close()

def save_predictions(equipment_ids, failure_risks, remaining_lives, model_version):
    """Save predictions to database"""
    if not DATABASE_AVAILABLE:
        return False
    
    db = SessionLocal()
    try:
        for i, eq_id in enumerate(equipment_ids):
            prediction = Prediction(
                equipment_id=eq_id,
                failure_risk=failure_risks[i],
                remaining_useful_life_days=int(remaining_lives[i]),
                model_version=model_version
            )
            db.add(prediction)
        
        db.commit()
        return True
    except Exception as e:
        db.rollback()
        raise e
    finally:
        db.close()

def save_model_metadata(model_type, version, metrics, training_samples):
    """Save model training metadata"""
    if not DATABASE_AVAILABLE:
        return False
    
    db = SessionLocal()
    try:
        metadata = ModelMetadata(
            model_type=model_type,
            model_version=version,
            accuracy=metrics.get('accuracy'),
            precision_score=metrics.get('precision'),
            recall_score=metrics.get('recall'),
            f1_score=metrics.get('f1'),
            rmse=metrics.get('rmse'),
            r2_score=metrics.get('r2'),
            mae=metrics.get('mae'),
            training_samples=training_samples
        )
        db.add(metadata)
        db.commit()
        return True
    except Exception as e:
        db.rollback()
        raise e
    finally:
        db.close()

def get_model_history():
    """Get model training history"""
    if not DATABASE_AVAILABLE:
        return None
    
    db = SessionLocal()
    try:
        models = db.query(ModelMetadata).order_by(ModelMetadata.trained_at.desc()).all()
        data = []
        for m in models:
            data.append({
                'model_type': m.model_type,
                'version': m.model_version,
                'accuracy': m.accuracy,
                'precision': m.precision_score,
                'recall': m.recall_score,
                'f1': m.f1_score,
                'rmse': m.rmse,
                'r2': m.r2_score,
                'mae': m.mae,
                'samples': m.training_samples,
                'trained_at': m.trained_at
            })
        return pd.DataFrame(data) if data else None
    finally:
        db.close()

def create_alert(equipment_id, alert_type, severity, message):
    """Create a new alert"""
    if not DATABASE_AVAILABLE:
        return None
    
    db = SessionLocal()
    try:
        alert = Alert(
            equipment_id=equipment_id,
            alert_type=alert_type,
            severity=severity,
            message=message
        )
        db.add(alert)
        db.commit()
        return alert.id
    except Exception as e:
        db.rollback()
        raise e
    finally:
        db.close()

def get_active_alerts():
    """Get all active (unresolved) alerts"""
    if not DATABASE_AVAILABLE:
        return None
    
    db = SessionLocal()
    try:
        alerts = db.query(Alert).filter(Alert.is_resolved == False).order_by(Alert.created_at.desc()).all()
        data = []
        for a in alerts:
            data.append({
                'id': a.id,
                'equipment_id': a.equipment_id,
                'alert_type': a.alert_type,
                'severity': a.severity,
                'message': a.message,
                'email_sent': a.email_sent,
                'created_at': a.created_at
            })
        return pd.DataFrame(data) if data else None
    finally:
        db.close()

def resolve_alert(alert_id):
    """Mark an alert as resolved"""
    if not DATABASE_AVAILABLE:
        return False
    
    db = SessionLocal()
    try:
        alert = db.query(Alert).filter(Alert.id == alert_id).first()
        if alert:
            alert.is_resolved = True
            alert.resolved_at = datetime.utcnow()
            db.commit()
            return True
        return False
    except Exception as e:
        db.rollback()
        raise e
    finally:
        db.close()

def mark_alert_email_sent(alert_id):
    """Mark that email has been sent for an alert"""
    if not DATABASE_AVAILABLE:
        return False
    
    db = SessionLocal()
    try:
        alert = db.query(Alert).filter(Alert.id == alert_id).first()
        if alert:
            alert.email_sent = True
            db.commit()
            return True
        return False
    except Exception as e:
        db.rollback()
        raise e
    finally:
        db.close()

def save_anomaly_detection(equipment_id, anomaly_score, is_anomaly, features_json):
    """Save anomaly detection results"""
    if not DATABASE_AVAILABLE:
        return False
    
    db = SessionLocal()
    try:
        anomaly = AnomalyDetection(
            equipment_id=equipment_id,
            anomaly_score=float(anomaly_score),
            is_anomaly=bool(is_anomaly),
            features=features_json
        )
        db.add(anomaly)
        db.commit()
        return True
    except Exception as e:
        db.rollback()
        raise e
    finally:
        db.close()

def get_equipment_anomalies(days=7):
    """Get recent anomalies"""
    if not DATABASE_AVAILABLE:
        return None
    
    db = SessionLocal()
    try:
        from datetime import timedelta
        cutoff_date = datetime.utcnow() - timedelta(days=days)
        anomalies = db.query(AnomalyDetection).filter(
            AnomalyDetection.detected_at >= cutoff_date,
            AnomalyDetection.is_anomaly == True
        ).order_by(AnomalyDetection.detected_at.desc()).all()
        
        data = []
        for a in anomalies:
            data.append({
                'equipment_id': a.equipment_id,
                'anomaly_score': a.anomaly_score,
                'detected_at': a.detected_at
            })
        return pd.DataFrame(data) if data else None
    finally:
        db.close()
