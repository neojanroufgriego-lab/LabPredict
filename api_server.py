"""
REST API Server for Real-time Equipment Data Ingestion
Run separately with: python api_server.py
"""
from flask import Flask, request, jsonify
import pandas as pd
import database as db
from datetime import datetime
import os

app = Flask(__name__)

# Initialize database
db.init_db()

# Middleware to check database availability
def check_database():
    """Check if database is available"""
    if not db.DATABASE_AVAILABLE:
        return jsonify({
            'error': 'Database not configured',
            'message': 'PostgreSQL database is required for data persistence. Please configure DATABASE_URL.'
        }), 503
    return None

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.utcnow().isoformat()
    }), 200

@app.route('/api/equipment/add', methods=['POST'])
def add_equipment():
    """
    Add or update a single equipment record
    Expected JSON format:
    {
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
    """
    # Check database availability
    db_check = check_database()
    if db_check:
        return db_check
    
    try:
        data = request.get_json()
        
        if not data or 'equipment_id' not in data:
            return jsonify({'error': 'equipment_id is required'}), 400
        
        # Create dataframe with single row
        df = pd.DataFrame([data])
        
        # Preprocess the data (add health_score and maintenance_urgency)
        df['health_score'] = (
            100 - 
            (df['cpu_temp_avg'] - 40) / 0.45 -
            (df['cpu_usage_avg'] / 10) -
            (df.get('error_count_last_week', 0) * 2) -
            (df.get('crash_count_last_month', 0) * 5)
        ).clip(0, 100)
        
        df['maintenance_urgency'] = (
            df.get('last_maintenance_days_ago', 0) / 30 +
            df.get('error_count_last_week', 0) / 2
        ).clip(0, 20)
        
        # Save to database
        db.save_equipment_data(df)
        
        return jsonify({
            'status': 'success',
            'message': f'Equipment {data["equipment_id"]} added/updated successfully',
            'timestamp': datetime.utcnow().isoformat()
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/equipment/batch', methods=['POST'])
def add_equipment_batch():
    """
    Add or update multiple equipment records at once
    Expected JSON format:
    {
        "equipment": [
            {equipment_data_1},
            {equipment_data_2},
            ...
        ]
    }
    """
    # Check database availability
    db_check = check_database()
    if db_check:
        return db_check
    
    try:
        data = request.get_json()
        
        if not data or 'equipment' not in data:
            return jsonify({'error': 'equipment array is required'}), 400
        
        equipment_list = data['equipment']
        
        if not isinstance(equipment_list, list) or len(equipment_list) == 0:
            return jsonify({'error': 'equipment must be a non-empty array'}), 400
        
        # Create dataframe
        df = pd.DataFrame(equipment_list)
        
        # Preprocess the data
        df['health_score'] = (
            100 - 
            (df['cpu_temp_avg'] - 40) / 0.45 -
            (df['cpu_usage_avg'] / 10) -
            (df.get('error_count_last_week', 0) * 2) -
            (df.get('crash_count_last_month', 0) * 5)
        ).clip(0, 100)
        
        df['maintenance_urgency'] = (
            df.get('last_maintenance_days_ago', 0) / 30 +
            df.get('error_count_last_week', 0) / 2
        ).clip(0, 20)
        
        # Save to database
        db.save_equipment_data(df)
        
        return jsonify({
            'status': 'success',
            'message': f'{len(equipment_list)} equipment records added/updated successfully',
            'count': len(equipment_list),
            'timestamp': datetime.utcnow().isoformat()
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/equipment/list', methods=['GET'])
def list_equipment():
    """Get list of all equipment in database"""
    # Check database availability
    db_check = check_database()
    if db_check:
        return db_check
    
    try:
        df = db.load_equipment_data()
        
        if df is None:
            return jsonify({
                'status': 'success',
                'equipment': [],
                'count': 0
            }), 200
        
        # Convert to list of dictionaries
        equipment_list = df.to_dict('records')
        
        return jsonify({
            'status': 'success',
            'equipment': equipment_list,
            'count': len(equipment_list),
            'timestamp': datetime.utcnow().isoformat()
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/equipment/<equipment_id>', methods=['GET'])
def get_equipment(equipment_id):
    """Get specific equipment by ID"""
    # Check database availability
    db_check = check_database()
    if db_check:
        return db_check
    
    try:
        df = db.load_equipment_data()
        
        if df is None:
            return jsonify({'error': 'No equipment data found'}), 404
        
        equipment = df[df['equipment_id'] == equipment_id]
        
        if equipment.empty:
            return jsonify({'error': f'Equipment {equipment_id} not found'}), 404
        
        return jsonify({
            'status': 'success',
            'equipment': equipment.to_dict('records')[0],
            'timestamp': datetime.utcnow().isoformat()
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    port = int(os.getenv('API_PORT', 8000))
    app.run(host='0.0.0.0', port=port, debug=True)
