"""
Real-Time Fraud Detection Pipeline
Implements Section IV: Methodology - Real-Time Processing Pipeline
Optimizes for latency: Data Processing Time, Model Inference Time, Prediction Processing Time
"""

import numpy as np
import time
from datetime import datetime
import logging
from typing import Dict, Tuple, Optional, List
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, roc_auc_score, roc_curve)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FraudClassifier:
    """
    Wrapper around classification models (Random Forest, XGBoost)
    as described in Section IV.C: Classifier Model Integration
    """
    
    def __init__(self, model_type='xgboost'):
        """
        Initialize the classifier
        
        Args:
            model_type: 'random_forest' or 'xgboost'
        """
        self.model_type = model_type
        self.model = None
        self.feature_names = None
        self.is_trained = False
        
    def build_random_forest(self, n_estimators=100, max_depth=15, random_state=42):
        """Build Random Forest classifier"""
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1,
            class_weight='balanced'
        )
        logger.info("Random Forest classifier built")
        
    def build_xgboost(self, n_estimators=100, max_depth=7, 
                     learning_rate=0.1, random_state=42):
        """Build XGBoost classifier - superior for fraud detection"""
        self.model = xgb.XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=random_state,
            n_jobs=-1,
            scale_pos_weight=1,  # Adjust for class imbalance
            eval_metric='logloss'
        )
        logger.info("XGBoost classifier built")
    
    def build(self):
        """Build the classifier based on model_type"""
        if self.model_type == 'random_forest':
            self.build_random_forest()
        elif self.model_type == 'xgboost':
            self.build_xgboost()
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def train(self, X_train, y_train):
        """
        Train the classifier
        
        Args:
            X_train: Training features
            y_train: Training labels
        """
        if self.model is None:
            self.build()
        
        start_time = time.time()
        self.model.fit(X_train, y_train)
        training_time = time.time() - start_time
        
        self.is_trained = True
        logger.info(f"{self.model_type} trained in {training_time:.2f} seconds")
    
    def predict(self, X):
        """Make predictions"""
        if not self.is_trained:
            raise ValueError("Model not trained yet")
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Get probability predictions"""
        if not self.is_trained:
            raise ValueError("Model not trained yet")
        return self.model.predict_proba(X)
    
    def get_feature_importance(self, top_n=10):
        """Get feature importance scores"""
        if not hasattr(self.model, 'feature_importances_'):
            raise ValueError("Model does not have feature_importances_")
        
        importances = self.model.feature_importances_
        indices = np.argsort(importances)[-top_n:][::-1]
        
        return {
            'indices': indices,
            'importances': importances[indices]
        }


class RealTimeDetectionPipeline:
    """
    Real-time fraud detection pipeline with latency optimization
    Section IV.C: Real-Time Processing Pipeline
    
    Components:
    1. Data Ingestion
    2. Model Inference
    3. Fraud Prediction
    4. Logging and Alerts
    """
    
    def __init__(self, classifier: FraudClassifier, preprocessor, 
                 hybrid_model=None, vae_anomaly_threshold=0.05):
        self.classifier = classifier
        self.preprocessor = preprocessor
        self.hybrid_model = hybrid_model
        self.vae_anomaly_threshold = vae_anomaly_threshold
        self.prediction_logs = []
        
    def process_single_transaction(self, transaction_data: Dict,
                                  pii_columns: List[str] = None,
                                  return_timing=True) -> Dict:
        """
        Process a single transaction in real-time
        
        Measures latency components:
        - Data Processing Time (DPT): data ingestion and preprocessing
        - Model Inference Time (MIT): classifier inference
        - Prediction Processing Time (PPT): output formatting and logging
        
        Args:
            transaction_data: Dictionary with transaction features
            pii_columns: PII columns to anonymize
            return_timing: Whether to return timing information
            
        Returns:
            Dictionary with fraud prediction and risk score
        """
        total_start = time.time()
        
        # Step 1: Data Processing Time (DPT)
        dpt_start = time.time()
        
        # Convert to DataFrame
        import pandas as pd
        df = pd.DataFrame([transaction_data])
        
        # Anonymize PII
        if pii_columns:
            df = self.preprocessor.anonymize_pii(df, pii_columns)
        
        # Preprocess features - prefer the focused pipeline when available
        if self.preprocessor.is_fitted:
            # let preprocessor apply encoding/normalization using previously
            # stored column lists; it will also set feature_names
            df_processed = self.preprocessor.preprocess(
                df,
                pii_columns=pii_columns,
                fit=False
            )
            # align to the training feature order and add missing cols as zero
            expected = getattr(self.preprocessor, 'feature_names', None)
            if expected is not None:
                for col in expected:
                    if col not in df_processed.columns:
                        df_processed[col] = 0
                df_processed = df_processed.reindex(columns=expected, fill_value=0)
        else:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if numeric_cols:
                df_processed = df.copy()
                for col in numeric_cols:
                    if col in df_processed.columns:
                        col_min = df_processed[col].min()
                        col_max = df_processed[col].max()
                        if col_max > col_min:
                            df_processed[col] = (df_processed[col] - col_min) / (col_max - col_min)
                        else:
                            df_processed[col] = 0
            else:
                df_processed = df
        
        X = df_processed.values
        dpt_time = time.time() - dpt_start
        
        # Step 2: Anomaly Detection (Optional VAE)
        anomaly_score = None
        if self.hybrid_model:
            try:
                anomaly_score, _ = self.hybrid_model.detect_anomalies(
                    X, self.vae_anomaly_threshold
                )
                anomaly_score = float(anomaly_score[0])
            except:
                anomaly_score = None
        
        # Step 3: Model Inference Time (MIT)
        mit_start = time.time()
        
        # Get fraud probability
        fraud_proba = self.classifier.predict_proba(X)
        fraud_probability = float(fraud_proba[0][1])
        
        # Classification
        fraud_prediction = 1 if fraud_probability >= 0.5 else 0
        
        mit_time = time.time() - mit_start
        
        # Step 4: Prediction Processing Time (PPT)
        ppt_start = time.time()
        
        risk_level = self._calculate_risk_level(fraud_probability, anomaly_score)
        
        # Create result
        result = {
            'timestamp': datetime.now().isoformat(),
            'fraud_prediction': fraud_prediction,
            'fraud_probability': fraud_probability,
            'risk_level': risk_level,
            'anomaly_score': anomaly_score,
            'confidence': max(fraud_probability, 1 - fraud_probability),
        }
        
        ppt_time = time.time() - ppt_start
        
        # Calculate total latency
        total_latency = time.time() - total_start
        
        if return_timing:
            result['latency_ms'] = {
                'dpt': dpt_time * 1000,  # Data Processing Time
                'mit': mit_time * 1000,  # Model Inference Time
                'ppt': ppt_time * 1000,  # Prediction Processing Time
                'total': total_latency * 1000
            }
        
        # Log prediction
        self.prediction_logs.append(result)
        
        return result
    
    def process_batch_transactions(self, transactions_list: List[Dict],
                                  pii_columns: List[str] = None,
                                  batch_size: int = 32) -> List[Dict]:
        """
        Process batch of transactions
        
        Args:
            transactions_list: List of transaction dictionaries
            pii_columns: PII columns to anonymize
            batch_size: Batch size for processing
            
        Returns:
            List of prediction results
        """
        results = []
        total_start = time.time()
        
        for i, transaction in enumerate(transactions_list):
            result = self.process_single_transaction(
                transaction, pii_columns, return_timing=False
            )
            results.append(result)
        
        total_time = time.time() - total_start
        avg_latency = (total_time / len(transactions_list)) * 1000
        
        logger.info(f"Processed {len(transactions_list)} transactions in {total_time:.2f}s")
        logger.info(f"Average latency: {avg_latency:.2f}ms per transaction")
        
        # Add batch statistics
        stats = {
            'total_transactions': len(transactions_list),
            'fraud_count': sum(1 for r in results if r['fraud_prediction'] == 1),
            'avg_fraud_probability': np.mean([r['fraud_probability'] for r in results]),
            'total_processing_time_sec': total_time,
            'avg_latency_ms': avg_latency
        }
        
        return results, stats
    
    def _calculate_risk_level(self, fraud_probability: float, 
                             anomaly_score: Optional[float] = None) -> str:
        """
        Calculate risk level based on fraud probability and anomaly score
        
        Returns: 'low', 'medium', 'high'
        """
        risk = fraud_probability
        
        if anomaly_score is not None:
            risk = 0.7 * fraud_probability + 0.3 * anomaly_score
        
        if risk >= 0.7:
            return 'high'
        elif risk >= 0.4:
            return 'medium'
        else:
            return 'low'
    
    def get_alerts(self, risk_threshold=0.7) -> List[Dict]:
        """Get high-risk transactions that need investigation"""
        alerts = [
            log for log in self.prediction_logs
            if log['fraud_probability'] >= risk_threshold
        ]
        return alerts
    
    def get_pipeline_statistics(self) -> Dict:
        """Get overall pipeline statistics"""
        if not self.prediction_logs:
            return {}
        
        fraud_count = sum(1 for log in self.prediction_logs if log['fraud_prediction'] == 1)
        fraud_probs = [log['fraud_probability'] for log in self.prediction_logs]
        
        stats = {
            'total_predictions': len(self.prediction_logs),
            'fraud_detected': fraud_count,
            'fraud_rate': fraud_count / len(self.prediction_logs),
            'avg_fraud_probability': np.mean(fraud_probs),
            'median_fraud_probability': np.median(fraud_probs),
            'std_fraud_probability': np.std(fraud_probs),
            'max_fraud_probability': np.max(fraud_probs),
            'min_fraud_probability': np.min(fraud_probs),
        }
        
        return stats


class PerformanceMetrics:
    """
    Calculate evaluation metrics from Section VI: Results
    Metrics: Accuracy, Precision, Recall, F1-Score, AUC
    """
    
    @staticmethod
    def calculate_metrics(y_true, y_pred, y_prob=None) -> Dict:
        """
        Calculate all evaluation metrics
        
        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            y_prob: Predicted probabilities (for AUC)
            
        Returns:
            Dictionary of metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0),
        }
        
        if y_prob is not None:
            try:
                metrics['auc'] = roc_auc_score(y_true, y_prob[:, 1])
                fpr, tpr, _ = roc_curve(y_true, y_prob[:, 1])
                metrics['fpr'] = fpr
                metrics['tpr'] = tpr
            except ValueError:
                # occurs when y_true contains only a single class
                metrics['auc'] = float('nan')
                metrics['fpr'] = None
                metrics['tpr'] = None
        
        return metrics
    
    @staticmethod
    def format_metrics_table(metrics: Dict) -> str:
        """Format metrics as table (similar to Table 2 in paper)"""
        table = []
        table.append("=" * 50)
        table.append("Model Performance Comparison")
        table.append("=" * 50)
        for key, value in metrics.items():
            if key not in ['fpr', 'tpr']:
                if isinstance(value, float):
                    table.append(f"{key.upper():20} {value:.4f}")
                else:
                    table.append(f"{key.upper():20} {value}")
        table.append("=" * 50)
        return "\n".join(table)
