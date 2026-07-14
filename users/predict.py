"""
Fraud Detection Prediction Module
Integrates GAN, VAE, and Hybrid models for real-time fraud detection
Based on: Generative AI in Real-Time E-Commerce Fraud Detection: A Comparative and Ethical Analysis
"""

import os
import numpy as np
import pandas as pd
import pickle
import logging
from datetime import datetime
from typing import Dict, Tuple, Optional, List

from .generative_models import HybridGANVAE, ModelEnsemble, FraudGAN, FraudVAE
from .data_preprocessing import DataPreprocessor, DataAugmentation, TransactionDataBuilder
from .real_time_pipeline import FraudClassifier, RealTimeDetectionPipeline, PerformanceMetrics
from .ethical_analysis import EthicalAudit

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FraudDetectionSystem:
    """
    Main fraud detection system combining all components
    Implements the paper's methodology end-to-end
    """
    
    def __init__(self, model_save_path='./fraud_models/'):
        self.model_save_path = model_save_path
        
        # Initialize components
        self.preprocessor = DataPreprocessor()
        self.augmentor = DataAugmentation(self.preprocessor)
        self.classifier = None
        self.pipeline = None
        self.hybrid_model = None
        self.ensemble = None
        self.ethical_audit = EthicalAudit()
        
        self.is_trained = False
        logger.info("Fraud Detection System initialized")
    
    def prepare_training_data(self, X: np.ndarray, y: np.ndarray,
                             pii_columns: Optional[List[str]] = None,
                             categorical_cols: Optional[List[str]] = None,
                             numeric_cols: Optional[List[str]] = None,
                             balance_ratio: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare data for training
        - Preprocessing
        - Anonymization
        - Balancing with synthetic data
        """
        logger.info("Preparing training data...")
        
        # Convert to DataFrame if needed
        if isinstance(X, np.ndarray):
            df = pd.DataFrame(X)
        else:
            df = X.copy()
        
        # Preprocess
        df_processed = self.preprocessor.preprocess(
            df,
            pii_columns=pii_columns,
            categorical_cols=categorical_cols,
            numeric_cols=numeric_cols,
            fit=True
        )
        
        X_processed = df_processed.values
        
        # Balance dataset
        X_balanced, y_balanced = self.augmentor.balance_dataset(
            X_processed, y, ratio=balance_ratio
        )
        
        logger.info(f"Training data prepared: {X_balanced.shape}")
        
        return X_balanced, y_balanced
    
    def train_models(self, X_train: np.ndarray, y_train: np.ndarray,
                    classifier_type: str = 'xgboost',
                    epochs_gan: int = 50,
                    epochs_vae: int = 50):
        """
        Train all models: GAN, VAE, Hybrid, and Classifier
        """
        logger.info("Starting model training...")
        
        # Extract fraud data for generative models
        X_fraud = X_train[y_train == 1]
        
        # Train Hybrid GAN-VAE
        logger.info("Training Hybrid GAN-VAE model...")
        self.hybrid_model = HybridGANVAE(latent_dim_gan=100, latent_dim_vae=20, 
                                        feature_dim=X_train.shape[1])
        self.hybrid_model.build()
        self.hybrid_model.train(X_fraud, epochs_gan=epochs_gan, epochs_vae=epochs_vae)
        
        # Generate synthetic fraud data
        logger.info("Generating synthetic fraud data...")
        synthetic_fraud = self.hybrid_model.get_synthetic_fraud_data(
            num_samples=len(X_fraud)
        )
        
        # Augment training data
        X_augmented, y_augmented = self.augmentor.add_synthetic_fraud_data(
            X_train, y_train, synthetic_fraud
        )
        
        # Train classifier
        logger.info(f"Training {classifier_type} classifier...")
        self.classifier = FraudClassifier(model_type=classifier_type)
        self.classifier.build()
        self.classifier.train(X_augmented, y_augmented)
        
        # Set classifier in hybrid model
        self.hybrid_model.set_classifier(self.classifier.model)
        
        # Create real-time pipeline
        self.pipeline = RealTimeDetectionPipeline(
            classifier=self.classifier,
            preprocessor=self.preprocessor,
            hybrid_model=self.hybrid_model,
            vae_anomaly_threshold=0.05
        )
        
        self.is_trained = True
        logger.info("All models trained successfully")
    
    def predict_transaction(self, transaction_data: Dict,
                          pii_columns: Optional[List[str]] = None,
                          return_timing: bool = True) -> Dict:
        """
        Predict if a single transaction is fraudulent
        
        Args:
            transaction_data: Dictionary with transaction features
            pii_columns: PII columns to anonymize
            return_timing: Whether to return latency information
            
        Returns:
            Prediction result with fraud probability and risk level
        """
        if not self.is_trained or self.pipeline is None:
            raise ValueError("Model not trained. Call train_models() first.")
        
        result = self.pipeline.process_single_transaction(
            transaction_data, pii_columns, return_timing
        )
        
        return result
    
    def predict_batch(self, transactions_list: List[Dict],
                     pii_columns: Optional[List[str]] = None) -> Tuple[List[Dict], Dict]:
        """
        Predict fraud for batch of transactions
        """
        if not self.is_trained or self.pipeline is None:
            raise ValueError("Model not trained. Call train_models() first.")
        
        results, stats = self.pipeline.process_batch_transactions(
            transactions_list, pii_columns
        )
        
        return results, stats
    
    def get_high_risk_alerts(self, threshold: float = 0.7) -> List[Dict]:
        """Get transactions flagged as high-risk"""
        if self.pipeline is None:
            return []
        return self.pipeline.get_alerts(threshold)
    
    def evaluate_model(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """
        Evaluate model performance
        Calculates metrics from Section VI of the paper
        """
        if not self.is_trained or self.classifier is None:
            raise ValueError("Model not trained yet")
        
        y_pred = self.classifier.predict(X_test)
        y_prob = self.classifier.predict_proba(X_test)
        
        metrics = PerformanceMetrics.calculate_metrics(y_test, y_pred, y_prob)
        
        logger.info("Model Performance Metrics:")
        logger.info(PerformanceMetrics.format_metrics_table(metrics))
        
        return metrics
    
    def perform_ethical_audit(self, X_test: np.ndarray, y_test: np.ndarray,
                            demographic_data: Dict[str, np.ndarray],
                            raw_data: Optional[pd.DataFrame] = None) -> Dict:
        """
        Perform comprehensive ethical audit
        Implements Section VII: Ethical Considerations
        """
        if not self.is_trained or self.classifier is None:
            raise ValueError("Model not trained yet")
        
        y_pred = self.classifier.predict(X_test)
        
        audit_report = self.ethical_audit.audit_model(
            y_test, y_pred, demographic_data, raw_data
        )
        
        self.ethical_audit.print_full_report()
        
        return audit_report
    
    def save_models(self):
        """Save trained models to disk"""
        os.makedirs(self.model_save_path, exist_ok=True)
        
        if self.hybrid_model:
            self.hybrid_model.gan.generator.save(f"{self.model_save_path}gan_generator.h5")
            self.hybrid_model.vae.vae.save(f"{self.model_save_path}vae.h5")
        
        if self.classifier and self.classifier.model:
            with open(f"{self.model_save_path}classifier.pkl", 'wb') as f:
                pickle.dump(self.classifier.model, f)
        
        logger.info(f"Models saved to {self.model_save_path}")
    
    def load_models(self):
        """Load trained models from disk"""
        import tensorflow as tf
        
        try:
            self.hybrid_model = HybridGANVAE()
            self.hybrid_model.build()
            self.hybrid_model.gan.generator = tf.keras.models.load_model(
                f"{self.model_save_path}gan_generator.h5"
            )
            self.hybrid_model.vae.vae = tf.keras.models.load_model(
                f"{self.model_save_path}vae.h5"
            )
            
            with open(f"{self.model_save_path}classifier.pkl", 'rb') as f:
                self.classifier = FraudClassifier()
                self.classifier.model = pickle.load(f)
                self.classifier.is_trained = True
            
            self.is_trained = True
            logger.info("Models loaded successfully")
        except Exception as e:
            logger.error(f"Error loading models: {e}")


# Global fraud detection system instance
_fraud_detection_system = None


def get_fraud_detection_system() -> FraudDetectionSystem:
    """Get or create global fraud detection system"""
    global _fraud_detection_system
    if _fraud_detection_system is None:
        _fraud_detection_system = FraudDetectionSystem()
    return _fraud_detection_system


def perform_fraud_prediction(transaction_data: Dict,
                           pii_columns: Optional[List[str]] = None,
                           use_latest_model: bool = True) -> Dict:
    """
    Main function for fraud prediction
    Can be called from Django views
    
    Args:
        transaction_data: Dictionary with transaction features
        pii_columns: Columns containing PII
        use_latest_model: Whether to use the latest trained model
        
    Returns:
        Prediction result
    """
    system = get_fraud_detection_system()
    
    if not system.is_trained:
        # Load pre-trained models or return error
        try:
            system.load_models()
        except:
            return {
                'error': 'Model not trained or loaded',
                'fraud_prediction': None,
                'fraud_probability': None,
                'risk_level': 'unknown'
            }
    
    try:
        result = system.predict_transaction(transaction_data, pii_columns)
        return result
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return {
            'error': str(e),
            'fraud_prediction': None,
            'fraud_probability': None,
            'risk_level': 'unknown'
        }
