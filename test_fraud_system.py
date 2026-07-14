"""
Test & Validation Script for Fraud Detection System
Validates all major components
"""

import sys
import logging
import numpy as np
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def test_imports():
    """Test that all modules can be imported"""
    print("\n[TEST 1] Testing module imports...")
    try:
        from users.generative_models import FraudGAN, FraudVAE, HybridGANVAE
        from users.data_preprocessing import DataPreprocessor, DataAugmentation, TransactionDataBuilder
        from users.real_time_pipeline import FraudClassifier, RealTimeDetectionPipeline, PerformanceMetrics
        from users.ethical_analysis import BiasDetector, PrivacyProtector, FairnessAnalyzer, EthicalAudit
        from users.predict import FraudDetectionSystem, perform_fraud_prediction
        print("[OK] All modules imported successfully")
        return True
    except Exception as e:
        print(f"[ERROR] Import error: {e}")
        return False


def test_data_preprocessing():
    """Test data preprocessing pipeline"""
    print("\n[TEST 2] Testing data preprocessing...")
    try:
        from users.data_preprocessing import DataPreprocessor, TransactionDataBuilder
        import pandas as pd
        
        # Create sample data
        df = TransactionDataBuilder.create_sample_transactions(n_samples=100)
        print(f"  - Created sample transactions: {df.shape}")
        
        # Test preprocessing with a categorical column (payment method)
        preprocessor = DataPreprocessor()
        df['payment_method_type'] = np.random.choice([1,2,3], size=len(df))
        numeric_cols = [col for col in df.columns if col not in ('is_fraud','payment_method_type')]
        X_processed = preprocessor.preprocess(
            df.drop('is_fraud', axis=1),
            categorical_cols=['payment_method_type'],
            numeric_cols=numeric_cols,
            fit=True
        )
        
        # should have expanded columns for the dummy variables
        assert 'payment_method_type_1' in X_processed.columns
        assert 'payment_method_type_2' in X_processed.columns
        
        assert X_processed.shape[0] == df.shape[0]
        assert X_processed.values.min() >= 0 and X_processed.values.max() <= 1
        
        print(f"  [OK] Preprocessing with categorical feature successful: {X_processed.shape}")
        return True
    except Exception as e:
        print(f"  [ERROR] Preprocessing error: {e}")
        return False


def test_gan_vae_models():
    """Test GAN and VAE model building and training"""
    print("\n[TEST 3] Testing GAN and VAE models...")
    try:
        from users.generative_models import FraudGAN, FraudVAE, HybridGANVAE
        
        # Test data
        X_fraud = np.random.rand(100, 21)
        
        # Test GAN
        print("  Testing GAN...")
        gan = FraudGAN(latent_dim=50, feature_dim=21)
        gan.build()
        gan.train(X_fraud, epochs=2, verbose=0)  # Minimal training for testing
        synthetic = gan.generate_synthetic_fraud_data(10)
        assert synthetic.shape == (10, 21)
        print("    [OK] GAN works")
        
        # Test VAE
        print("  Testing VAE...")
        vae = FraudVAE(latent_dim=10, feature_dim=21)
        vae.build()
        vae.train(X_fraud, epochs=2, verbose=0)
        anomaly_scores, predictions = vae.detect_anomalies(X_fraud[:10])
        assert len(anomaly_scores) == 10
        print("    [OK] VAE works")
        
        # Test Hybrid
        print("  Testing Hybrid GAN-VAE...")
        hybrid = HybridGANVAE(latent_dim_gan=50, latent_dim_vae=10, feature_dim=21)
        hybrid.build()
        print("    [OK] Hybrid model builds successfully")
        
        return True
    except Exception as e:
        print(f"  [ERROR] Model error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_classifier():
    """Test classifier training and prediction"""
    print("\n[TEST 4] Testing classifier...")
    try:
        from users.real_time_pipeline import FraudClassifier
        
        # Test data
        X_train = np.random.rand(100, 21)
        y_train = np.random.randint(0, 2, 100)
        X_test = np.random.rand(20, 21)
        
        # Test XGBoost
        print("  Testing XGBoost classifier...")
        clf = FraudClassifier(model_type='xgboost')
        clf.build()
        clf.train(X_train, y_train)
        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)
        
        assert len(y_pred) == len(X_test)
        assert y_prob.shape == (len(X_test), 2)
        print("    [OK] XGBoost works")
        
        # Test Random Forest
        print("  Testing Random Forest classifier...")
        clf_rf = FraudClassifier(model_type='random_forest')
        clf_rf.build()
        clf_rf.train(X_train, y_train)
        y_pred_rf = clf_rf.predict(X_test)
        assert len(y_pred_rf) == len(X_test)
        print("    [OK] Random Forest works")
        
        return True
    except Exception as e:
        print(f"  [ERROR] Classifier error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_real_time_pipeline():
    """Test real-time detection pipeline"""
    print("\n[TEST 5] Testing real-time detection pipeline...")
    try:
        from users.real_time_pipeline import FraudClassifier, RealTimeDetectionPipeline
        from users.data_preprocessing import DataPreprocessor
        
        # Setup: build a small dataframe and fit preprocessor so column names
        # (including one-hot payment_method_type) are recorded.
        import pandas as pd
        df = pd.DataFrame(np.random.rand(50, 20), columns=[f'feature_{i}' for i in range(20)])
        df['payment_method_type'] = np.random.choice([1,2,3], size=50)
        y = np.random.randint(0, 2, 50)
        
        preprocessor = DataPreprocessor()
        # fit on entire dataset
        df_processed = preprocessor.preprocess(
            df,
            categorical_cols=['payment_method_type'],
            numeric_cols=[col for col in df.columns if col != 'payment_method_type'],
            fit=True
        )
        X_processed = df_processed.values
        
        # Train classifier using processed features
        clf = FraudClassifier(model_type='xgboost')
        clf.build()
        clf.train(X_processed, y)
        
        # Create pipeline with fitted preprocessor
        pipeline = RealTimeDetectionPipeline(clf, preprocessor)
        
        # Test single transaction
        transaction = {f'feature_{i}': np.random.rand() for i in range(21)}
        result = pipeline.process_single_transaction(transaction, return_timing=True)
        
        assert 'fraud_prediction' in result
        assert 'fraud_probability' in result
        assert 'risk_level' in result
        assert 'latency_ms' in result
        
        print(f"  [OK] Single transaction processed: {result['fraud_probability']:.4f}")
        
        # Test batch processing
        transactions = [transaction.copy() for _ in range(10)]
        results, stats = pipeline.process_batch_transactions(transactions)
        
        assert len(results) == len(transactions)
        assert stats['total_transactions'] == 10
        
        print(f"  [OK] Batch processed: {stats['total_transactions']} tx, {stats['avg_latency_ms']:.2f}ms avg latency")
        
        # ensure categorical feature encoding works in pipeline
        tx1 = transaction.copy()
        tx2 = transaction.copy()
        tx1['payment_method_type'] = 1
        tx2['payment_method_type'] = 2
        res1 = pipeline.process_single_transaction(tx1)
        res2 = pipeline.process_single_transaction(tx2)
        # probabilities may or may not differ but pipeline should accept both
        assert 'fraud_probability' in res1 and 'fraud_probability' in res2
        print("  [OK] Categorical payment method handled and predictions generated")
        
        return True
    except Exception as e:
        print(f"  [ERROR] Pipeline error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_bias_detection():
    """Test bias detection and fairness analysis"""
    print("\n[TEST 6] Testing bias detection...")
    try:
        from users.ethical_analysis import BiasDetector
        
        # Test data
        y_true = np.random.randint(0, 2, 100)
        y_pred = np.random.randint(0, 2, 100)
        regions = np.random.choice(['A', 'B', 'C'], 100)
        
        # Test bias analysis
        bias_detector = BiasDetector()
        bias_analysis = bias_detector.analyze_bias_by_demographic(
            y_true, y_pred, regions, 'region'
        )
        
        assert 'A' in bias_analysis or 'B' in bias_analysis or 'C' in bias_analysis
        
        # Test fairness metrics
        eod = bias_detector.calculate_equalized_odds_difference(bias_analysis)
        di = bias_detector.calculate_disparate_impact(bias_analysis)
        
        assert isinstance(eod, float)
        assert isinstance(di, dict)
        
        print(f"  [OK] Bias analysis complete: EOD={eod:.2f}%, Groups={len(bias_analysis)}")
        
        return True
    except Exception as e:
        print(f"  [ERROR] Bias detection error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_privacy_protection():
    """Test privacy protection features"""
    print("\n[TEST 7] Testing privacy protection...")
    try:
        from users.ethical_analysis import PrivacyProtector
        import pandas as pd
        
        # Create test data with PII
        df = pd.DataFrame({
            'customer_id': [1, 2, 3, 4, 5],
            'email': ['a@test.com', 'b@test.com', 'c@test.com', 'd@test.com', 'e@test.com'],
            'amount': [100, 200, 150, 300, 250]
        })
        
        privacy = PrivacyProtector()
        
        # Test anonymization
        anonymized_df = privacy.anonymize_sensitive_columns(
            df, ['customer_id', 'email']
        )
        
        assert anonymized_df['customer_id'].iloc[0] != 1
        assert 'customer_id_ID' in str(anonymized_df['customer_id'].iloc[0])
        
        # Test PII exposure check
        pii_report = privacy.check_pii_exposure(df)
        
        print(f"  [OK] Privacy protection working: Anonymized {len(privacy.anonymization_log)} columns")
        
        return True
    except Exception as e:
        print(f"  [ERROR] Privacy protection error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_fraud_detection_system():
    """Test complete FraudDetectionSystem"""
    print("\n[TEST 8] Testing complete fraud detection system...")
    try:
        from users.predict import FraudDetectionSystem
        from users.data_preprocessing import TransactionDataBuilder
        
        # Create small dataset
        df = TransactionDataBuilder.create_sample_transactions(n_samples=200)
        X = df.drop('is_fraud', axis=1).values
        y = df['is_fraud'].values
        
        # Build system
        system = FraudDetectionSystem()
        
        # Small training to validate setup (include payment method as categorical)
        df['payment_method_type'] = np.random.choice([1,2,3], size=len(df))
        numeric_cols = [col for col in df.columns if col not in ('is_fraud','payment_method_type')]
        X_prep = system.preprocessor.preprocess(
            df.drop('is_fraud', axis=1),
            categorical_cols=['payment_method_type'],
            numeric_cols=numeric_cols,
            fit=True
        ).values
        
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X_prep, y, test_size=0.2, random_state=42
        )
        
        # Quick training
        system.train_models(X_train, y_train, classifier_type='xgboost', 
                           epochs_gan=1, epochs_vae=1)
        
        # Test prediction -- use the same feature names that the preprocessor
        # learned during training so the single transaction can be encoded
        sample_tx = {}
        for fname in system.preprocessor.feature_names:
            # choose a reasonable dummy value
            if 'payment_method_type' in fname:
                # pick one of the categorical values expected by builder
                sample_tx['payment_method_type'] = np.random.randint(0, 4)
            else:
                sample_tx[fname] = float(np.random.rand())
        result = system.predict_transaction(sample_tx)
        
        assert 'fraud_prediction' in result
        assert result['fraud_probability'] is not None
        
        # Test evaluation
        metrics = system.evaluate_model(X_test, y_test)
        assert 'accuracy' in metrics
        
        print(f"  [OK] Complete system works: Accuracy={metrics['accuracy']:.4f}, AUC={metrics.get('auc', 0):.4f}")
        
        return True
    except Exception as e:
        print(f"  [ERROR] System error: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_all_tests():
    """Run all tests"""
    print("\n" + "="*70)
    print("FRAUD DETECTION SYSTEM - VALIDATION TEST SUITE")
    print("="*70)
    
    tests = [
        test_imports,
        test_data_preprocessing,
        test_gan_vae_models,
        test_classifier,
        test_real_time_pipeline,
        test_bias_detection,
        test_privacy_protection,
        test_fraud_detection_system,
    ]
    
    results = []
    for test in tests:
        try:
            result = test()
            results.append(result)
        except Exception as e:
            logger.error(f"Test {test.__name__} failed with error: {e}")
            results.append(False)
    
    # Summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    
    passed = sum(results)
    total = len(results)
    
    print(f"\nTests Passed: {passed}/{total}")
    
    for i, (test, result) in enumerate(zip(tests, results)):
        status = "[PASS]" if result else "[FAIL]"
        print(f"  {i+1}. {test.__name__}: {status}")
    
    if passed == total:
        print("\n[SUCCESS] All tests passed! System is ready for use.\n")
        return True
    else:
        print(f"\n[ERROR] {total - passed} test(s) failed. Please review errors above.\n")
        return False


if __name__ == '__main__':
    success = run_all_tests()
    sys.exit(0 if success else 1)
