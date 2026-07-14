"""
Data Preprocessing and Augmentation for Fraud Detection
Handles data cleaning, anonymization, and synthetic data generation
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import hashlib
import logging
from typing import Tuple, Dict, List, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    Handles data cleaning, normalization, and transformation
    Implements privacy protection through anonymization
    """
    
    def __init__(self):
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.label_encoders = {}
        self.feature_names = None
        self.is_fitted = False
        
    def anonymize_pii(self, data: pd.DataFrame, pii_columns: List[str]) -> pd.DataFrame:
        """
        Anonymize Personally Identifiable Information
        
        Privacy Protection: Hashing PII and replacing with hashed values
        Complies with GDPR and data protection regulations
        
        Args:
            data: Input dataframe
            pii_columns: Columns containing PII (customer IDs, IP addresses, emails)
            
        Returns:
            Dataframe with anonymized PII
        """
        anonymized_data = data.copy()
        
        for col in pii_columns:
            if col in anonymized_data.columns:
                anonymized_data[col] = anonymized_data[col].apply(
                    lambda x: hashlib.sha256(str(x).encode()).hexdigest()[:16]
                    if pd.notna(x) else 'NULL'
                )
                logger.info(f"Anonymized column: {col}")
        
        return anonymized_data
    
    def clean_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Clean data by handling missing values and inconsistencies
        
        Args:
            data: Input dataframe
            
        Returns:
            Cleaned dataframe
        """
        cleaned_data = data.copy()
        
        # Log missing values
        missing_counts = cleaned_data.isnull().sum()
        if missing_counts.any():
            logger.info(f"Missing values:\n{missing_counts[missing_counts > 0]}")
        
        # Fill numeric missing values with median
        numeric_cols = cleaned_data.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if cleaned_data[col].isnull().any():
                cleaned_data[col].fillna(cleaned_data[col].median(), inplace=True)
        
        # Fill categorical missing values with mode
        categorical_cols = cleaned_data.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if cleaned_data[col].isnull().any():
                cleaned_data[col].fillna(cleaned_data[col].mode()[0], inplace=True)
        
        # Remove duplicates
        initial_rows = len(cleaned_data)
        cleaned_data.drop_duplicates(inplace=True)
        removed_rows = initial_rows - len(cleaned_data)
        if removed_rows > 0:
            logger.info(f"Removed {removed_rows} duplicate rows")
        
        return cleaned_data
    
    def encode_categorical_features(self, data: pd.DataFrame, 
                                   categorical_cols: List[str],
                                   fit=True) -> pd.DataFrame:
        """
        Encode categorical variables.

        Uses one‑hot encoding by default so that the classifier does not treat
        discrete categories as ordinal values (important for fields such as
        ``payment_method_type``).  When ``fit`` is ``True`` the set of generated
        dummy columns is remembered and applied consistently on subsequent
        transform calls.
        
        Args:
            data: Input dataframe
            categorical_cols: List of categorical column names
            fit: Whether to learn encodings or reuse existing
            
        Returns:
            Dataframe with encoded categorical variables
        """
        df = data.copy()
        
        # storage for the list of dummy column names per category feature
        if not hasattr(self, 'one_hot_columns'):
            self.one_hot_columns = {}
        
        for col in categorical_cols:
            if col not in df.columns:
                continue
            if fit:
                # generate dummies and record the column names
                dummies = pd.get_dummies(df[col].astype(str), prefix=col)
                self.one_hot_columns[col] = dummies.columns.tolist()
                df = pd.concat([df.drop(columns=[col]), dummies], axis=1)
            else:
                # transform using existing mapping; create missing cols as zeros
                dummies = pd.get_dummies(df[col].astype(str), prefix=col)
                expected = self.one_hot_columns.get(col, [])
                for c in expected:
                    if c not in dummies.columns:
                        dummies[c] = 0
                # keep only expected column order
                dummies = dummies.reindex(columns=expected, fill_value=0)
                df = pd.concat([df.drop(columns=[col]), dummies], axis=1)
        
        return df
    
    def normalize_features(self, data: pd.DataFrame, 
                          numeric_cols: List[str],
                          fit=True) -> pd.DataFrame:
        """
        Normalize numeric features to [0, 1] range
        
        Args:
            data: Input dataframe
            numeric_cols: List of numeric column names
            fit: Whether to fit the scaler or use existing
            
        Returns:
            Dataframe with normalized features
        """
        normalized_data = data.copy()
        
        selected_cols = [col for col in numeric_cols if col in normalized_data.columns]
        
        if fit:
            normalized_data[selected_cols] = self.scaler.fit_transform(
                normalized_data[selected_cols]
            )
            self.is_fitted = True
        else:
            if not self.is_fitted:
                raise ValueError("Scaler not fitted. Call with fit=True first.")
            normalized_data[selected_cols] = self.scaler.transform(
                normalized_data[selected_cols]
            )
        
        return normalized_data
    
    def preprocess(self, data: pd.DataFrame,
                  pii_columns: Optional[List[str]] = None,
                  categorical_cols: Optional[List[str]] = None,
                  numeric_cols: Optional[List[str]] = None,
                  fit=True) -> pd.DataFrame:
        """
        Complete preprocessing pipeline
        
        Args:
            data: Raw input data
            pii_columns: PII columns to anonymize
            categorical_cols: Categorical columns to encode
            numeric_cols: Numeric columns to normalize
            fit: Whether to fit transformers
            
        Returns:
            Preprocessed data
        """
        logger.info("Starting data preprocessing...")
        
        # remember columns selections for later use
        if fit:
            self.last_categorical_cols = list(categorical_cols) if categorical_cols else []
            self.last_numeric_cols = list(numeric_cols) if numeric_cols else []
        else:
            # if caller didn't supply columns, fall back to previously stored
            if categorical_cols is None:
                categorical_cols = getattr(self, 'last_categorical_cols', [])
            if numeric_cols is None:
                numeric_cols = getattr(self, 'last_numeric_cols', [])
        
        # Step 1: Clean data
        cleaned = self.clean_data(data)
        logger.info(f"Data cleaned: {cleaned.shape}")
        
        # Step 2: Anonymize PII
        if pii_columns:
            anonymized = self.anonymize_pii(cleaned, pii_columns)
            logger.info(f"PII anonymized: {len(pii_columns)} columns")
        else:
            anonymized = cleaned
        
        # Step 3: Encode categorical features
        if categorical_cols:
            encoded = self.encode_categorical_features(anonymized, categorical_cols, fit=fit)
            logger.info(f"Categorical features encoded: {len(categorical_cols)} columns")
        else:
            encoded = anonymized
        
        # Step 4: Normalize numeric features
        if numeric_cols:
            normalized = self.normalize_features(encoded, numeric_cols, fit=fit)
            logger.info(f"Numeric features normalized: {len(numeric_cols)} columns")
        else:
            normalized = encoded
        
        # always ensure numeric dtype to avoid object arrays
        normalized = normalized.astype(float)
        
        # if this call is for inference (fit=False) and we already have a
        # feature list from training, reindex so that the returned dataframe
        # matches the original columns.  Do not overwrite feature_names.
        if not fit and self.feature_names is not None:
            for col in self.feature_names:
                if col not in normalized.columns:
                    normalized[col] = 0
            normalized = normalized.reindex(columns=self.feature_names, fill_value=0)
        elif fit:
            self.feature_names = normalized.columns.tolist()
        
        logger.info(f"Preprocessing completed: {normalized.shape}")
        
        return normalized


class DataAugmentation:
    """
    Synthesize additional training data using GAN for balanced training
    Applies techniques from Section III & IV of the research paper
    """
    
    def __init__(self, preprocessor: DataPreprocessor):
        self.preprocessor = preprocessor
        
    def balance_dataset(self, X: np.ndarray, y: np.ndarray,
                       ratio: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        Balance imbalanced fraud dataset using SMOTE-like approach
        
        Args:
            X: Feature matrix
            y: Target labels (0=legitimate, 1=fraud)
            ratio: Ratio of fraud to legitimate samples (0.0 to 1.0)
            
        Returns:
            Balanced X and y arrays
        """
        fraud_idx = np.where(y == 1)[0]
        legit_idx = np.where(y == 0)[0]
        
        n_fraud = len(fraud_idx)
        n_legit = len(legit_idx)
        
        logger.info(f"Original distribution - Legitimate: {n_legit}, Fraud: {n_fraud}")
        
        # Calculate target fraud samples
        target_fraud = int(n_legit * ratio)
        
        if n_fraud < target_fraud:
            # Need to oversample fraud
            indices_to_add = np.random.choice(fraud_idx, target_fraud - n_fraud, replace=True)
            X_balanced = np.vstack([X, X[indices_to_add]])
            y_balanced = np.hstack([y, np.ones(target_fraud - n_fraud, dtype=int)])
        else:
            # Downsample fraud if needed
            keep_fraud = np.random.choice(fraud_idx, target_fraud, replace=False)
            X_balanced = X[np.hstack([legit_idx, keep_fraud])]
            y_balanced = y[np.hstack([legit_idx, keep_fraud])]
        
        # Shuffle
        shuffle_idx = np.random.permutation(len(y_balanced))
        X_balanced = X_balanced[shuffle_idx]
        y_balanced = y_balanced[shuffle_idx]
        
        logger.info(f"Balanced distribution - Legitimate: {np.sum(y_balanced==0)}, Fraud: {np.sum(y_balanced==1)}")
        
        return X_balanced, y_balanced
    
    def add_synthetic_fraud_data(self, X: np.ndarray, y: np.ndarray,
                                synthetic_fraud_data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Augment dataset with synthetic fraud data from GAN
        
        Args:
            X: Original feature matrix
            y: Original labels
            synthetic_fraud_data: Synthetic fraud samples from GAN
            
        Returns:
            Augmented X and y
        """
        # Add synthetic fraud samples
        X_augmented = np.vstack([X, synthetic_fraud_data])
        y_augmented = np.hstack([
            y,
            np.ones(len(synthetic_fraud_data), dtype=int)
        ])
        
        # Shuffle
        shuffle_idx = np.random.permutation(len(y_augmented))
        X_augmented = X_augmented[shuffle_idx]
        y_augmented = y_augmented[shuffle_idx]
        
        logger.info(f"Data augmented with {len(synthetic_fraud_data)} synthetic fraud samples")
        logger.info(f"Final dataset size: {X_augmented.shape}")
        
        return X_augmented, y_augmented
    
    def create_balanced_train_test_split(self, X: np.ndarray, y: np.ndarray,
                                        test_size: float = 0.2,
                                        random_state: int = 42):
        """
        Create balanced train-test split
        
        Returns:
            X_train, X_test, y_train, y_test
        """
        return train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=y
        )


class TransactionDataBuilder:
    """
    Build realistic transaction data with 3 payment methods and their specific fraud patterns:
    1. UPI - behavior-based fraud, social engineering
    2. Debit/Credit Card - spending deviation, merchant risk, location mismatch
    3. Cryptocurrency - wallet clustering, rapid transfers
    """
    
    # Payment method mappings
    PAYMENT_METHODS = {
        'UPI': 0,
        'DEBIT_CREDIT': 1,
        'CRYPTOCURRENCY': 2
    }
    
    @staticmethod
    def create_sample_transactions(n_samples=1000, fraud_ratio=0.05):
        """
        Create sample transaction dataset with 4 payment methods and realistic fraud patterns
        
        Returns:
            DataFrame with transaction features and fraud labels
        """
        np.random.seed(42)
        
        # Allocate samples by payment method
        samples_per_method = n_samples // 3
        transactions = []
        
        for method_idx, method_name in enumerate(['UPI', 'DEBIT_CREDIT', 'CRYPTOCURRENCY']):
            method_samples = TransactionDataBuilder._generate_method_transactions(
                method_idx, method_name, samples_per_method, fraud_ratio
            )
            transactions.extend(method_samples)
        
        df = pd.DataFrame(transactions)
        
        # Remove payment_method_name since we have payment_method (numeric 0-3)
        if 'payment_method_name' in df.columns:
            df = df.drop('payment_method_name', axis=1)
        
        logger.info("Sample transactions created: " + str(df.shape))
        logger.info("Fraud ratio: " + str(fraud_ratio * 100) + "% (" + str(int(n_samples * fraud_ratio)) + " samples)")
        
        return df
    
    @staticmethod
    def _generate_method_transactions(method_idx, method_name, n_samples, fraud_ratio):
        """
        Generate transactions specific to a payment method with realistic fraud patterns
        """
        transactions = []
        n_fraud = int(n_samples * fraud_ratio)
        fraud_indices = set(np.random.choice(n_samples, n_fraud, replace=False))
        
        if method_name == 'UPI':
            # UPI: behavior-based, social engineering
            for i in range(n_samples):
                is_fraud = i in fraud_indices
                tx = TransactionDataBuilder._create_upi_transaction(is_fraud)
                tx['payment_method'] = method_idx
                tx['payment_method_name'] = 'UPI'
                tx['is_fraud'] = 1 if is_fraud else 0
                transactions.append(tx)
        
        elif method_name == 'DEBIT_CREDIT':
            # Card: spending deviation, merchant risk, location
            for i in range(n_samples):
                is_fraud = i in fraud_indices
                tx = TransactionDataBuilder._create_card_transaction(is_fraud)
                tx['payment_method'] = method_idx
                tx['payment_method_name'] = 'DEBIT_CREDIT'
                tx['is_fraud'] = 1 if is_fraud else 0
                transactions.append(tx)
        
        # MOBILE_BANKING removed
        
        elif method_name == 'CRYPTOCURRENCY':
            # Crypto: wallet clustering, rapid transfers
            for i in range(n_samples):
                is_fraud = i in fraud_indices
                tx = TransactionDataBuilder._create_crypto_transaction(is_fraud)
                tx['payment_method'] = method_idx
                tx['payment_method_name'] = 'CRYPTOCURRENCY'
                tx['is_fraud'] = 1 if is_fraud else 0
                transactions.append(tx)
        
        return transactions
    
    @staticmethod
    def _create_upi_transaction(is_fraud):
        """Create UPI transaction with behavior-based fraud indicators"""
        tx = {
            # Base transaction data
            'transaction_amount': np.random.exponential(50) if not is_fraud else np.random.exponential(500),
            'transaction_time': np.random.randint(0, 24),
            'merchant_risk_score': np.random.uniform(0, 0.3) if not is_fraud else np.random.uniform(0.6, 1),
            
            # UPI-specific features
            'failed_pin_attempts': 0 if not is_fraud else np.random.randint(2, 5),
            'frequency_of_transactions_24h': np.random.randint(1, 5) if not is_fraud else np.random.randint(10, 30),
            'device_id_velocity': np.random.uniform(0, 0.3) if not is_fraud else np.random.uniform(0.8, 1),
            'location_deviation': np.random.uniform(-1, 1) if not is_fraud else np.random.uniform(0.9, 1),
            'receiver_account_age_days': np.random.exponential(365),
            'is_new_receiver': 0 if not is_fraud else np.random.choice([0, 1]),
            
            # Card-specific features (not applicable, set to 0)
            'merchant_category_mismatch': 0,
            'international_transaction': 0,
            'card_present': 0,
            'country_transaction_mismatch': 0,
            'last_4_digits_match': 1,
            'spending_deviation_amount': 0,
            'network_transaction_count_24h': 0,
            
            # Mobile-specific features (not applicable, set to 0)
            'login_attempts_24h': 1,
            'device_change_detected': 0,
            'ip_change_detected': 0,
            'beneficiary_added_recently': 0,
            'otp_failures': 0,
            'sim_change_detected': 0,
            'device_fingerprint_match': 1,
            'malware_risk_score': 0,
            
            # Crypto-specific features (not applicable, set to 0)
            'wallet_age_days': 0,
            'wallet_transaction_frequency': 0,
            'mixer_usage_detected': 0,
            'rapid_transfers_detected': 0,
            'exchange_interaction': 0,
            'wallet_clustering_risk': 0,
            'network_clustering_coefficient': 0,
            'gas_fee_proportion': 0,
            
            # General features
            'user_account_age_days': np.random.exponential(365),
            'avg_transaction_amount_30d': np.random.exponential(50),
            'transaction_deviation_from_avg': np.random.uniform(-1, 1) if not is_fraud else np.random.uniform(2, 5),
            'user_transactions_24h': np.random.poisson(3),
            'user_transactions_30d': np.random.poisson(20),
            'ip_address_velocity': np.random.uniform(0, 0.3) if not is_fraud else np.random.uniform(0.7, 1),
            'ip_country_risk': np.random.uniform(0, 0.3),
            'device_type': np.random.randint(0, 3),
            'browser_type': np.random.randint(0, 5),
            'user_billing_shipping_match': 1 if not is_fraud else np.random.choice([0, 1]),
            'email_domain_risk': np.random.uniform(0, 0.2) if not is_fraud else np.random.uniform(0.6, 1),
            'phone_number_provided': np.random.choice([0, 1]),
            'zip_code_country_match': 1 if not is_fraud else np.random.choice([0, 1], p=[0.3, 0.7]),
            'card_risk_score': np.random.uniform(0, 0.2),
            'payment_country': np.random.randint(0, 100),
        }
        return tx
    
    @staticmethod
    def _create_card_transaction(is_fraud):
        """Create Card (Debit/Credit) transaction with merchant and location risk"""
        tx = {
            # Base transaction data
            'transaction_amount': np.random.exponential(120) if not is_fraud else np.random.exponential(800),
            'transaction_time': np.random.randint(0, 24),
            'merchant_risk_score': np.random.uniform(0, 0.2) if not is_fraud else np.random.uniform(0.7, 1),
            
            # Card-specific features
            'merchant_category_mismatch': 0 if not is_fraud else np.random.choice([0, 1]),
            'international_transaction': 0 if not is_fraud else np.random.choice([0, 1], p=[0.3, 0.7]),
            'card_present': np.random.choice([0, 1]) if not is_fraud else 0,
            'country_transaction_mismatch': 0 if not is_fraud else np.random.choice([0, 1]),
            'last_4_digits_match': 1 if not is_fraud else np.random.choice([0, 1], p=[0.4, 0.6]),
            'spending_deviation_amount': np.random.uniform(-0.5, 0.5) if not is_fraud else np.random.uniform(2, 10),
            'network_transaction_count_24h': np.random.randint(1, 10) if not is_fraud else np.random.randint(15, 50),
            
            # UPI-specific features (not applicable, set to 0)
            'failed_pin_attempts': 0,
            'frequency_of_transactions_24h': 0,
            'device_id_velocity': 0,
            'location_deviation': 0,
            'receiver_account_age_days': 0,
            'is_new_receiver': 0,
            
            # Mobile-specific features (not applicable, set to 0)
            'login_attempts_24h': 1,
            'device_change_detected': 0,
            'ip_change_detected': 0,
            'beneficiary_added_recently': 0,
            'otp_failures': 0,
            'sim_change_detected': 0,
            'device_fingerprint_match': 1,
            'malware_risk_score': 0,
            
            # Crypto-specific features (not applicable, set to 0)
            'wallet_age_days': 0,
            'wallet_transaction_frequency': 0,
            'mixer_usage_detected': 0,
            'rapid_transfers_detected': 0,
            'exchange_interaction': 0,
            'wallet_clustering_risk': 0,
            'network_clustering_coefficient': 0,
            'gas_fee_proportion': 0,
            
            # General features
            'user_account_age_days': np.random.exponential(365),
            'avg_transaction_amount_30d': np.random.exponential(100),
            'transaction_deviation_from_avg': np.random.uniform(-0.5, 0.5) if not is_fraud else np.random.uniform(1.5, 4),
            'user_transactions_24h': np.random.poisson(2),
            'user_transactions_30d': np.random.poisson(25),
            'ip_address_velocity': np.random.uniform(0, 0.2) if not is_fraud else np.random.uniform(0.6, 1),
            'ip_country_risk': np.random.uniform(0, 0.2) if not is_fraud else np.random.uniform(0.5, 1),
            'device_type': np.random.randint(0, 3),
            'browser_type': np.random.randint(0, 5),
            'user_billing_shipping_match': 1 if not is_fraud else np.random.choice([0, 1], p=[0.3, 0.7]),
            'email_domain_risk': np.random.uniform(0, 0.2),
            'phone_number_provided': np.random.choice([0, 1]),
            'zip_code_country_match': 1 if not is_fraud else np.random.choice([0, 1], p=[0.4, 0.6]),
            'card_risk_score': np.random.uniform(0, 0.3) if not is_fraud else np.random.uniform(0.7, 1),
            'payment_country': np.random.randint(0, 100),
        }
        return tx
    
    
    @staticmethod
    def _create_crypto_transaction(is_fraud):
        """Create Cryptocurrency transaction with wallet clustering and transfer patterns"""
        tx = {
            # Base transaction data
            'transaction_amount': np.random.exponential(0.5) if not is_fraud else np.random.exponential(5),
            'transaction_time': np.random.randint(0, 24),
            'merchant_risk_score': np.random.uniform(0, 0.1),
            
            # Crypto-specific features
            'wallet_age_days': np.random.exponential(100) if not is_fraud else np.random.randint(1, 30),
            'wallet_transaction_frequency': np.random.randint(1, 10) if not is_fraud else np.random.randint(50, 500),
            'mixer_usage_detected': 0 if not is_fraud else np.random.choice([0, 1]),
            'rapid_transfers_detected': 0 if not is_fraud else np.random.choice([0, 1]),
            'exchange_interaction': np.random.choice([0, 1]) if not is_fraud else 1,
            'wallet_clustering_risk': np.random.uniform(0, 0.3) if not is_fraud else np.random.uniform(0.7, 1),
            'network_clustering_coefficient': np.random.uniform(0, 0.5) if not is_fraud else np.random.uniform(0.6, 1),
            'gas_fee_proportion': np.random.uniform(0.01, 0.1),
            
            # UPI-specific features (not applicable, set to 0)
            'failed_pin_attempts': 0,
            'frequency_of_transactions_24h': 0,
            'device_id_velocity': 0,
            'location_deviation': 0,
            'receiver_account_age_days': 0,
            'is_new_receiver': 0,
            
            # Card-specific features (not applicable, set to 0)
            'merchant_category_mismatch': 0,
            'international_transaction': 0,
            'card_present': 0,
            'country_transaction_mismatch': 0,
            'last_4_digits_match': 1,
            'spending_deviation_amount': 0,
            'network_transaction_count_24h': 0,
            
            # Mobile-specific features (not applicable, set to 0)
            'login_attempts_24h': 1,
            'device_change_detected': 0,
            'ip_change_detected': 0,
            'beneficiary_added_recently': 0,
            'otp_failures': 0,
            'sim_change_detected': 0,
            'device_fingerprint_match': 1,
            'malware_risk_score': 0,
            
            # General features
            'user_account_age_days': np.random.exponential(200),
            'avg_transaction_amount_30d': np.random.exponential(1),
            'transaction_deviation_from_avg': np.random.uniform(-0.5, 0.5) if not is_fraud else np.random.uniform(2, 5),
            'user_transactions_24h': np.random.poisson(5),
            'user_transactions_30d': np.random.poisson(50),
            'ip_address_velocity': np.random.uniform(0, 0.3) if not is_fraud else np.random.uniform(0.8, 1),
            'ip_country_risk': np.random.uniform(0, 0.3) if not is_fraud else np.random.uniform(0.6, 1),
            'device_type': np.random.randint(0, 3),
            'browser_type': np.random.randint(0, 5),
            'user_billing_shipping_match': np.random.choice([0, 1]),
            'email_domain_risk': np.random.uniform(0, 0.2) if not is_fraud else np.random.uniform(0.5, 1),
            'phone_number_provided': np.random.choice([0, 1]),
            'zip_code_country_match': np.random.choice([0, 1]),
            'card_risk_score': np.random.uniform(0, 0.2),
            'payment_country': np.random.randint(0, 100),
        }
        return tx
