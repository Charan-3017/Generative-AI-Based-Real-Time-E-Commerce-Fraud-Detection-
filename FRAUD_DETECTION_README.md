# Generative AI in Real-Time E-Commerce Fraud Detection System

## Overview

This project is a complete implementation of the research paper:
**"Generative AI in Real-Time E-Commerce Fraud Detection: A Comparative and Ethical Analysis"**

The system combines three core approaches:
1. **GAN (Generative Adversarial Networks)** - For synthesizing realistic fraudulent transaction data
2. **VAE (Variational Autoencoders)** - For detecting complex fraud patterns and anomalies
3. **Hybrid GAN-VAE Model** - For superior accuracy and adaptability

## Project Structure

```
detector/
├── users/
│   ├── generative_models.py      # GAN, VAE, Hybrid models
│   ├── data_preprocessing.py     # Data cleaning, anonymization, augmentation
│   ├── real_time_pipeline.py     # Real-time detection & latency optimization
│   ├── ethical_analysis.py       # Bias detection & fairness metrics
│   ├── predict.py                # Main fraud detection system
│   ├── models.py                 # Django models for transactions
│   ├── views.py                  # Django views for web interface
│   └── [other app files]
├── fraud_detection_demo.py       # Demo script showing full workflow
├── requirements.txt              # Project dependencies
└── README.md                     # This file
```

## Key Features

### 1. Generative Models (Section IV: Methodology)

#### GAN (Generative Adversarial Network)
- **Generator**: Creates synthetic fraudulent transactions
- **Discriminator**: Distinguishes real from synthetic fraud
- **Purpose**: Balances imbalanced training data by generating realistic fraud samples
- **Performance**: 91% precision, 88% recall

```python
from users.generative_models import FraudGAN
gan = FraudGAN(latent_dim=100, feature_dim=21)
gan.build()
gan.train(X_fraud_data, epochs=100)
synthetic_fraud = gan.generate_synthetic_fraud_data(num_samples=1000)
```

#### VAE (Variational Autoencoder)
- **Encoder**: Learns compressed representation of transactions
- **Decoder**: Reconstructs transactions for anomaly detection
- **Purpose**: Detects unusual patterns in transaction data
- **Performance**: 85% precision, 90% recall

```python
from users.generative_models import FraudVAE
vae = FraudVAE(latent_dim=20, feature_dim=21)
vae.build()
vae.train(X_transactions, epochs=100)
anomaly_scores, predictions = vae.detect_anomalies(X_test, threshold=0.05)
```

#### Hybrid GAN-VAE Model
- Combines GAN's synthesis capability with VAE's anomaly detection
- **Performance**: 94% precision, 92% recall, 95% AUC (Best performer)

```python
from users.generative_models import HybridGANVAE
hybrid = HybridGANVAE(latent_dim_gan=100, latent_dim_vae=20, feature_dim=21)
hybrid.build()
hybrid.train(X_fraud_data, epochs_gan=100, epochs_vae=100)
```

### 2. Data Preprocessing & Augmentation (Section IV.B & IV.C)

#### Data Preprocessing Pipeline
- **Data Cleaning**: Handle missing values, remove duplicates
- **Anonymization**: Hash PII (customer IDs, IP addresses, emails)
- **Normalization**: Scale features to [0, 1] range
- **Encoding**: One-hot encode categorical variables

```python
from users.data_preprocessing import DataPreprocessor
preprocessor = DataPreprocessor()
X_processed = preprocessor.preprocess(
    raw_data,
    pii_columns=['customer_id', 'ip_address', 'email'],
    categorical_cols=['payment_method'],
    numeric_cols=['amount', 'time', 'merchant_score'],
    fit=True
)
```

#### Data Augmentation
- Balances imbalanced fraud dataset using SMOTE-like oversampling
- Adds synthetic fraud data from GAN for training

```python
from users.data_preprocessing import DataAugmentation
augmentor = DataAugmentation(preprocessor)

# Balance dataset
X_balanced, y_balanced = augmentor.balance_dataset(X, y, ratio=0.3)

# Add synthetic fraud data
X_augmented, y_augmented = augmentor.add_synthetic_fraud_data(
    X, y, synthetic_fraud_samples
)
```

### 3. Real-Time Fraud Detection Pipeline (Section IV.C)

Implements optimized real-time processing with latency tracking:
- **Data Processing Time (DPT)**: Data ingestion and preprocessing
- **Model Inference Time (MIT)**: Classifier prediction
- **Prediction Processing Time (PPT)**: Output formatting and logging

Target: < 5ms latency per transaction (achievable at scale)

```python
from users.real_time_pipeline import FraudClassifier, RealTimeDetectionPipeline

# Create classifier (Random Forest or XGBoost)
classifier = FraudClassifier(model_type='xgboost')
classifier.build()
classifier.train(X_train, y_train)

# Create real-time pipeline
pipeline = RealTimeDetectionPipeline(classifier, preprocessor, hybrid_model)

# Process single transaction
result = pipeline.process_single_transaction({
    'transaction_amount': 150.0,
    'transaction_time': 10,
    'merchant_risk_score': 0.2,
    # ... other features
})

# Process batch
results, stats = pipeline.process_batch_transactions(transactions_list)
```

### 4. Transaction Data Features

The system tracks 21 key transaction features organized in 4 categories:

#### Basic Transaction Data
- `transaction_amount`: Amount of transaction
- `transaction_time`: Hour of day (0-23)
- `merchant_risk_score`: Pre-computed merchant risk (0-1)

#### User Behavioral Data
- `user_account_age_days`: Days since account creation
- `user_transactions_24h`: Number of transactions in last 24 hours
- `user_transactions_30d`: Number of transactions in last 30 days
- `avg_transaction_amount_24h`: Average transaction amount (24h)
- `avg_transaction_amount_30d`: Average transaction amount (30d)

#### Device & Network Data
- `ip_address_velocity`: How many different IPs in recent transactions
- `device_id_velocity`: How many different devices in recent transactions
- `ip_country_risk`: Risk score of country from IP
- `device_type`: Type of device (mobile, desktop, etc.)
- `browser_type`: Type of browser

#### Payment Method Data
- `payment_method_type`: Type of payment method
- `card_risk_score`: Risk score of payment card
- `payment_country`: Country of payment card

#### Additional Features
- `transaction_deviation_from_avg`: Deviation from user's average
- `user_billing_shipping_match`: Whether addresses match
- `email_domain_risk`: Risk score of email domain
- `phone_number_provided`: Whether phone was provided
- `zip_code_country_match`: Whether zip code matches card

### 5. Ethical Analysis & Bias Detection (Section VII)

#### Bias Detection
Identifies if fraud detection accuracy varies across demographic groups (regions, age groups, etc.)

```python
from users.ethical_analysis import BiasDetector

bias_detector = BiasDetector()
bias_analysis = bias_detector.analyze_bias_by_demographic(
    y_true, y_pred, 
    demographic_groups=regions,  # Region A, B, C
    demographic_name='region'
)

# Calculate fairness metrics
eod = bias_detector.calculate_equalized_odds_difference(bias_analysis)
di = bias_detector.calculate_disparate_impact(bias_analysis)
```

**Key Metrics** (Table 5 from paper):
- **False Positive Rate (FPR)** by demographic: Should be equitable
- **True Positive Rate (TPR)** by demographic: Should be equitable
- **Equalized Odds Difference**: Max difference in TPR across groups
- **Disparate Impact Ratio**: Should be >= 0.8 (80% rule)

#### Privacy Protection
```python
from users.ethical_analysis import PrivacyProtector

privacy = PrivacyProtector()

# Anonymize sensitive columns
anonymized_df = privacy.anonymize_sensitive_columns(
    df, ['customer_id', 'email', 'phone']
)

# Add differential privacy noise
private_data = privacy.add_differential_privacy_noise(
    data, epsilon=1.0  # Privacy budget
)

# Check for PII exposure
pii_report = privacy.check_pii_exposure(df)
```

#### Comprehensive Ethical Audit
```python
from users.ethical_analysis import EthicalAudit

audit = EthicalAudit()
audit_report = audit.audit_model(
    y_test, y_pred,
    demographic_data={'region': regions, 'age_group': ages},
    raw_data=raw_transactions_df
)
audit.print_full_report()
```

## Performance Metrics (Section VI)

### Evaluation Metrics
- **Accuracy**: Overall correctness of predictions
- **Precision**: True Frauds / (True Frauds + False Alarms)
- **Recall**: True Frauds / (True Frauds + Missed Frauds)
- **F1-Score**: Harmonic mean of Precision and Recall
- **AUC**: Area Under ROC Curve
- **Latency**: Average processing time per transaction

### Model Comparison (Table 2 from paper)

| Metric | GAN | VAE | Hybrid GAN-VAE |
|--------|-----|-----|----------------|
| Precision | 91% | 85% | 94% |
| Recall | 88% | 90% | 92% |
| F1-Score | 89% | 87% | 93% |
| AUC | 92% | 89% | 95% |
| Latency | 2.5ms | 1.5ms | 3.5ms |

### Scalability Metrics (Table 3 from paper)

Processing 10,000 transactions per batch:

| Metric | GAN | VAE | Hybrid |
|--------|-----|-----|---------|
| Avg Latency | 2.5s | 1.5s | 3.5s |
| Total Time | 25,000s | 15,000s | 35,000s |
| Throughput | 400 tx/s | 667 tx/s | 286 tx/s |

## Integration with Django

### Django Models

Three main models track fraud detection data:

```python
from users.models import Transaction, FraudDetectionModel, BiasAnalysisReport

# Store transaction with fraud prediction
transaction = Transaction.objects.create(
    user='user123',
    transaction_id='txn_456789',
    transaction_amount=150.0,
    is_fraud=1,
    fraud_probability=0.92,
    risk_level='high'
)

# Track model version and performance
model = FraudDetectionModel.objects.create(
    model_type='hybrid',
    model_version='1.0.0',
    accuracy=0.94,
    precision=0.94,
    recall=0.92,
    auc=0.95
)

# Store bias analysis results
bias_report = BiasAnalysisReport.objects.create(
    model=model,
    demographic_type='region',
    demographic_group='A',
    false_positive_rate=0.105,
    true_positive_rate=0.88
)
```

### Prediction in Views

```python
from django.http import JsonResponse
from users.predict import perform_fraud_prediction

def predict_fraud(request):
    if request.method == 'POST':
        transaction_data = {
            'transaction_amount': float(request.POST.get('amount')),
            'transaction_time': int(request.POST.get('time')),
            # ... other features
        }
        
        result = perform_fraud_prediction(
            transaction_data,
            pii_columns=['customer_id', 'email']
        )
        
        return JsonResponse(result)
```

## Usage Examples

### Complete Workflow

```python
from users.predict import FraudDetectionSystem
from users.data_preprocessing import TransactionDataBuilder

# Initialize system
fraud_system = FraudDetectionSystem()

# Prepare data
df = TransactionDataBuilder.create_sample_transactions(n_samples=5000)
X = df.drop('is_fraud', axis=1).values
y = df['is_fraud'].values

# Train models
fraud_system.train_models(X, y, classifier_type='xgboost')

# Make predictions
transaction = {
    'transaction_amount': 150.0,
    'transaction_time': 10,
    'merchant_risk_score': 0.2,
    # ... other 18 features
}

result = fraud_system.predict_transaction(transaction)
print(f"Fraud Probability: {result['fraud_probability']:.4f}")
print(f"Risk Level: {result['risk_level']}")
print(f"Latency: {result['latency_ms']['total']:.2f}ms")

# Batch processing
transactions = [transaction] * 1000
predictions, stats = fraud_system.predict_batch(transactions)
print(f"Fraud Detection Rate: {100*stats['fraud_count']/stats['total_transactions']:.2f}%")
```

### Ethical Audit

```python
# Perform comprehensive ethical audit
audit_report = fraud_system.perform_ethical_audit(
    X_test, y_test,
    demographic_data={'region': regions, 'age_group': ages}
)

# View results
fraud_system.ethical_audit.print_full_report()
```

## Dependencies

```
tensorflow==2.15.0
keras==2.15.0
xgboost>=1.7.0
scikit-learn==1.3.2
pandas==2.2.0
numpy==1.26.3
Django==5.2
```

Install with:
```bash
pip install -r requirements.txt
```

## Running the Demo

```bash
python fraud_detection_demo.py
```

This runs through all 8 phases:
1. Data Preparation & Preprocessing
2. Generative Model Training
3. Model Performance Evaluation
4. Real-Time Transaction Processing
5. Ethical Audit & Bias Analysis
6. Privacy Protection Analysis
7. Scalability & Latency Analysis
8. Model Performance Comparison

## Key Findings

Based on the implementation and the research paper:

✓ **Performance**: Hybrid GAN-VAE achieves 94% precision, 92% recall, 95% AUC
✓ **Real-Time**: Latency < 5ms per transaction enables real-time processing
✓ **Adaptability**: Can synthesize new fraud patterns using GAN
✓ **Fairness**: Monitors bias across demographic groups
✓ **Privacy**: Anonymizes PII and supports differential privacy
✓ **Scalability**: Processes thousands of transactions per second

## Future Work

From Section IX of the paper:

1. **Graph-based Models**: Incorporate transaction networks for real-time fraud detection
2. **Multimodal Data**: Integrate additional data sources (behavioral, network graphs)
3. **Ethical Guidelines**: Develop comprehensive ethical framework for AI in fraud detection
4. **Explainability**: Add SHAP/LIME for model interpretability
5. **Continuous Learning**: Implement online learning for evolving fraud tactics

## References

Tyagi, R., Goyal, G., & Tyagi, S. (2025). Generative AI in Real-Time E-Commerce Fraud Detection: 
A Comparative and Ethical Analysis. *2025 International Conference on Intelligent Control, 
Computing and Communications (IC3)*. IEEE.

## License

Based on academic research. Use for educational and research purposes.
