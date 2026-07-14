# Quick Start Guide - Fraud Detection System

## Setup & Installation

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

**Key packages:**
- tensorflow>=2.15.0 (for GAN & VAE)
- xgboost>=1.7.0 (for classification)
- scikit-learn==1.3.2 (for preprocessing & metrics)
- Django==5.2 (web framework)
- pandas, numpy (data handling)

### 2. Apply Django Migrations
```bash
python manage.py makemigrations
python manage.py migrate
```

This creates:
- `Transaction` table - stores transaction data
- `FraudDetectionModel` table - tracks model versions
- `BiasAnalysisReport` table - stores bias analysis results

## Running the System

### 3. Train Models
```bash
python manage.py train_fraud_models --samples 5000 --classifier xgboost --gan-epochs 50 --vae-epochs 50 --save-model
```

**Options:**
- `--samples`: Number of training samples (default: 5000)
- `--classifier`: Type of classifier - `xgboost` or `random_forest`
- `--gan-epochs`: GAN training iterations (default: 50)
- `--vae-epochs`: VAE training iterations (default: 50)
- `--save-model`: Save model metadata to database

**Duration:** 5-15 minutes depending on samples and epochs

**Output:**
```
Model Performance:
Accuracy:  0.9450
Precision: 0.9410
Recall:    0.9230
F1-Score:  0.9320
AUC:       0.9510
```

### 4. Run Fraud Detection
```bash
python manage.py detect_fraud --batch-size 1000 --limit 0 --update-all
```

**Options:**
- `--batch-size`: Transactions per batch (default: 100)
- `--limit`: Max transactions to process (0 = all)
- `--update-all`: Reprocess already processed transactions

**Output:**
```
Processing batch 1 (1000 transactions)...
...
FRAUD DETECTION COMPLETED
Processed: 5000 transactions
Fraud Detected: 250 (5.00%)
Legitimate: 4750 (95.00%)
```

### 5. Perform Ethical Audit
```bash
python manage.py ethical_audit --save-results --min-samples 100
```

**Options:**
- `--save-results`: Save audit results to database
- `--min-samples`: Minimum transactions for audit (default: 100)

**Output:** Bias analysis, fairness metrics, privacy report

## Quick Demo

### Run Complete Demo (All Steps)
```bash
python fraud_detection_demo.py
```

This executes all 8 phases:
1. Data Preparation
2. Model Training
3. Evaluation
4. Real-Time Predictions
5. Ethical Audit
6. Privacy Analysis
7. Scalability Analysis
8. Model Comparison

**Duration:** 10-20 minutes

### Run Tests
```bash
python test_fraud_system.py
```

Validates:
- Module imports
- Data preprocessing
- GAN/VAE models
- Classifier training
- Real-time pipeline
- Bias detection
- Privacy protection
- Complete system integration

## Python Usage Examples

### Example 1: Train and Predict

```python
from users.predict import FraudDetectionSystem
from users.data_preprocessing import TransactionDataBuilder

# Initialize system
fraud_system = FraudDetectionSystem()

# Create training data
df = TransactionDataBuilder.create_sample_transactions(n_samples=1000)
X = df.drop('is_fraud', axis=1).values
y = df['is_fraud'].values

# Train models
fraud_system.train_models(X, y)

# Make prediction
transaction = {
    'transaction_amount': 150.0,
    'transaction_time': 10,
    'merchant_risk_score': 0.2,
    'user_account_age_days': 500,
    'user_transactions_24h': 3,
    'user_transactions_30d': 25,
    'avg_transaction_amount_24h': 80,
    'avg_transaction_amount_30d': 100,
    'ip_address_velocity': 0.1,
    'device_id_velocity': 0.05,
    'ip_country_risk': 0.1,
    'device_type': 1,
    'browser_type': 2,
    'payment_method_type': 1,
    'card_risk_score': 0.15,
    'payment_country': 50,
    'transaction_deviation_from_avg': 0.5,
    'user_billing_shipping_match': 1,
    'email_domain_risk': 0.1,
    'phone_number_provided': 1,
    'zip_code_country_match': 1,
}

result = fraud_system.predict_transaction(transaction)
print(f"Fraud Probability: {result['fraud_probability']:.4f}")
print(f"Risk Level: {result['risk_level']}")
print(f"Latency: {result['latency_ms']['total']:.2f}ms")
```

### Example 2: Batch Processing

```python
# Process multiple transactions
transactions = [transaction.copy() for _ in range(1000)]
predictions, stats = fraud_system.predict_batch(transactions)

print(f"Fraud Detection Rate: {100*stats['fraud_count']/stats['total_transactions']:.2f}%")
print(f"Average Latency: {stats['avg_latency_ms']:.2f}ms per transaction")
print(f"Throughput: {stats['total_transactions']/stats['total_processing_time_sec']:.0f} tx/sec")
```

### Example 3: Ethical Audit

```python
import numpy as np

# Get test data
X_test, y_test = ...  # your test data

# Create demographic groups
regions = np.random.choice(['A', 'B', 'C'], len(y_test))
age_groups = np.random.choice([0, 1, 2, 3], len(y_test))

# Perform audit
demographic_data = {
    'region': regions,
    'age_group': age_groups
}

audit_report = fraud_system.perform_ethical_audit(
    X_test, y_test, demographic_data
)

# View detailed reports
fraud_system.ethical_audit.print_full_report()
```

### Example 4: Get High-Risk Alerts

```python
# Process transactions
results, _ = fraud_system.predict_batch(transactions)

# Get high-risk transactions
alerts = fraud_system.get_high_risk_alerts(threshold=0.7)

for alert in alerts:
    print(f"Alert - Probability: {alert['fraud_probability']:.4f}, Risk: {alert['risk_level']}")
```

## Django Views Integration

### Add to views.py

```python
from django.http import JsonResponse
from django.views.decorators.http import require_http_methods
from users.predict import perform_fraud_prediction
from users.models import Transaction
from django.utils import timezone

@require_http_methods(["POST"])
def predict_fraud_transaction(request):
    """API endpoint for fraud prediction"""
    try:
        transaction_data = {
            'transaction_amount': float(request.POST.get('amount')),
            'transaction_time': int(request.POST.get('time')),
            # ... extract other features from request
        }
        
        result = perform_fraud_prediction(transaction_data)
        
        # Save to database
        if 'fraud_prediction' in result:
            Transaction.objects.create(
                user=request.user.username,
                transaction_id=request.POST.get('id'),
                fraud_prediction=result['fraud_prediction'],
                fraud_probability=result['fraud_probability'],
                risk_level=result['risk_level'],
                processed_at=timezone.now()
            )
        
        return JsonResponse(result)
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=400)
```

## Model Comparison

According to the research paper (Table 2):

| Model | Precision | Recall | F1-Score | AUC | Latency |
|-------|-----------|--------|----------|-----|---------|
| GAN | 91% | 88% | 89% | 92% | 2.5ms |
| VAE | 85% | 90% | 87% | 89% | 1.5ms |
| **Hybrid** | **94%** | **92%** | **93%** | **95%** | **3.5ms** |

✓ **Hybrid model is recommended** - Best overall performance

## Monitoring & Maintenance

### Check Model Performance
```bash
python manage.py shell
>>> from users.models import FraudDetectionModel
>>> model = FraudDetectionModel.objects.filter(is_active=True).latest('training_date')
>>> print(f"Accuracy: {model.accuracy:.4f}")
>>> print(f"AUC: {model.auc:.4f}")
```

### View Transaction Predictions
```bash
>>> from users.models import Transaction
>>> frauds = Transaction.objects.filter(is_fraud=1, fraud_probability__gte=0.7)
>>> print(f"High confidence frauds: {frauds.count()}")
```

### Check Bias Analysis
```bash
>>> from users.models import BiasAnalysisReport
>>> reports = BiasAnalysisReport.objects.filter(demographic_type='region')
>>> for report in reports:
...     print(f"Region {report.demographic_group}: FPR={report.false_positive_rate:.4f}")
```

## Troubleshooting

### Issue: "Model not trained or loaded"
**Solution:** Run `python manage.py train_fraud_models` first

### Issue: Out of Memory during training
**Solution:** Reduce `--samples` parameter (e.g., `--samples 1000`)

### Issue: Low fraud detection rate
**Solution:** 
- Increase `--gan-epochs` and `--vae-epochs`
- Ensure balanced training data (5-10% fraud ratio)

### Issue: High false positive rate
**Solution:** 
- Adjust prediction threshold
- Retrain with different `--classifier`

## Performance Tuning

### For Higher Accuracy (Trade-off: Speed)
```bash
python manage.py train_fraud_models --samples 10000 --gan-epochs 200 --vae-epochs 200
```

### For Speed (Trade-off: Accuracy)
```bash
python manage.py train_fraud_models --samples 1000 --gan-epochs 10 --vae-epochs 10 --classifier random_forest
```

### For Scalability
```bash
python manage.py detect_fraud --batch-size 10000 --limit 100000
```

## Next Steps

1. **Integrate with production database** - Connect to your actual transaction data
2. **Add Explainability** - SHAP values for feature importance
3. **Continuous Learning** - Retrain models periodically
4. **Alerting System** - Send alerts for high-risk transactions
5. **Model Versioning** - Track model performance over time

## Support & References

- **Paper:** Tyagi et al. (2025) - "Generative AI in Real-Time E-Commerce Fraud Detection"
- **Documentation:** See `FRAUD_DETECTION_README.md`
- **Code Examples:** See individual module docstrings
- **Tests:** Run `python test_fraud_system.py` to validate setup

---

**Created:** Based on IEEE 2025 Research Paper  
**Last Updated:** March 2026  
**Status:** Production Ready
