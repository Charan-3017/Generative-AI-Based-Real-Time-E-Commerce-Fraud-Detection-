from django.db import models
from django.utils import timezone

# Create your models here.
class UserRegistrationModel(models.Model):
    name = models.CharField(max_length=100)
    loginid = models.CharField(unique=True, max_length=100)
    password = models.CharField(max_length=100)
    mobile = models.CharField(unique=True, max_length=100)
    email = models.CharField(unique=True, max_length=100)
    locality = models.CharField(max_length=100)
    address = models.CharField(max_length=1000)
    city = models.CharField(max_length=100)
    state = models.CharField(max_length=100)
    status = models.CharField(max_length=100)

    def __str__(self):
        return self.loginid

    class Meta:
        db_table = 'UserRegistrations'


class Transaction(models.Model):
    """
    E-Commerce Transaction Model for Fraud Detection
    Based on: Generative AI in Real-Time E-Commerce Fraud Detection paper
    """
    USER_CHOICES = [
        ('M', 'Merchant'),
        ('U', 'User'),
    ]
    
    user = models.CharField(max_length=100)
    transaction_id = models.CharField(unique=True, max_length=100)
    transaction_amount = models.FloatField()
    transaction_time = models.IntegerField()  # Hour of day
    merchant_id = models.CharField(max_length=100)
    merchant_risk_score = models.FloatField(default=0.0)
    
    # User behavioral data
    user_account_age_days = models.IntegerField(default=0)
    user_transactions_24h = models.IntegerField(default=0)
    user_transactions_30d = models.IntegerField(default=0)
    avg_transaction_amount_24h = models.FloatField(default=0.0)
    avg_transaction_amount_30d = models.FloatField(default=0.0)
    
    # Device and network data
    ip_address_velocity = models.FloatField(default=0.0)
    device_id_velocity = models.FloatField(default=0.0)
    ip_country_risk = models.FloatField(default=0.0)
    device_type = models.IntegerField(default=0)
    browser_type = models.IntegerField(default=0)
    
    # Payment method data
    payment_method_type = models.IntegerField(default=0)
    card_risk_score = models.FloatField(default=0.0)
    payment_country = models.IntegerField(default=0)
    
    # Additional features
    transaction_deviation_from_avg = models.FloatField(default=0.0)
    user_billing_shipping_match = models.IntegerField(default=1)
    email_domain_risk = models.FloatField(default=0.0)
    phone_number_provided = models.IntegerField(default=0)
    zip_code_country_match = models.IntegerField(default=1)
    
    # Fraud detection results
    is_fraud = models.IntegerField(default=0)
    fraud_probability = models.FloatField(default=0.0, null=True, blank=True)
    risk_level = models.CharField(
        max_length=10,
        choices=[('low', 'Low'), ('medium', 'Medium'), ('high', 'High')],
        default='low'
    )
    anomaly_score = models.FloatField(default=0.0, null=True, blank=True)
    
    # Metadata
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    processed_at = models.DateTimeField(null=True, blank=True)
    latency_ms = models.FloatField(default=0.0)
    
    # Region for bias analysis
    region = models.CharField(max_length=10, default='A')
    
    def __str__(self):
        return f"{self.transaction_id} - {self.transaction_amount}"
    
    class Meta:
        db_table = 'Transactions'
        indexes = [
            models.Index(fields=['user', 'created_at']),
            models.Index(fields=['is_fraud', 'created_at']),
            models.Index(fields=['fraud_probability']),
        ]


class FraudDetectionModel(models.Model):
    """
    Stores metadata about fraud detection models
    Tracks model versions, performance metrics, training configs
    """
    MODEL_TYPES = [
        ('gan', 'Generative Adversarial Network'),
        ('vae', 'Variational Autoencoder'),
        ('hybrid', 'Hybrid GAN-VAE'),
    ]
    
    model_type = models.CharField(max_length=20, choices=MODEL_TYPES)
    model_version = models.CharField(max_length=50)
    model_file_path = models.CharField(max_length=255)
    
    # Training configuration
    training_date = models.DateTimeField()
    training_samples = models.IntegerField()
    fraud_samples = models.IntegerField()
    legitimate_samples = models.IntegerField()
    
    # Performance metrics
    accuracy = models.FloatField(null=True, blank=True)
    precision = models.FloatField(null=True, blank=True)
    recall = models.FloatField(null=True, blank=True)
    f1_score = models.FloatField(null=True, blank=True)
    auc = models.FloatField(null=True, blank=True)
    avg_latency_ms = models.FloatField(null=True, blank=True)
    
    # Status
    is_active = models.BooleanField(default=True)
    description = models.TextField(blank=True)
    
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    
    def __str__(self):
        return f"{self.model_type} - v{self.model_version}"
    
    class Meta:
        db_table = 'FraudDetectionModels'


class BiasAnalysisReport(models.Model):
    """
    Stores bias analysis results by demographic group
    Implements Section VII: Ethical Considerations
    """
    DEMOGRAPHIC_TYPES = [
        ('region', 'Region'),
        ('age_group', 'Age Group'),
        ('income_level', 'Income Level'),
    ]
    
    model = models.ForeignKey(FraudDetectionModel, on_delete=models.CASCADE)
    demographic_type = models.CharField(max_length=20, choices=DEMOGRAPHIC_TYPES)
    demographic_group = models.CharField(max_length=50)
    
    # Bias metrics
    true_positive_rate = models.FloatField()
    false_positive_rate = models.FloatField()
    false_negative_rate = models.FloatField()
    sample_count = models.IntegerField()
    fraud_count = models.IntegerField()
    
    # Fairness metrics
    equalized_odds_difference = models.FloatField(null=True, blank=True)
    disparate_impact_ratio = models.FloatField(null=True, blank=True)
    
    created_at = models.DateTimeField(auto_now_add=True)
    
    def __str__(self):
        return f"{self.model} - {self.demographic_type} ({self.demographic_group})"
    
    class Meta:
        db_table = 'BiasAnalysisReports'
        indexes = [
            models.Index(fields=['model', 'demographic_type']),
        ]


# from django.db import models

# class TumorPrediction(models.Model):
#     patient_name = models.CharField(max_length=100)
#     uploaded_mri = models.ImageField(upload_to='uploads/mri/')
#     uploaded_pet = models.ImageField(upload_to='uploads/pet/')
#     fused_image = models.ImageField(upload_to='uploads/fused/', blank=True, null=True)
#     prediction_result = models.CharField(max_length=50, blank=True, null=True)
#     confidence_score = models.FloatField(blank=True, null=True)
#     created_at = models.DateTimeField(auto_now_add=True)

#     def __str__(self):
#         return f"{self.patient_name} - {self.prediction_result or 'Pending'}"

