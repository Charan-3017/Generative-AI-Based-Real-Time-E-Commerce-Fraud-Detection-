"""
Django management command to train fraud detection models
Usage: python manage.py train_fraud_models
"""

from django.core.management.base import BaseCommand, CommandError
from users.predict import FraudDetectionSystem
from users.data_preprocessing import TransactionDataBuilder
from users.models import FraudDetectionModel
from django.utils import timezone
import numpy as np
from sklearn.model_selection import train_test_split


class Command(BaseCommand):
    help = 'Train fraud detection models based on generative AI (GAN, VAE, Hybrid)'

    def add_arguments(self, parser):
        parser.add_argument(
            '--samples',
            type=int,
            default=5000,
            help='Number of training samples to generate'
        )
        parser.add_argument(
            '--classifier',
            type=str,
            default='xgboost',
            choices=['xgboost', 'random_forest'],
            help='Type of classifier to use'
        )
        parser.add_argument(
            '--gan-epochs',
            type=int,
            default=50,
            help='Number of GAN training epochs'
        )
        parser.add_argument(
            '--vae-epochs',
            type=int,
            default=50,
            help='Number of VAE training epochs'
        )
        parser.add_argument(
            '--save-model',
            action='store_true',
            help='Save trained model to database'
        )

    def handle(self, *args, **options):
        self.stdout.write(self.style.SUCCESS('Starting model training...'))

        try:
            # Create training data
            self.stdout.write('Creating sample transaction data...')
            df = TransactionDataBuilder.create_sample_transactions(
                n_samples=options['samples'],
                fraud_ratio=0.05
            )

            X = df.drop('is_fraud', axis=1).values
            y = df['is_fraud'].values
            
            self.stdout.write(f'Dataset created: {X.shape}')
            self.stdout.write(f'Fraud distribution: {np.sum(y)} frauds, {len(y) - np.sum(y)} legitimate')

            # Initialize fraud detection system
            self.stdout.write('Initializing fraud detection system...')
            fraud_system = FraudDetectionSystem()

            # Train models
            self.stdout.write(self.style.WARNING('Training models (this may take time)...'))
            fraud_system.train_models(
                X, y,
                classifier_type=options['classifier'],
                epochs_gan=options['gan_epochs'],
                epochs_vae=options['vae_epochs']
            )

            # Evaluate
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            self.stdout.write('Evaluating model performance...')
            metrics = fraud_system.evaluate_model(X_test, y_test)

            # Display results
            self.stdout.write(self.style.SUCCESS('\n' + '='*60))
            self.stdout.write(self.style.SUCCESS('MODEL TRAINING COMPLETED'))
            self.stdout.write(self.style.SUCCESS('='*60))
            
            results = [
                f"Accuracy:  {metrics.get('accuracy', 0):.4f}",
                f"Precision: {metrics.get('precision', 0):.4f}",
                f"Recall:    {metrics.get('recall', 0):.4f}",
                f"F1-Score:  {metrics.get('f1_score', 0):.4f}",
                f"AUC:       {metrics.get('auc', 0):.4f}",
            ]
            
            for result in results:
                self.stdout.write(self.style.SUCCESS(result))

            # Save to database if requested
            if options['save_model']:
                self.stdout.write('Saving model metadata to database...')
                model_obj = FraudDetectionModel.objects.create(
                    model_type='hybrid',
                    model_version='1.0.0',
                    model_file_path='./fraud_models/',
                    training_date=timezone.now(),
                    training_samples=len(X_train),
                    fraud_samples=np.sum(y_train),
                    legitimate_samples=len(y_train) - np.sum(y_train),
                    accuracy=metrics.get('accuracy'),
                    precision=metrics.get('precision'),
                    recall=metrics.get('recall'),
                    f1_score=metrics.get('f1_score'),
                    auc=metrics.get('auc'),
                    description=f'Hybrid GAN-VAE model trained on {len(X_train)} samples'
                )
                self.stdout.write(self.style.SUCCESS(f'Model saved with ID: {model_obj.id}'))

            # Save models to disk
            self.stdout.write('Saving model files...')
            fraud_system.save_models()
            self.stdout.write(self.style.SUCCESS('Models saved successfully'))

        except Exception as e:
            self.stdout.write(self.style.ERROR(f'Error during training: {str(e)}'))
            raise CommandError(str(e))

        self.stdout.write(self.style.SUCCESS('\nTraining completed successfully!'))
