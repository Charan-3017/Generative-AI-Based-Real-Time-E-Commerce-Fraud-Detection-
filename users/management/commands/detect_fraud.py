"""
Django management command to run fraud detection on stored transactions
Usage: python manage.py detect_fraud --batch-size 1000
"""

from django.core.management.base import BaseCommand, CommandError
from django.utils import timezone
from users.models import Transaction, FraudDetectionModel
from users.predict import get_fraud_detection_system
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Command(BaseCommand):
    help = 'Run fraud detection on unprocessed transactions'

    def add_arguments(self, parser):
        parser.add_argument(
            '--batch-size',
            type=int,
            default=100,
            help='Number of transactions to process in each batch'
        )
        parser.add_argument(
            '--limit',
            type=int,
            default=0,
            help='Maximum number of transactions to process (0 = all)'
        )
        parser.add_argument(
            '--update-all',
            action='store_true',
            help='Reprocess all transactions, including already processed'
        )

    def handle(self, *args, **options):
        self.stdout.write(self.style.SUCCESS('Starting fraud detection...'))

        try:
            # Get fraud detection system
            fraud_system = get_fraud_detection_system()

            if not fraud_system.is_trained:
                self.stdout.write(self.style.WARNING('Loading trained models...'))
                try:
                    fraud_system.load_models()
                except:
                    raise CommandError(
                        'No trained models found. Run "python manage.py train_fraud_models" first.'
                    )

            # Get unprocessed transactions
            query = Transaction.objects.all()
            
            if not options['update_all']:
                query = query.filter(processed_at__isnull=True)

            if options['limit'] > 0:
                query = query[:options['limit']]

            total_count = len(query)
            self.stdout.write(f'Found {total_count} transactions to process')

            if total_count == 0:
                self.stdout.write(self.style.WARNING('No transactions to process'))
                return

            # Process in batches
            processed = 0
            fraud_detected = 0
            batch_size = options['batch_size']

            for offset in range(0, total_count, batch_size):
                batch = list(query[offset:offset + batch_size])
                self.stdout.write(f'Processing batch {offset//batch_size + 1} ({len(batch)} transactions)...')

                for transaction in batch:
                    try:
                        # Build transaction data dict
                        transaction_data = {
                            'transaction_amount': transaction.transaction_amount,
                            'transaction_time': transaction.transaction_time,
                            'merchant_risk_score': transaction.merchant_risk_score,
                            'user_account_age_days': transaction.user_account_age_days,
                            'user_transactions_24h': transaction.user_transactions_24h,
                            'user_transactions_30d': transaction.user_transactions_30d,
                            'avg_transaction_amount_24h': transaction.avg_transaction_amount_24h,
                            'avg_transaction_amount_30d': transaction.avg_transaction_amount_30d,
                            'ip_address_velocity': transaction.ip_address_velocity,
                            'device_id_velocity': transaction.device_id_velocity,
                            'ip_country_risk': transaction.ip_country_risk,
                            'device_type': transaction.device_type,
                            'browser_type': transaction.browser_type,
                            'payment_method_type': transaction.payment_method_type,
                            'card_risk_score': transaction.card_risk_score,
                            'payment_country': transaction.payment_country,
                            'transaction_deviation_from_avg': transaction.transaction_deviation_from_avg,
                            'user_billing_shipping_match': transaction.user_billing_shipping_match,
                            'email_domain_risk': transaction.email_domain_risk,
                            'phone_number_provided': transaction.phone_number_provided,
                            'zip_code_country_match': transaction.zip_code_country_match,
                        }

                        # Get prediction
                        result = fraud_system.predict_transaction(transaction_data, return_timing=True)

                        if 'error' not in result:
                            # Update transaction
                            transaction.fraud_prediction = result['fraud_prediction']
                            transaction.fraud_probability = result['fraud_probability']
                            transaction.risk_level = result['risk_level']
                            transaction.anomaly_score = result.get('anomaly_score', 0.0)
                            transaction.latency_ms = result.get('latency_ms', {}).get('total', 0.0)
                            transaction.processed_at = timezone.now()
                            transaction.save()

                            if result['fraud_prediction'] == 1:
                                fraud_detected += 1

                        processed += 1

                    except Exception as e:
                        logger.error(f"Error processing transaction {transaction.id}: {e}")
                        continue

            # Summary
            self.stdout.write(self.style.SUCCESS('\n' + '='*60))
            self.stdout.write(self.style.SUCCESS('FRAUD DETECTION COMPLETED'))
            self.stdout.write(self.style.SUCCESS('='*60))
            self.stdout.write(
                self.style.SUCCESS(
                    f'Processed: {processed} transactions\n'
                    f'Fraud Detected: {fraud_detected} ({100*fraud_detected/processed:.2f}%)\n'
                    f'Legitimate: {processed - fraud_detected} ({100*(processed-fraud_detected)/processed:.2f}%)'
                )
            )

            # Get latest model performance
            try:
                latest_model = FraudDetectionModel.objects.filter(is_active=True).latest('training_date')
                self.stdout.write(
                    self.style.SUCCESS(
                        f'\nModel: {latest_model.model_type} v{latest_model.model_version}\n'
                        f'Precision: {latest_model.precision:.4f}\n'
                        f'Recall: {latest_model.recall:.4f}\n'
                        f'AUC: {latest_model.auc:.4f}'
                    )
                )
            except:
                pass

        except Exception as e:
            self.stdout.write(self.style.ERROR(f'Error during detection: {str(e)}'))
            raise CommandError(str(e))

        self.stdout.write(self.style.SUCCESS('\nFraud detection completed successfully!'))
