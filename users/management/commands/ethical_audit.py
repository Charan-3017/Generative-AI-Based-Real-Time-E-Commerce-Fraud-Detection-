"""
Django management command to perform ethical audit on fraud detection system
Usage: python manage.py ethical_audit
"""

from django.core.management.base import BaseCommand, CommandError
from django.utils import timezone
from users.models import Transaction, FraudDetectionModel, BiasAnalysisReport
from users.ethical_analysis import EthicalAudit
from users.predict import get_fraud_detection_system
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Command(BaseCommand):
    help = 'Perform ethical audit on fraud detection system (bias analysis, privacy checks)'

    def add_arguments(self, parser):
        parser.add_argument(
            '--save-results',
            action='store_true',
            help='Save audit results to database'
        )
        parser.add_argument(
            '--min-samples',
            type=int,
            default=100,
            help='Minimum number of transactions required for audit'
        )

    def handle(self, *args, **options):
        self.stdout.write(self.style.SUCCESS('Starting ethical audit...'))

        try:
            # Get processed transactions
            transactions = Transaction.objects.filter(processed_at__isnull=False)
            
            count = transactions.count()
            self.stdout.write(f'Found {count} processed transactions')

            if count < options['min_samples']:
                raise CommandError(
                    f'Not enough transactions for audit. Need at least {options["min_samples"]}, found {count}'
                )

            # Extract data
            self.stdout.write('Extracting prediction data...')
            
            y_true = np.array([t.is_fraud for t in transactions])
            y_pred = np.array([t.fraud_prediction for t in transactions])
            regions = np.array([t.region for t in transactions])
            
            # Get fraud detection system for models
            fraud_system = get_fraud_detection_system()
            
            # Perform audit
            self.stdout.write(self.style.WARNING('Running ethical audit...'))
            
            demographic_data = {
                'region': regions,
            }
            
            audit = EthicalAudit()
            audit_report = audit.audit_model(
                y_true, y_pred,
                demographic_data
            )
            
            # Print report
            self.stdout.write(self.style.SUCCESS('\n' + '='*60))
            self.stdout.write(self.style.SUCCESS('ETHICAL AUDIT RESULTS'))
            self.stdout.write(self.style.SUCCESS('='*60))
            
            audit.print_full_report()

            # Save to database if requested
            if options['save_results']:
                self.stdout.write('\nSaving audit results to database...')
                
                try:
                    active_model = FraudDetectionModel.objects.filter(is_active=True).latest('training_date')
                except:
                    self.stdout.write(self.style.WARNING('No active model found, creating new record...'))
                    active_model = FraudDetectionModel.objects.create(
                        model_type='hybrid',
                        model_version='1.0.0',
                        model_file_path='./fraud_models/',
                        training_date=timezone.now(),
                        training_samples=0,
                        fraud_samples=0,
                        legitimate_samples=0
                    )
                
                # Save bias analysis for each region
                for region in np.unique(regions):
                    region_mask = regions == region
                    region_y_true = y_true[region_mask]
                    region_y_pred = y_pred[region_mask]
                    
                    from sklearn.metrics import confusion_matrix
                    tn, fp, fn, tp = confusion_matrix(region_y_true, region_y_pred).ravel()
                    
                    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
                    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
                    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
                    
                    BiasAnalysisReport.objects.update_or_create(
                        model=active_model,
                        demographic_type='region',
                        demographic_group=region,
                        defaults={
                            'true_positive_rate': tpr,
                            'false_positive_rate': fpr,
                            'false_negative_rate': fnr,
                            'sample_count': len(region_y_true),
                            'fraud_count': np.sum(region_y_true),
                        }
                    )
                    
                    self.stdout.write(f'  Saved bias report for region {region}')

                self.stdout.write(self.style.SUCCESS('Audit results saved to database'))

            # Summary
            self.stdout.write(self.style.SUCCESS('\n' + '='*60))
            self.stdout.write(self.style.SUCCESS('AUDIT SUMMARY'))
            self.stdout.write(self.style.SUCCESS('='*60))
            
            summary = [
                f'Total Transactions Analyzed: {len(y_true)}',
                f'Fraud Detected: {np.sum(y_pred)} ({100*np.sum(y_pred)/len(y_pred):.2f}%)',
                f'Unique Regions: {len(np.unique(regions))}',
            ]
            
            for item in summary:
                self.stdout.write(self.style.SUCCESS(item))
            
            # Fairness assessment
            self.stdout.write(self.style.SUCCESS('\nFairness Assessment:'))
            
            fprs = {}
            for region in np.unique(regions):
                region_mask = regions == region
                region_y_true = y_true[region_mask]
                region_y_pred = y_pred[region_mask]
                
                from sklearn.metrics import confusion_matrix
                try:
                    tn, fp, fn, tp = confusion_matrix(region_y_true, region_y_pred).ravel()
                    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
                    fprs[region] = fpr
                except:
                    pass
            
            if len(fprs) > 1:
                max_diff = max(fprs.values()) - min(fprs.values())
                status = "✓ FAIR" if max_diff < 0.1 else "⚠ NEEDS ATTENTION" if max_diff < 0.2 else "✗ UNFAIR"
                self.stdout.write(f'  FPR Difference: {max_diff:.4f} - {status}')

        except Exception as e:
            self.stdout.write(self.style.ERROR(f'Error during audit: {str(e)}'))
            import traceback
            traceback.print_exc()
            raise CommandError(str(e))

        self.stdout.write(self.style.SUCCESS('\nEthical audit completed successfully!'))
