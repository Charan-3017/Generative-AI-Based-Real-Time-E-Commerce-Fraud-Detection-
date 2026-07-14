"""
Ethical Analysis and Bias Mitigation for Fraud Detection
Section VII: Ethical Considerations and Bias Analysis
Addresses privacy concerns, demographic bias, and fairness
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import confusion_matrix

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BiasDetector:
    """
    Detect and measure demographic bias in fraud detection models
    Based on Section VII.C: Ethical Considerations and Bias Analysis
    """
    
    def __init__(self):
        self.bias_metrics = {}
        
    def analyze_bias_by_demographic(self, y_true: np.ndarray,
                                   y_pred: np.ndarray,
                                   demographic_groups: np.ndarray,
                                   demographic_name: str = 'region') -> Dict:
        """
        Analyze model performance across demographic groups
        Similar to Table 5: Distribution of False Positive Rate
        
        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            demographic_groups: Demographic group IDs for each sample
            demographic_name: Name of demographic (e.g., 'region', 'ethnicity', 'age_group')
            
        Returns:
            Bias metrics by demographic
        """
        unique_groups = np.unique(demographic_groups)
        bias_analysis = {}
        
        logger.info(f"Analyzing bias by {demographic_name}")
        
        for group in unique_groups:
            group_mask = demographic_groups == group
            group_y_true = y_true[group_mask]
            group_y_pred = y_pred[group_mask]
            
            if len(group_y_true) == 0:
                continue
            
            # Calculate metrics
            tn, fp, fn, tp = confusion_matrix(group_y_true, group_y_pred).ravel()
            
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0  # False Positive Rate
            fnr = fn / (fn + tp) if (fn + tp) > 0 else 0  # False Negative Rate
            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0  # True Positive Rate
            
            bias_analysis[group] = {
                'false_positive_rate': fpr * 100,
                'false_negative_rate': fnr * 100,
                'true_positive_rate': tpr * 100,
                'sample_count': len(group_y_true),
                'fraud_count': np.sum(group_y_true),
            }
            
            logger.info(f"{demographic_name} {group}: FPR={fpr*100:.2f}%, TPR={tpr*100:.2f}%")
        
        self.bias_metrics[demographic_name] = bias_analysis
        return bias_analysis
    
    def calculate_equalized_odds_difference(self, bias_analysis: Dict) -> float:
        """
        Calculate equalized odds difference
        Measures fairness: difference in true positive rates across groups
        
        Lower is better (max 0 = perfectly fair)
        """
        tprs = [metrics['true_positive_rate'] for metrics in bias_analysis.values()]
        
        if len(tprs) < 2:
            return 0
        
        eod = max(tprs) - min(tprs)
        logger.info(f"Equalized Odds Difference: {eod:.2f}%")
        
        return eod
    
    def calculate_disparate_impact(self, bias_analysis: Dict) -> Dict:
        """
        Calculate disparate impact ratio for each demographic pair
        Ratio of FPR between groups (should be close to 1.0 for fairness)
        
        80% rule: ratio should be >= 0.8
        """
        fprs = {group: metrics['false_positive_rate'] 
               for group, metrics in bias_analysis.items()}
        
        disparate_impact = {}
        groups = list(fprs.keys())
        
        for i, group1 in enumerate(groups):
            for group2 in groups[i+1:]:
                if fprs[group2] > 0:
                    ratio = fprs[group1] / fprs[group2]
                    disparate_impact[f"{group1}_vs_{group2}"] = ratio
        
        logger.info(f"Disparate Impact Ratios: {disparate_impact}")
        return disparate_impact
    
    def generate_bias_report(self, bias_analysis: Dict, 
                            demographic_name: str = 'region') -> str:
        """Generate readable bias analysis report"""
        report = []
        report.append("\n" + "="*60)
        report.append(f"BIAS ANALYSIS REPORT - {demographic_name.upper()}")
        report.append("="*60)
        
        for group, metrics in bias_analysis.items():
            report.append(f"\n{demographic_name.upper()} {group}:")
            report.append(f"  False Positive Rate: {metrics['false_positive_rate']:.2f}%")
            report.append(f"  True Positive Rate:  {metrics['true_positive_rate']:.2f}%")
            report.append(f"  Samples: {metrics['sample_count']} (Fraud: {metrics['fraud_count']})")
        
        eod = self.calculate_equalized_odds_difference(bias_analysis)
        di = self.calculate_disparate_impact(bias_analysis)
        
        report.append(f"\nEqualized Odds Difference: {eod:.2f}%")
        report.append("Disparate Impact Ratios:")
        for pair, ratio in di.items():
            status = "✓ Fair" if ratio >= 0.8 else "✗ Unfair"
            report.append(f"  {pair}: {ratio:.3f} {status}")
        
        report.append("\n" + "="*60)
        
        return "\n".join(report)


class PrivacyProtector:
    """
    Privacy protection measures
    Section II: Ethical Concerns - Privacy in Data
    Implements GDPR and data protection compliance
    """
    
    def __init__(self):
        self.anonymization_log = []
        
    def anonymize_sensitive_columns(self, df: pd.DataFrame,
                                   sensitive_cols: List[str]) -> pd.DataFrame:
        """
        Anonymize sensitive columns
        
        Args:
            df: Input dataframe
            sensitive_cols: List of sensitive column names to anonymize
            
        Returns:
            Dataframe with anonymized columns
        """
        anonymized_df = df.copy()
        
        for col in sensitive_cols:
            if col in anonymized_df.columns:
                # Generate anonymous IDs
                unique_values = anonymized_df[col].unique()
                mapping = {val: f"{col}_ID_{i}" for i, val in enumerate(unique_values)}
                anonymized_df[col] = anonymized_df[col].map(mapping)
                
                self.anonymization_log.append({
                    'column': col,
                    'unique_values': len(unique_values),
                    'status': 'anonymized'
                })
                
                logger.info(f"Anonymized column '{col}': {len(unique_values)} unique values")
        
        return anonymized_df
    
    def add_differential_privacy_noise(self, data: np.ndarray,
                                      epsilon: float = 1.0) -> np.ndarray:
        """
        Add Laplace noise for differential privacy
        
        Args:
            data: Input data array
            epsilon: Privacy budget (smaller = more privacy, less accuracy)
            
        Returns:
            Data with differential privacy noise added
        """
        # Calculate sensitivity
        data_range = np.max(data) - np.min(data)
        scale = data_range / epsilon
        
        # Add Laplace noise
        noise = np.random.laplace(0, scale, size=data.shape)
        private_data = np.clip(data + noise, 0, 1)
        
        logger.info(f"Applied differential privacy: epsilon={epsilon}")
        
        return private_data
    
    def check_pii_exposure(self, df: pd.DataFrame, 
                          pii_patterns: Dict[str, str] = None) -> Dict:
        """
        Check for potential Personally Identifiable Information exposure
        
        Args:
            df: Input dataframe
            pii_patterns: Dict of column names and patterns to check
            
        Returns:
            Report of potential PII exposure
        """
        if pii_patterns is None:
            pii_patterns = {
                'email': r'^[^@]+@[^@]+$',
                'phone': r'^\d{10,}$',
                'ssn': r'^\d{9}$',
            }
        
        pii_report = {}
        
        for col in df.columns:
            if df[col].dtype == 'object':
                unique_vals = df[col].nunique()
                if unique_vals > len(df) * 0.9:  # Mostly unique values
                    pii_report[col] = {
                        'risk': 'HIGH',
                        'reason': 'High cardinality - likely PII',
                        'unique_ratio': unique_vals / len(df)
                    }
                    logger.warning(f"Column '{col}' has high cardinality: {unique_vals}/{len(df)}")
        
        return pii_report
    
    def generate_privacy_report(self) -> str:
        """Generate privacy protection report"""
        report = []
        report.append("\n" + "="*60)
        report.append("PRIVACY PROTECTION REPORT")
        report.append("="*60)
        
        report.append(f"\nAnonymization Operations: {len(self.anonymization_log)}")
        for op in self.anonymization_log:
            report.append(f"  - {op['column']}: {op['unique_values']} values anonymized")
        
        report.append("\n" + "="*60)
        
        return "\n".join(report)


class FairnessAnalyzer:
    """
    Analyze and ensure fairness in fraud detection
    Section VII: Discussion - Ethical Considerations
    """
    
    def __init__(self):
        self.fairness_metrics = {}
        
    def calculate_false_positive_parity(self, y_true: np.ndarray,
                                       y_pred: np.ndarray,
                                       groups: np.ndarray) -> Dict:
        """
        Check if False Positive Rates are equitable across demographic groups
        Similar to Table 5 in research paper
        """
        fpr_by_group = {}
        
        for group in np.unique(groups):
            group_mask = groups == group
            group_y_true = y_true[group_mask]
            group_y_pred = y_pred[group_mask]
            
            # FPR = FP / (FP + TN)
            tn, fp, _, _ = confusion_matrix(group_y_true, group_y_pred).ravel()
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
            
            fpr_by_group[group] = fpr
            logger.info(f"Group {group} - False Positive Rate: {fpr*100:.2f}%")
        
        self.fairness_metrics['fpr_parity'] = fpr_by_group
        return fpr_by_group
    
    def calculate_equal_opportunity(self, y_true: np.ndarray,
                                   y_pred: np.ndarray,
                                   groups: np.ndarray) -> Dict:
        """
        Check if True Positive Rates are equal across groups
        All groups should have similar ability to be detected as fraud
        """
        tpr_by_group = {}
        
        for group in np.unique(groups):
            group_mask = groups == group
            group_y_true = y_true[group_mask]
            group_y_pred = y_pred[group_mask]
            
            # TPR = TP / (TP + FN)
            _, _, fn, tp = confusion_matrix(group_y_true, group_y_pred).ravel()
            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
            
            tpr_by_group[group] = tpr
            logger.info(f"Group {group} - True Positive Rate: {tpr*100:.2f}%")
        
        self.fairness_metrics['equal_opportunity'] = tpr_by_group
        return tpr_by_group
    
    def generate_fairness_report(self) -> str:
        """Generate comprehensive fairness report"""
        report = []
        report.append("\n" + "="*60)
        report.append("FAIRNESS ANALYSIS REPORT")
        report.append("="*60)
        
        for metric_name, metric_values in self.fairness_metrics.items():
            report.append(f"\n{metric_name.upper()}:")
            for group, value in metric_values.items():
                report.append(f"  Group {group}: {value*100:.2f}%")
        
        report.append("\n" + "="*60)
        
        return "\n".join(report)


class EthicalAudit:
    """
    Comprehensive ethical audit of fraud detection system
    """
    
    def __init__(self):
        self.bias_detector = BiasDetector()
        self.privacy_protector = PrivacyProtector()
        self.fairness_analyzer = FairnessAnalyzer()
        
    def audit_model(self, y_true: np.ndarray,
                   y_pred: np.ndarray,
                   demographic_data: Dict[str, np.ndarray],
                   raw_data: pd.DataFrame = None) -> Dict:
        """
        Perform comprehensive ethical audit
        
        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            demographic_data: Dict of demographic arrays
            raw_data: Raw dataframe for privacy checks
            
        Returns:
            Audit report
        """
        audit_report = {}
        
        # Bias analysis
        logger.info("=== BIAS ANALYSIS ===")
        for demo_name, demo_values in demographic_data.items():
            bias_analysis = self.bias_detector.analyze_bias_by_demographic(
                y_true, y_pred, demo_values, demographic_name=demo_name
            )
            audit_report[f"bias_{demo_name}"] = bias_analysis
        
        # Privacy checks
        logger.info("=== PRIVACY ANALYSIS ===")
        if raw_data is not None:
            pii_report = self.privacy_protector.check_pii_exposure(raw_data)
            audit_report['pii_exposure'] = pii_report
        
        # Fairness analysis
        logger.info("=== FAIRNESS ANALYSIS ===")
        for demo_name, demo_values in demographic_data.items():
            fpr = self.fairness_analyzer.calculate_false_positive_parity(
                y_true, y_pred, demo_values
            )
            audit_report[f"fairness_{demo_name}"] = fpr
        
        return audit_report
    
    def print_full_report(self):
        """Print comprehensive audit report"""
        print("\n" + "="*60)
        print("COMPLETE ETHICAL AUDIT REPORT")
        print("="*60)
        
        print(self.bias_detector.generate_bias_report(
            self.bias_detector.bias_metrics.get('region', {})
        ))
        
        print(self.privacy_protector.generate_privacy_report())
        print(self.fairness_analyzer.generate_fairness_report())
