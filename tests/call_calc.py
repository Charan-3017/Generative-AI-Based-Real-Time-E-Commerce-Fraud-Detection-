import os
import sys
from pathlib import Path
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'Ecommers_Fraud_detection.settings')
import django
django.setup()

from users.views import calculate_risk_score, get_ip_details
from django.utils import timezone

data = {
    'amount': 4567.0,
    'method': 'credit_card',
    'location': 'IN',
    'ip': '127.0.0.1',
    'user_id': 6,
    'timestamp': timezone.now().isoformat()
}

ip_details = get_ip_details(data['ip'])
res = calculate_risk_score(data, ip_details)
print('breakdown:')
print('\n'.join(res['breakdown']))
print('total_score', res['total_score'])
