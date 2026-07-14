import os
import sys
from pathlib import Path
# ensure project root is on sys.path
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'Ecommers_Fraud_detection.settings')
import django
django.setup()

from django.test import Client
from django.utils import timezone

client = Client()
# simulate logged-in user id 6 (exists in media/user_transactions_6.csv)
session = client.session
session['id'] = 6
session.save()

now = timezone.now().isoformat()
data = {
    'amount': '4567.0',
    'method': 'credit_card',
    'location': 'IN',
    'ip': '127.0.0.1',
    'timestamp': now,
}

print('Posting first transaction')
resp1 = client.post('/predict/', data)
print('Status:', resp1.status_code)
try:
    rs1 = resp1.context.get('risk_score')
    print('Risk 1 breakdown:')
    print('\n'.join(rs1['breakdown']) if rs1 and rs1.get('breakdown') else 'no breakdown')
except Exception as e:
    print('Could not read context:', e)

print('\nPosting second transaction (same)')
resp2 = client.post('/predict/', data)
print('Status:', resp2.status_code)
try:
    rs2 = resp2.context.get('risk_score')
    print('Risk 2 breakdown:')
    print('\n'.join(rs2['breakdown']) if rs2 and rs2.get('breakdown') else 'no breakdown')
except Exception as e:
    print('Could not read context:', e)

try:
    print('\nPrediction 1:', resp1.context.get('prediction'))
    print('Prediction 2:', resp2.context.get('prediction'))
except Exception:
    pass

# Show recent_transactions tail
recent = root / 'media' / 'recent_transactions.csv'
if recent.exists():
    print('\nrecent_transactions.csv tail:')
    with recent.open('r', encoding='utf-8') as f:
        lines = f.read().splitlines()
        for l in lines[-10:]:
            print(l)
else:
    print('\nNo recent_transactions.csv found')
