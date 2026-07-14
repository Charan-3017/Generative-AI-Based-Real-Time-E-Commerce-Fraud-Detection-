from django.test import Client
from django.utils import timezone
import json

client = Client()
# enable a session user id to simulate logged-in user
session = client.session
session['id'] = 6
session.save()

# prepare identical transaction data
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
    print('Risk 1 breakdown:', rs1['breakdown'] if rs1 else 'no risk_score in context')
except Exception as e:
    print('Could not read context:', e)

print('\nPosting second transaction (same)')
resp2 = client.post('/predict/', data)
print('Status:', resp2.status_code)
try:
    rs2 = resp2.context.get('risk_score')
    print('Risk 2 breakdown:', rs2['breakdown'] if rs2 else 'no risk_score in context')
except Exception as e:
    print('Could not read context:', e)

# print prediction text
try:
    print('\nPrediction 1:', resp1.context.get('prediction'))
    print('Prediction 2:', resp2.context.get('prediction'))
except Exception:
    pass

# show recent_transactions.csv tail
import os
recent = os.path.join('media','recent_transactions.csv')
if os.path.exists(recent):
    print('\nrecent_transactions.csv:')
    with open(recent,'r',encoding='utf-8') as f:
        print('\n'.join(f.read().splitlines()[-10:]))
else:
    print('\nNo recent_transactions.csv found')
