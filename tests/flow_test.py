import os, sys
from pathlib import Path
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'Ecommers_Fraud_detection.settings')
import django
django.setup()

from django.test import Client
from django.utils import timezone
from users.views import calculate_risk_score, get_ip_details

client = Client()
session = client.session
session['id'] = 6
session.save()

now1 = timezone.now().isoformat()
data1 = {'amount':'4567.0','method':'credit_card','location':'IN','ip':'127.0.0.1','timestamp':now1}
print('Posting first')
client.post('/predict/', data1)

# Now prepare second submission a few seconds later
now2 = (timezone.now()).isoformat()
data2 = {'amount':4567.0,'method':'credit_card','location':'IN','ip':'127.0.0.1','user_id':6,'timestamp':now2}
ipd = get_ip_details(data2['ip'])
import pandas as pd
user_csv = os.path.join(os.path.dirname(__file__), '..', 'media', 'user_transactions_6.csv')
user_csv = os.path.normpath(user_csv)
if os.path.exists(user_csv):
    dfu = pd.read_csv(user_csv)
    print('\nLast row in per-user CSV:')
    print(dfu.tail(3))

res = calculate_risk_score(data2, ipd)
print('Breakdown after first persisted (second analyze):')
for b in res['breakdown']:
    print('-', b)
print('Total:', res['total_score'])
