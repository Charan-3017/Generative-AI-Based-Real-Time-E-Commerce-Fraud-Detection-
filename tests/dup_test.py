import os
import django
import pandas as pd
from datetime import datetime

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'Ecommers_Fraud_detection.settings')
django.setup()

from django.conf import settings
from users.views import calculate_risk_score, get_ip_details

# prepare user CSV
user_id = 1
user_csv = os.path.join(settings.MEDIA_ROOT, f'user_transactions_{user_id}.csv')
now = pd.Timestamp.utcnow()
rows = [
    {'amount': 5000.0, 'payment_method': 'credit_card', 'timestamp': (now - pd.Timedelta(seconds=30)).isoformat(), 'failed_attempts': 0}
]
# ensure media dir exists
os.makedirs(settings.MEDIA_ROOT, exist_ok=True)
df = pd.DataFrame(rows)
df.to_csv(user_csv, index=False)

# prepare data for incoming transaction (same amount & method within 1 minute)
data = {'amount': 5000.0, 'method': 'credit_card', 'location': 'IN', 'ip': '8.8.8.8', 'user_id': user_id, 'timestamp': now.isoformat()}
ip_details = get_ip_details(data['ip'])

result = calculate_risk_score(data, ip_details)
print('Risk result:')
print(result)

# show CSV content
print('\nCSV content:')
print(open(user_csv, 'r', encoding='utf-8').read())
