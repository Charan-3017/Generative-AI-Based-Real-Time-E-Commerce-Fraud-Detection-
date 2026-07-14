import csv
import random
from pathlib import Path

root = Path('media')
root.mkdir(exist_ok=True)

# Public-ish IP ranges for sample choice
ips = [
    '8.8.8.8', '8.8.4.4', '1.1.1.1', '34.120.0.1', '52.0.0.1',
    '104.16.0.1', '2606:4700:4700::1111', '216.58.214.46', '185.199.110.153', '13.35.1.1'
]
locations = ['IN', 'US', 'UK', 'CA', 'AU', 'DE', 'FR', 'JP', 'SG', 'AE']
frequencies = ['low', 'medium', 'high']

# Generate card dataset
card_rows = []
for i in range(100):
    amount = random.randint(100, 12000)
    card = ''.join(str(random.randint(0, 9)) for _ in range(16))
    location = random.choice(locations)
    ip = random.choice(ips)
    card_rows.append({'amount': amount, 'card_number': card, 'location': location, 'ip': ip})

with open(root / 'sample_batch_card_100.csv', 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=['amount', 'card_number', 'location', 'ip'])
    writer.writeheader()
    writer.writerows(card_rows)

# Generate UPI dataset
upi_rows = []
for i in range(100):
    amount = random.randint(50, 8000)
    txn = f"TXN{random.randint(100000, 999999)}"
    failed_pin = random.choice([0, 1, 2, 3])
    location = random.choice(locations)
    ip = random.choice(ips)
    upi_rows.append({'amount': amount, 'upi_txn': txn, 'failed_pin': failed_pin, 'location': location, 'ip': ip})

with open(root / 'sample_batch_upi_100.csv', 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=['amount', 'upi_txn', 'failed_pin', 'location', 'ip'])
    writer.writeheader()
    writer.writerows(upi_rows)

# Generate net banking dataset
nb_rows = []
for i in range(100):
    amount = random.randint(200, 15000)
    login_attempts = random.choice([1, 2, 3, 4, 5])
    device_change = random.choice(['yes', 'no'])
    beneficiary_added = random.choice(['yes', 'no'])
    otp_failures = random.choice([0, 1, 2, 3])
    location = random.choice(locations)
    ip = random.choice(ips)
    nb_rows.append({
        'amount': amount,
        'login_attempts': login_attempts,
        'device_change': device_change,
        'beneficiary_added': beneficiary_added,
        'otp_failures': otp_failures,
        'location': location,
        'ip': ip
    })

with open(root / 'sample_batch_net_banking_100.csv', 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=['amount', 'login_attempts', 'device_change', 'beneficiary_added', 'otp_failures', 'location', 'ip'])
    writer.writeheader()
    writer.writerows(nb_rows)

# Generate crypto dataset
crypto_rows = []
for i in range(100):
    amount = random.randint(1, 10000)
    wallet = '0x' + ''.join(random.choice('0123456789abcdef') for _ in range(40))
    txhash = '0x' + ''.join(random.choice('0123456789abcdef') for _ in range(64))
    gas_fee = round(random.uniform(0.0001, 0.05), 5)
    frequency = random.choice(frequencies)
    wallet_age = random.randint(5, 730)
    location = random.choice(locations)
    ip = random.choice(ips)
    crypto_rows.append({
        'amount': amount,
        'wallet_address': wallet,
        'transaction_hash': txhash,
        'gas_fee': gas_fee,
        'frequency': frequency,
        'wallet_age': wallet_age,
        'location': location,
        'ip': ip
    })

with open(root / 'sample_batch_crypto_100.csv', 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=['amount', 'wallet_address', 'transaction_hash', 'gas_fee', 'frequency', 'wallet_age', 'location', 'ip'])
    writer.writeheader()
    writer.writerows(crypto_rows)

print('Generated 4 sample files with 100 rows each in media/')
