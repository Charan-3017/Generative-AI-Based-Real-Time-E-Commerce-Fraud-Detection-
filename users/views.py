# project: genai_fraud_detection
# app: genai_app

import os
import io
import base64
import json
import pandas as pd
import plotly.express as px
from plotly.utils import PlotlyJSONEncoder
from django.shortcuts import render, redirect
from django.contrib import messages
from django.conf import settings
from django.contrib.auth.decorators import login_required
from django.core.mail import send_mail
from .forms import UserRegistrationForm
from .models import UserRegistrationModel
import google.generativeai as genai
from dotenv import load_dotenv
from datetime import datetime, timedelta

load_dotenv()

def get_user_email(user_id):
    try:
        return UserRegistrationModel.objects.filter(id=user_id).values_list('email', flat=True).first()
    except Exception:
        return None


def build_alert_email_body(risk_score, upi_info, ip_details, data):
    sender = upi_info.get('sender', 'N/A') if isinstance(upi_info, dict) else 'N/A'
    receiver = upi_info.get('receiver', 'N/A') if isinstance(upi_info, dict) else 'N/A'
    country = ip_details.get('owner_info', {}).get('country', 'N/A')
    city = ip_details.get('owner_info', {}).get('city', 'N/A')
    ip_addr = ip_details.get('ip_address', data.get('ip', 'N/A'))

    lines = [
        'Dear Sir/Madam,',
        '',
        'We have detected a potentially suspicious transaction on your account.',
        '',
        '🔍 Transaction Status: Fraud Detected',
        '📊 Risk Level: Very High',
        '',
        'Our system identified unusual activity that may indicate unauthorized access or fraudulent behavior.',
        '',
        'Transaction details:',
        f'- Risk Score: {risk_score.get("total_score", "N/A")}',
        f'- Sender UPI ID: {sender}',
        f'- Receiver UPI ID: {receiver}',
        f'- Location: {country}, {city}',
        f'- IP Address: {ip_addr}',
        '',
        'If you did NOT perform this transaction, we strongly recommend that you take the following actions immediately:',
        '',
        '• Change your account password',
        '• Review your recent account activity',
        '• Enable two-factor authentication (2FA)',
        '• Contact customer support for further assistance',
        '',
        'If this transaction was performed by you, no further action is required.',
        '',
        'Your security and privacy are very important to us, and we continuously monitor for suspicious activities to help keep your account safe.',
        '',
        'Thank you for your attention to this matter.',
        '',
        'Best regards,',
        'Fraud Detection Security Team',
        'Automated Alert System',
    ]
    return '\n'.join(lines)

# 🚫 Temporary local fallback logic instead of missing utils modules

def train_gan(df):
    return "✅ GAN training completed (mock)"

def train_vae(df):
    return "✅ VAE training completed (mock)"

def train_hybrid(df):
    return "✅ Hybrid model training completed (mock)"

def train_classifier(df):
    return "✅ Classifier trained (mock)"

def get_ip_details(ip):
    """
    Fetch comprehensive IP lookup details using multiple APIs.
    Optimized with caching for better performance.
    """
    import requests
    from django.core.cache import cache

    # Check cache first
    cache_key = f'ip_details_{ip}'
    cached_result = cache.get(cache_key)
    if cached_result:
        return cached_result
    
    ip_details = {
        'ip_address': ip,
        'icmp_ping': f"{ip} - Ping status not available via API",
        'network_owner': 'N/A',
        'asn': 'N/A',
        'network': 'N/A',
        'assigned': 'N/A',
        'continent': 'N/A',
        'is_vpn_proxy': False,
        'vpn_proxy_details': 'N/A',
        'owner_info': {
            'ip_address': ip,
            'abuse_mailbox': 'N/A',
            'address': ['N/A'],
            'country': 'N/A',
            'city': 'N/A',
            'created': ['N/A'],
            'email': ['N/A'],
            'origin': 'N/A',
            'role': ['N/A'],
            'status': 'N/A'
        },
        'reverse_dns': {
            'name': 'N/A',
            'company_website': 'N/A',
            'tld': 'N/A',
            'registrars': 'N/A'
        },
        'geolocation': {
            'location': 'N/A',
            'coordinates': 'N/A'
        }
    }
    
    try:
        # Try ipinfo.io first for basic info
        response = requests.get(f'https://ipinfo.io/{ip}/json', timeout=10)
        if response.status_code == 200:
            data = response.json()
            ip_details.update({
                'ip_address': data.get('ip', ip),
                'network_owner': data.get('org', 'N/A'),
                'asn': data.get('org', 'N/A').split(' ')[0] if data.get('org') else 'N/A',
                'continent': 'N/A',  # Will be determined from country
                'is_vpn_proxy': False,  # Basic detection based on known patterns
                'vpn_proxy_details': 'N/A',
                'owner_info': {
                    'ip_address': data.get('ip', ip),
                    'abuse_mailbox': 'N/A',
                    'address': [data.get('city', ''), data.get('region', ''), data.get('country', '')],
                    'country': data.get('country', 'N/A'),
                    'city': data.get('city', 'N/A'),
                    'created': ['N/A'],
                    'email': ['N/A'],
                    'origin': data.get('org', 'N/A').split(' ')[0] if data.get('org') else 'N/A',
                    'role': ['N/A'],
                    'status': 'N/A'
                },
                'reverse_dns': {
                    'name': data.get('hostname', 'N/A'),
                    'company_website': 'N/A',
                    'tld': 'N/A',  # Will be updated below
                    'registrars': 'N/A'
                },
                'geolocation': {
                    'location': f"{data.get('city', 'N/A')}, {data.get('region', 'N/A')}, {data.get('country', 'N/A')}",
                    'coordinates': data.get('loc', 'N/A')
                }
            })
            
            # Determine continent from country
            country = data.get('country', '').upper()
            continent_map = {
                'NA': ['US', 'CA', 'MX'],  # North America
                'SA': ['BR', 'AR', 'CO', 'PE', 'VE'],  # South America
                'EU': ['GB', 'DE', 'FR', 'IT', 'ES', 'NL', 'BE', 'CH', 'AT', 'SE', 'NO', 'DK', 'FI', 'PL', 'CZ', 'HU', 'RO', 'BG', 'GR', 'PT', 'IE', 'LU', 'MT', 'CY', 'SI', 'SK', 'EE', 'LV', 'LT'],  # Europe
                'AS': ['CN', 'IN', 'JP', 'KR', 'SG', 'HK', 'TW', 'TH', 'MY', 'ID', 'PH', 'VN', 'PK', 'BD', 'LK', 'NP', 'MM', 'KH', 'LA', 'BN'],  # Asia
                'AF': ['ZA', 'NG', 'EG', 'KE', 'MA', 'TN', 'GH', 'ET', 'DZ', 'UG', 'TZ', 'SD', 'AO', 'MZ', 'ZW', 'BW', 'NA', 'ZM', 'RW', 'BJ'],  # Africa
                'OC': ['AU', 'NZ', 'FJ', 'PG', 'SB']  # Oceania
            }
            
            for continent, countries in continent_map.items():
                if country in countries:
                    ip_details['continent'] = continent
                    break
            
            # Basic VPN/Proxy detection
            hostname = data.get('hostname', '')
            org = data.get('org', '').lower()
            
            # Check for known VPN/Proxy indicators
            vpn_indicators = [
                'vpn', 'proxy', 'tor', 'anonymizer', 'nordvpn', 'expressvpn', 
                'surfshark', 'private internet access', 'pia', 'mullvad',
                'protonvpn', 'ivacy', 'purevpn', 'hidemyass', 'hma'
            ]
            
            is_vpn = any(indicator in hostname.lower() or indicator in org for indicator in vpn_indicators)
            
            # Check for residential proxy patterns (common in proxy services)
            if not is_vpn and hostname:
                # Many residential proxies have generic hostnames
                if hostname.count('.') <= 1 or any(x in hostname.lower() for x in ['static', 'dynamic', 'dhcp', 'broadband', 'residential']):
                    is_vpn = True
                    ip_details['vpn_proxy_details'] = 'Potential residential proxy detected'
            
            if is_vpn:
                ip_details['is_vpn_proxy'] = True
                ip_details['vpn_proxy_details'] = f'VPN/Proxy detected via hostname/org analysis: {hostname or org}'
            
            # Extract TLD from hostname if available
            if hostname and hostname != 'N/A':
                try:
                    # Get the last part after the last dot
                    parts = hostname.split('.')
                    if len(parts) > 1:
                        tld = parts[-1].upper()
                        ip_details['reverse_dns']['tld'] = f"{tld} (Generic TLD for IT and Network oriented sites)" if tld in ['NET', 'ORG', 'COM'] else f"{tld} (Country Code TLD)" if len(tld) == 2 else f"{tld} (Top Level Domain)"
                        
                        # Try to extract company website from hostname
                        if len(parts) >= 2:
                            domain = '.'.join(parts[-2:])  # Get domain.tld
                            ip_details['reverse_dns']['company_website'] = f"https://{domain}"
                except:
                    pass
        
        # Try ipapi.com for additional details
        try:
            response2 = requests.get(f'http://ip-api.com/json/{ip}', timeout=10)
            if response2.status_code == 200:
                data2 = response2.json()
                if data2.get('status') == 'success':
                    # Update with additional info from ipapi
                    if not ip_details['reverse_dns']['name'] or ip_details['reverse_dns']['name'] == 'N/A':
                        ip_details['reverse_dns']['name'] = 'N/A'  # ipapi doesn't provide hostname
                    
                    # Update geolocation if more detailed
                    if data2.get('city') and data2.get('regionName'):
                        ip_details['geolocation']['location'] = f"{data2.get('city', '')}, {data2.get('regionName', '')}, {data2.get('country', '')}"
                        ip_details['geolocation']['coordinates'] = f"{data2.get('lat', 'N/A')},{data2.get('lon', 'N/A')}"
                    
                    # Update ASN if available
                    if data2.get('as') and ip_details['asn'] == 'N/A':
                        ip_details['asn'] = data2.get('as').split(' ')[0]
                        ip_details['network_owner'] = data2.get('as', ip_details['network_owner'])
                        ip_details['owner_info']['origin'] = data2.get('as').split(' ')[0]
                    
                    # Update country
                    if data2.get('country'):
                        ip_details['owner_info']['country'] = data2.get('country')
                        
        except Exception as e2:
            pass  # Continue with ipinfo data
        
        # Try to get WHOIS-like data for more details (limited free options)
        try:
            # Use ipwhois for additional network info
            from ipwhois import IPWhois
            obj = IPWhois(ip)
            whois_data = obj.lookup_rdap()
            
            if whois_data:
                network_data = whois_data.get('network', {})
                ip_details['network'] = network_data.get('cidr', 'N/A')
                ip_details['assigned'] = network_data.get('created', 'N/A')
                
                # Update owner info
                entities = whois_data.get('entities', [])
                if entities:
                    entity_data = whois_data.get('objects', {}).get(entities[0], {})
                    contact_data = entity_data.get('contact', {})
                    
                    if contact_data.get('email'):
                        # Handle nested email structures
                        emails = []
                        if isinstance(contact_data['email'], list):
                            for email_item in contact_data['email']:
                                if isinstance(email_item, list):
                                    for sub_item in email_item:
                                        if isinstance(sub_item, dict) and 'value' in sub_item:
                                            emails.append(sub_item['value'])
                                        elif isinstance(sub_item, str):
                                            emails.append(sub_item)
                                elif isinstance(email_item, dict) and 'value' in email_item:
                                    emails.append(email_item['value'])
                                elif isinstance(email_item, str):
                                    emails.append(email_item)
                        elif isinstance(contact_data['email'], dict) and 'value' in contact_data['email']:
                            emails.append(contact_data['email']['value'])
                        elif isinstance(contact_data['email'], str):
                            emails.append(contact_data['email'])
                        ip_details['owner_info']['email'] = emails if emails else ['N/A']
                    
                    if contact_data.get('address'):
                        address_list = []
                        address = contact_data['address']
                        if isinstance(address, list):
                            for addr in address:
                                if isinstance(addr, dict):
                                    # Handle structured address
                                    addr_parts = []
                                    if addr.get('value'):
                                        addr_parts.append(addr['value'])
                                    if addr.get('city'):
                                        addr_parts.append(addr['city'])
                                    if addr.get('country'):
                                        addr_parts.append(addr['country'])
                                    if addr_parts:
                                        address_list.append(', '.join(addr_parts))
                                    else:
                                        address_list.append(str(addr))
                                else:
                                    address_list.append(str(addr))
                        elif isinstance(address, dict):
                            # Single address dict
                            addr_parts = []
                            if address.get('value'):
                                addr_parts.append(address['value'])
                            if address.get('city'):
                                addr_parts.append(address['city'])
                            if address.get('country'):
                                addr_parts.append(address['country'])
                            if addr_parts:
                                address_list.append(', '.join(addr_parts))
                            else:
                                address_list.append(str(address))
                        else:
                            address_list.append(str(address))
                        ip_details['owner_info']['address'] = address_list if address_list else ['N/A']
                    
                # Update owner info
                entities = whois_data.get('entities', [])
                if entities:
                    entity_data = whois_data.get('objects', {}).get(entities[0], {})
                    contact_data = entity_data.get('contact', {})

                    # Extract role information
                    roles = []
                    if entity_data.get('roles'):
                        roles = entity_data['roles']
                    elif entity_data.get('role'):
                        roles = [entity_data['role']] if isinstance(entity_data['role'], str) else entity_data['role']
                    ip_details['owner_info']['role'] = roles if roles else ['N/A']

                    # Extract status information
                    status = entity_data.get('status')
                    if status:
                        if isinstance(status, list):
                            ip_details['owner_info']['status'] = ', '.join(status)
                        else:
                            ip_details['owner_info']['status'] = str(status)
                    else:
                        ip_details['owner_info']['status'] = 'N/A'
                    
                    # Try to extract registrar information
                    if 'registrar' in str(entity_data).lower() or 'ripe' in str(entity_data).lower():
                        ip_details['reverse_dns']['registrars'] = 'RIPE NCC' if 'ripe' in str(entity_data).lower() else 'Regional Internet Registry'
                    
        except ImportError:
            # ipwhois not available, skip WHOIS lookup
            pass
        except Exception as e3:
            pass  # Continue without WHOIS data
            
    except Exception as e:
        # If all APIs fail, return basic info
        pass
    
    # Cache the result for 1 hour (3600 seconds)
    cache.set(cache_key, ip_details, 3600)
    return ip_details

def calculate_risk_score(data, ip_details):
    """
    Calculate risk score based on transaction details and IP information.
    Updated rules for comprehensive fraud detection.
    Returns a dictionary with score breakdown and total.
    """
    score = 0
    breakdown = []

    # Extract user information from transaction data
    user_country = data.get('location', '').upper()
    user_city = data.get('city', '').upper() if data.get('city') else ''  # Assume city might be provided
    amount = float(data.get('amount', 0))
    method = data.get('method', '').lower()

    # Extract IP information
    ip_country = ip_details.get('owner_info', {}).get('country', '').upper()
    ip_city = ip_details.get('owner_info', {}).get('city', '').upper()
    ip_continent = ip_details.get('continent', 'N/A')
    is_vpn_proxy = ip_details.get('is_vpn_proxy', False)

    # Country code to continent mapping for user location
    user_continent = 'N/A'
    if user_country:
        continent_map = {
            'NA': ['US', 'CA', 'MX', 'UNITED STATES', 'CANADA', 'MEXICO'],
            'SA': ['BR', 'AR', 'CO', 'PE', 'VE', 'BRAZIL', 'ARGENTINA', 'COLOMBIA', 'PERU', 'VENEZUELA'],
            'EU': ['GB', 'DE', 'FR', 'IT', 'ES', 'NL', 'BE', 'CH', 'AT', 'SE', 'NO', 'DK', 'FI', 'PL', 'CZ', 'HU', 'RO', 'BG', 'GR', 'PT', 'IE', 'LU', 'MT', 'CY', 'SI', 'SK', 'EE', 'LV', 'LT', 'UNITED KINGDOM', 'GERMANY', 'FRANCE', 'ITALY', 'SPAIN'],
            'AS': ['CN', 'IN', 'JP', 'KR', 'SG', 'HK', 'TW', 'TH', 'MY', 'ID', 'PH', 'VN', 'PK', 'BD', 'LK', 'NP', 'MM', 'KH', 'LA', 'BN', 'CHINA', 'INDIA', 'JAPAN', 'KOREA', 'SINGAPORE'],
            'AF': ['ZA', 'NG', 'EG', 'KE', 'MA', 'TN', 'GH', 'ET', 'DZ', 'UG', 'TZ', 'SD', 'AO', 'MZ', 'ZW', 'BW', 'NA', 'ZM', 'RW', 'BJ', 'SOUTH AFRICA', 'NIGERIA', 'EGYPT', 'KENYA'],
            'OC': ['AU', 'NZ', 'FJ', 'PG', 'SB', 'AUSTRALIA', 'NEW ZEALAND']
        }

        for continent, countries in continent_map.items():
            if user_country in countries:
                user_continent = continent
                break

    # Rule 1: IP & user country mismatch (+40)
    if user_country and ip_country and user_country != ip_country:
        # Simple country code matching
        country_mapping = {
            'US': 'UNITED STATES',
            'USA': 'UNITED STATES',
            'IN': 'INDIA',
            'INDIA': 'INDIA',
            'CN': 'CHINA',
            'CHINA': 'CHINA',
            'UK': 'UNITED KINGDOM',
            'GB': 'UNITED KINGDOM'
        }

        mapped_user_country = country_mapping.get(user_country, user_country)
        mapped_ip_country = country_mapping.get(ip_country, ip_country)

        if mapped_user_country != mapped_ip_country:
            score += 40
            breakdown.append(f"IP & user country mismatch ({ip_country} vs {user_country}) (+40)")

    # Rule 2: IP & user city mismatch (+20)
    if user_city and ip_city and user_city != ip_city:
        score += 20
        breakdown.append(f"IP & user city mismatch ({ip_city} vs {user_city}) (+20)")

    # Rule 3: IP from different continent (+50)
    if user_continent != 'N/A' and ip_continent != 'N/A' and user_continent != ip_continent:
        score += 50
        breakdown.append(f"IP from different continent ({ip_continent} vs {user_continent}) (+50)")

    # Rule 4: IP detected as VPN / Proxy (+40)
    if is_vpn_proxy:
        score += 40
        breakdown.append(f"IP detected as VPN/Proxy ({ip_details.get('vpn_proxy_details', 'Unknown')}) (+40)")

    # Rule 5: IP in blacklisted country (+30)
    blacklisted_countries = ['CN', 'RU', 'IR', 'KP', 'SY', 'VE', 'CU', 'CHINA', 'RUSSIA', 'IRAN', 'NORTH KOREA', 'SYRIA', 'VENEZUELA', 'CUBA']
    if ip_country in blacklisted_countries or any(country in ip_country for country in blacklisted_countries):
        score += 30
        breakdown.append(f"IP in blacklisted country ({ip_country}) (+30)")

    # Rule 6: IP used by many users (+25)
    # This would require database lookup in production
    # For now, implement basic heuristic based on IP patterns
    ip_address = ip_details.get('ip_address', '')

    # Check for known shared/residential IP patterns
    if ip_address:
        # Common patterns for shared hosting/residential IPs
        shared_ip_indicators = [
            ip_address.startswith(('192.168.', '10.', '172.')),  # Private ranges (unusual for external)
            len(ip_address.split('.')) == 4 and ip_address.split('.')[3] in ['1', '254'],  # Gateway IPs
            'static' in ip_details.get('reverse_dns', {}).get('name', '').lower(),
            'dynamic' in ip_details.get('reverse_dns', {}).get('name', '').lower(),
        ]

        if any(shared_ip_indicators):
            score += 25
            breakdown.append("IP used by many users (shared/residential IP pattern) (+25)")

    # Additional rules (keeping some from original system)

    # Amount-based rules
    # Tiered high amounts: >100,000 => +50, elif >50,000 => +30
    if amount > 100000:
        score += 50
        breakdown.append(f"Very high transaction amount (₹{amount:,.0f}) (+50)")
    elif amount > 50000:
        score += 30
        breakdown.append(f"High transaction amount (₹{amount:,.0f}) (+30)")

    # User history based checks (optional): look for `history` list in `data`
    # or a per-user CSV at MEDIA_ROOT/user_transactions_<id>.csv
    user_history = data.get('history') if isinstance(data.get('history'), (list, tuple)) else None
    user_payment_history = data.get('payment_history') if isinstance(data.get('payment_history'), (list, tuple)) else None
    failed_attempts_reported = int(data.get('failed_attempts', 0)) if data.get('failed_attempts') is not None else 0

    try:
        df_hist = None
        if data.get('user_id'):
            user_csv = os.path.join(settings.MEDIA_ROOT, f"user_transactions_{data.get('user_id')}.csv")
            if os.path.exists(user_csv):
                df_hist = pd.read_csv(user_csv)
        # If no per-user history, fall back to recent global transactions filtered by IP
        if (df_hist is None or df_hist.empty) and data.get('ip'):
            recent_csv = os.path.join(settings.MEDIA_ROOT, 'recent_transactions.csv')
            if os.path.exists(recent_csv):
                df_recent = pd.read_csv(recent_csv)
                # filter by IP if column exists
                if 'ip' in df_recent.columns:
                    df_filtered = df_recent[df_recent['ip'].astype(str) == str(data.get('ip'))]
                    if not df_filtered.empty:
                        df_hist = df_filtered.copy()
                # populate amount history if not already provided
                if df_hist is not None and not user_history and 'amount' in df_hist.columns:
                    user_history = df_hist['amount'].dropna().astype(float).tolist()
                # populate payment method history
                if df_hist is not None and not user_payment_history and 'payment_method' in df_hist.columns:
                    user_payment_history = df_hist['payment_method'].dropna().astype(str).str.lower().tolist()
                # count failed attempts from history if column exists
                if df_hist is not None and df_hist.columns.str.contains('failed', case=False).any():
                    # look for a column like 'failed_attempts' or similar
                    failed_cols = [c for c in df_hist.columns if 'failed' in c.lower()]
                    total_failed = 0
                    for c in failed_cols:
                        try:
                            total_failed += int(df_hist[c].fillna(0).astype(int).sum())
                        except Exception:
                            pass
                    if total_failed > 0:
                        failed_attempts_reported = max(failed_attempts_reported, total_failed)
                # parse timestamps for last-use checks (if present)
                payment_last_used = None
                if df_hist is not None and 'payment_method' in df_hist.columns and ('timestamp' in df_hist.columns or 'date' in df_hist.columns):
                    time_col = 'timestamp' if 'timestamp' in df_hist.columns else 'date'
                    try:
                        df_hist[time_col] = pd.to_datetime(df_hist[time_col], errors='coerce')
                        # find latest date for the current method
                        pmask = df_hist['payment_method'].astype(str).str.lower() == method
                        recent = df_hist.loc[pmask & df_hist[time_col].notna()]
                        if not recent.empty:
                            payment_last_used = recent[time_col].max()
                    except Exception:
                        payment_last_used = None
                # attach payment_last_used to data for later checks
                data['_payment_last_used'] = payment_last_used
                # Quick check: compare last transaction row to detect immediate duplicate (robust for UI double-submit)
                try:
                    if df_hist is not None and not df_hist.empty and 'amount' in df_hist.columns and 'payment_method' in df_hist.columns:
                        last_row = df_hist.dropna(subset=['amount','payment_method']).iloc[-1]
                        try:
                            last_amt = float(last_row['amount'])
                        except Exception:
                            last_amt = None
                        last_pm = str(last_row['payment_method']).lower()
                        last_ts = None
                        if ('time_col' in locals()) and time_col in df_hist.columns:
                            try:
                                last_ts = pd.to_datetime(last_row[time_col], errors='coerce')
                            except Exception:
                                last_ts = None
                        if last_amt is not None and last_amt == float(amount) and last_pm == method:
                            # if timestamp available, ensure within 60s; otherwise treat as duplicate
                            is_dup = True
                            if last_ts is not None:
                                try:
                                    curr_ts = pd.to_datetime(data.get('timestamp', datetime.utcnow().isoformat()), errors='coerce')
                                    if (curr_ts - last_ts) > pd.Timedelta(seconds=60):
                                        is_dup = False
                                except Exception:
                                    pass
                            if is_dup:
                                data['_duplicate_count_1min'] = data.get('_duplicate_count_1min', 0) + 1
                                try:
                                    dbg = os.path.join(settings.MEDIA_ROOT, 'debug_duplicates.log')
                                    with open(dbg, 'a', encoding='utf-8') as df:
                                        df.write(f"{datetime.utcnow().isoformat()} | QUICKCHECK user_id={data.get('user_id')} ip={data.get('ip')} last_amt={last_amt} method={last_pm} last_ts={last_ts}\n")
                                except Exception:
                                    pass
                except Exception:
                    pass
                # parse transaction timestamps to derive behavior metrics
                tx_time_col = None
                if 'timestamp' in df_hist.columns:
                    tx_time_col = 'timestamp'
                elif 'date' in df_hist.columns:
                    tx_time_col = 'date'
                if tx_time_col:
                    try:
                        df_hist[tx_time_col] = pd.to_datetime(df_hist[tx_time_col], errors='coerce')
                        times = df_hist[tx_time_col].dropna().sort_values()
                        data['_last_tx_time'] = times.max() if not times.empty else None
                        data['_prev_tx_time'] = times.iloc[-2] if len(times) >= 2 else None
                        # compute count of transactions in recent short window (10 minutes)
                        try:
                            current_ts = pd.to_datetime(data.get('timestamp', datetime.utcnow().isoformat()), errors='coerce')
                            window_start = current_ts - pd.Timedelta(minutes=10)
                            recent_count = int((times >= window_start).sum())
                            data['_recent_count_10min'] = recent_count
                            # detect duplicate/same transactions within 1 minute (amount + method)
                            try:
                                dup_window_start = current_ts - pd.Timedelta(seconds=60)
                                amt_col = None
                                if 'amount' in df_hist.columns:
                                    amt_col = df_hist['amount'].astype(float)
                                pm_col = df_hist['payment_method'].astype(str).str.lower() if 'payment_method' in df_hist.columns else None
                                time_mask = (df_hist[tx_time_col] >= dup_window_start) & (df_hist[tx_time_col] < current_ts)
                                dup_mask = pd.Series([False] * len(df_hist))
                                if amt_col is not None and pm_col is not None:
                                    try:
                                        dup_mask = time_mask & (amt_col == float(amount)) & (pm_col == method)
                                    except Exception:
                                        dup_mask = time_mask & (amt_col.round(2) == round(float(amount), 2)) & (pm_col == method)
                                dup_count = int(dup_mask.sum())
                                data['_duplicate_count_1min'] = dup_count
                                # debug log
                                try:
                                    dbg = os.path.join(settings.MEDIA_ROOT, 'debug_duplicates.log')
                                    with open(dbg, 'a', encoding='utf-8') as df:
                                        df.write(f"{datetime.utcnow().isoformat()} | user_id={data.get('user_id')} ip={data.get('ip')} dup_count={dup_count} source={user_csv if 'user_csv' in locals() else 'recent_transactions.csv'}\n")
                                except Exception:
                                    pass
                            except Exception:
                                data['_duplicate_count_1min'] = 0
                        except Exception:
                            data['_recent_count_10min'] = 0
                    except Exception:
                        data['_last_tx_time'] = None
                        data['_prev_tx_time'] = None
                        data['_recent_count_10min'] = 0
                # --- Location history extraction ---
                try:
                    prev_coords = None
                    # common coordinate columns we may have persisted
                    if df_hist is not None:
                        if 'ip_coordinates' in df_hist.columns:
                            try:
                                last_coord = str(df_hist['ip_coordinates'].dropna().astype(str).iloc[-1])
                                if ',' in last_coord:
                                    lat_s, lon_s = last_coord.split(',', 1)
                                    prev_coords = (float(lat_s.strip()), float(lon_s.strip()))
                            except Exception:
                                prev_coords = None
                        elif 'coordinates' in df_hist.columns:
                            try:
                                last_coord = str(df_hist['coordinates'].dropna().astype(str).iloc[-1])
                                if ',' in last_coord:
                                    lat_s, lon_s = last_coord.split(',', 1)
                                    prev_coords = (float(lat_s.strip()), float(lon_s.strip()))
                            except Exception:
                                prev_coords = None
                        elif 'latitude' in df_hist.columns and 'longitude' in df_hist.columns:
                            try:
                                last_lat = df_hist['latitude'].dropna().astype(float).iloc[-1]
                                last_lon = df_hist['longitude'].dropna().astype(float).iloc[-1]
                                prev_coords = (float(last_lat), float(last_lon))
                            except Exception:
                                prev_coords = None
                        # try to capture previously seen countries for this user
                        prev_countries = set()
                        try:
                            if 'ip_country' in df_hist.columns:
                                prev_countries = set(df_hist['ip_country'].dropna().astype(str).str.upper().tolist())
                            elif 'location' in df_hist.columns:
                                prev_countries = set(df_hist['location'].dropna().astype(str).str.upper().tolist())
                        except Exception:
                            prev_countries = set()
                    else:
                        prev_coords = None
                        prev_countries = set()
                    data['_prev_coords'] = prev_coords
                    data['_prev_countries'] = prev_countries
                except Exception:
                    data['_prev_coords'] = None
                    data['_prev_countries'] = set()
    except Exception:
        pass

    # Additional quick-check after loading any df_hist (covers per-user CSV case)
    try:
        if ('df_hist' in locals()) and df_hist is not None and not df_hist.empty and 'amount' in df_hist.columns and 'payment_method' in df_hist.columns:
            last_row = df_hist.dropna(subset=['amount','payment_method']).iloc[-1]
            try:
                last_amt = float(last_row['amount'])
            except Exception:
                last_amt = None
            last_pm = str(last_row['payment_method']).lower()
            last_ts = None
            if ('timestamp' in df_hist.columns) or ('date' in df_hist.columns):
                tcol = 'timestamp' if 'timestamp' in df_hist.columns else 'date'
                try:
                    last_ts = pd.to_datetime(last_row[tcol], errors='coerce')
                except Exception:
                    last_ts = None
            if last_amt is not None and last_amt == float(amount) and last_pm == method:
                is_dup = True
                if last_ts is not None:
                    try:
                        curr_ts = pd.to_datetime(data.get('timestamp', datetime.utcnow().isoformat()), errors='coerce')
                        if (curr_ts - last_ts) > pd.Timedelta(seconds=60):
                            is_dup = False
                    except Exception:
                        pass
                if is_dup:
                    data['_duplicate_count_1min'] = data.get('_duplicate_count_1min', 0) + 1
                    try:
                        dbg = os.path.join(settings.MEDIA_ROOT, 'debug_duplicates.log')
                        with open(dbg, 'a', encoding='utf-8') as df:
                            df.write(f"{datetime.utcnow().isoformat()} | QUICKCHECK-POST user_id={data.get('user_id')} ip={data.get('ip')} last_amt={last_amt} method={last_pm} last_ts={last_ts}\n")
                    except Exception:
                        pass
    except Exception:
        pass

    if user_history and len(user_history) > 0:
        avg_amt = float(sum(user_history) / len(user_history))
        last_tx = float(user_history[-1]) if len(user_history) >= 1 else None

        # Amount is 3× user's average (+25)
        if avg_amt > 0 and amount >= (3 * avg_amt):
            score += 25
            breakdown.append(f"Amount >= 3× user average (₹{amount:,.0f} vs avg ₹{avg_amt:,.0f}) (+25)")

        # Sudden jump from last transaction (+20) -- defined as >= 2× last transaction
        if last_tx is not None and last_tx > 0 and amount >= (2 * last_tx):
            score += 20
            breakdown.append(f"Sudden jump from last transaction (last ₹{last_tx:,.0f} -> ₹{amount:,.0f}) (+20)")

    # Payment method based rules
    # 1) New payment method (+20)
    try:
        pm_history = user_payment_history
        if not pm_history and data.get('user_id'):
            # try to load from same CSV if not already loaded
            user_csv = os.path.join(settings.MEDIA_ROOT, f"user_transactions_{data.get('user_id')}.csv")
            if os.path.exists(user_csv):
                df_hist2 = pd.read_csv(user_csv)
                if 'payment_method' in df_hist2.columns:
                    pm_history = df_hist2['payment_method'].dropna().astype(str).str.lower().tolist()
        if pm_history is not None:
            if method not in pm_history:
                score += 20
                breakdown.append(f"New payment method detected ({method}) (+20)")
        else:
            # If we have no history, be conservative and don't assume new method
            pass
    except Exception:
        pass

    # 2) International card usage rule removed per request

    # 3) Multiple failed attempts earlier (+35) -- threshold: >=3
    if failed_attempts_reported >= 3:
        score += 35
        breakdown.append(f"Multiple failed attempts previously reported ({failed_attempts_reported}) (+35)")

    # 4) Card not used in last 30 days (+15)
    try:
        from datetime import datetime, timedelta
        last_used = data.get('_payment_last_used')
        if last_used is not None:
            if isinstance(last_used, str):
                try:
                    last_used = pd.to_datetime(last_used, errors='coerce')
                except Exception:
                    last_used = None
        if last_used is None and pm_history is None:
            # no history available -> cannot compute
            pass
        else:
            if last_used is None:
                # method not found in history -> treat as not used recently
                score += 15
                breakdown.append(f"Payment method not used in last 30 days (no recent usage) (+15)")
            else:
                if isinstance(last_used, pd.Timestamp):
                    cutoff = pd.Timestamp(datetime.utcnow() - timedelta(days=30))
                    if last_used < cutoff:
                        score += 15
                        breakdown.append(f"Payment method not used in last 30 days (last used {last_used.date()}) (+15)")
    except Exception:
        pass

    # --- Time & Behavior based rules ---
    try:
        # parse current transaction timestamp
        tx_ts = pd.to_datetime(data.get('timestamp', datetime.utcnow().isoformat()), errors='coerce')
        if tx_ts is pd.NaT or tx_ts is None:
            tx_ts = pd.to_datetime(datetime.utcnow())

        # Late-night transaction rule removed per request

        # Rule: Many transactions in short time (+25)
        recent_count = int(data.get('_recent_count_10min', 0) or 0)
        if recent_count >= 5:
            score += 25
            breakdown.append(f"Many transactions in short time ({recent_count} in last 10min) (+25)")

        # Rule: Repeat transaction within 1 minute (same amount & method) -> treat as highly suspicious (+75)
        dup_count = int(data.get('_duplicate_count_1min', 0) or 0)
        if dup_count >= 1:
            score += 75
            breakdown.append(f"Repeat transaction detected within 1 minute ({dup_count} previous) (+75)")

        # --- Location-based rules ---
        try:
            # parse current IP coordinates
            curr_coords = None
            coords_str = ip_details.get('geolocation', {}).get('coordinates') if ip_details else None
            if coords_str and coords_str != 'N/A':
                try:
                    lat_s, lon_s = str(coords_str).split(',', 1)
                    curr_coords = (float(lat_s.strip()), float(lon_s.strip()))
                except Exception:
                    curr_coords = None

            prev_coords = data.get('_prev_coords')
            # Impossible travel check (haversine distance / time) -> +60
            if curr_coords and prev_coords and data.get('_last_tx_time'):
                try:
                    import math
                    def haversine_km(a, b):
                        lat1, lon1 = a
                        lat2, lon2 = b
                        R = 6371.0
                        phi1 = math.radians(lat1)
                        phi2 = math.radians(lat2)
                        dphi = math.radians(lat2 - lat1)
                        dlambda = math.radians(lon2 - lon1)
                        x = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2
                        return 2 * R * math.asin(math.sqrt(x))

                    dist_km = haversine_km(prev_coords, curr_coords)
                    prev_time = pd.to_datetime(data.get('_last_tx_time'))
                    if isinstance(prev_time, pd.Timestamp):
                        hours = (tx_ts - prev_time).total_seconds() / 3600.0
                        if dist_km >= 1000.0 and hours < 4.0:
                            score += 60
                            breakdown.append(f"Impossible travel detected: {int(dist_km)}km in {hours:.1f}h (+60)")
                except Exception:
                    pass

            # New location detection: if current IP country not in user's previous countries -> +30
            try:
                prev_countries = data.get('_prev_countries') or set()
                if ip_country and prev_countries and ip_country not in prev_countries:
                    score += 30
                    breakdown.append(f"New IP country for user detected ({ip_country}) (+30)")
            except Exception:
                pass
        except Exception:
            pass

        # Rule: First transaction after long inactivity (+20) -- inactivity threshold 90 days
        last_tx_time = data.get('_last_tx_time')
        if last_tx_time is not None:
            try:
                last_tx_time = pd.to_datetime(last_tx_time)
                if (tx_ts - last_tx_time) >= pd.Timedelta(days=90):
                    score += 20
                    breakdown.append(f"First transaction after long inactivity (last {last_tx_time.date()}) (+20)")
            except Exception:
                pass

        # Rule: Transaction speed unusually fast (+15) -- threshold 10 seconds vs previous tx
        prev_tx_time = data.get('_prev_tx_time')
        if prev_tx_time is not None:
            try:
                prev_tx_time = pd.to_datetime(prev_tx_time)
                if (tx_ts - prev_tx_time) <= pd.Timedelta(seconds=10):
                    score += 15
                    breakdown.append(f"Transaction speed unusually fast (Δ {int((tx_ts - prev_tx_time).total_seconds())}s) (+15)")
            except Exception:
                pass
    except Exception:
        pass

    # Risky payment method (+20)
    risky_methods = ['crypto', 'wire_transfer', 'money_order', 'gift_card', 'unknown']
    if method in risky_methods:
        score += 20
        breakdown.append(f"Risky payment method ({method}) (+20)")

    # Determine risk level
    if score >= 100:
        risk_level = "VERY HIGH RISK"
        risk_color = "#cc0000"
    elif score >= 70:
        risk_level = "HIGH RISK"
        risk_color = "#ff4444"
    elif score >= 40:
        risk_level = "MEDIUM RISK"
        risk_color = "#ffaa00"
    elif score >= 20:
        risk_level = "LOW RISK"
        risk_color = "#ffaa44"
    else:
        risk_level = "VERY LOW RISK"
        risk_color = "#44ff44"

    return {
        'total_score': score,
        'breakdown': breakdown,
        'risk_level': risk_level,
        'risk_color': risk_color,
        'max_score': 200,  # Updated max score
        'percentage': int((score * 100) / 200) if score > 0 else 0
    }

def predict_transaction(data):
    """
    ML-based fraud detection using trained model patterns from dataset.
    Uses Random Forest classifier trained on historical fraud patterns.
    Optimized with model caching for better performance.
    """
    import pickle
    import numpy as np
    from sklearn.preprocessing import LabelEncoder
    from django.core.cache import cache

    try:
        # Check cache for model first
        model_cache_key = 'fraud_model'
        model = cache.get(model_cache_key)
        le_method = cache.get('le_method')
        le_location = cache.get('le_location')

        if not model:
            # Load pre-trained model if available
            model_path = os.path.join(settings.MEDIA_ROOT, 'fraud_model.pkl')
            if os.path.exists(model_path):
                with open(model_path, 'rb') as f:
                    model = pickle.load(f)
            else:
                # Train on-the-fly if model doesn't exist
                df = pd.read_csv(os.path.join(settings.MEDIA_ROOT, 'transactions.csv'))
                from sklearn.ensemble import RandomForestClassifier

                # Encode categorical variables
                le_method = LabelEncoder()
                le_location = LabelEncoder()

                X = df[['amount', 'payment_method', 'location']].copy()
                X['payment_method'] = le_method.fit_transform(X['payment_method'])
                X['location'] = le_location.fit_transform(X['location'])
                y = df['is_fraud']

                model = RandomForestClassifier(n_estimators=100, random_state=42)
                model.fit(X, y)

                # Save model for future use
                with open(model_path, 'wb') as f:
                    pickle.dump(model, f)

            # Cache the model and encoders for 1 hour
            cache.set(model_cache_key, model, 3600)
            cache.set('le_method', le_method, 3600)
            cache.set('le_location', le_location, 3600)
        location = data.get('location', 'US')
        ip = data.get('ip', '')

        # Get IP details for better analysis
        ip_details = get_ip_details(ip)
        ip_country = ip_details.get('owner_info', {}).get('country', 'N/A')

        # Enhanced IP-country validation (more accurate than octet matching)
        country_match = True  # Default to true, let risk scoring handle detailed checks
        if location and ip_country and location != ip_country:
            # Use the same country mapping as risk scoring
            country_mapping = {
                'US': 'UNITED STATES',
                'USA': 'UNITED STATES',
                'IN': 'INDIA',
                'INDIA': 'INDIA',
                'CN': 'CHINA',
                'CHINA': 'CHINA',
                'UK': 'UNITED KINGDOM',
                'GB': 'UNITED KINGDOM'
            }

            mapped_location = country_mapping.get(location, location)
            mapped_ip_country = country_mapping.get(ip_country, ip_country)

            if mapped_location != mapped_ip_country:
                country_match = False

        # Only flag as fraud if country mismatch AND other risk factors
        if not country_match:
            # Calculate a quick risk score to decide
            quick_risk = 0
            if amount > 50000:
                quick_risk += 30
            if method in ['crypto', 'wire_transfer', 'money_order', 'gift_card']:
                quick_risk += 20
            if ip_country in ['CN', 'RU', 'IR', 'KP', 'SY', 'VE', 'CU']:
                quick_risk += 30

            # Only flag as fraud if significant risk factors present
            if quick_risk >= 50:
                return f"⚠️ Potential Fraudulent Transaction (IP Location Mismatch)", 80

        method_encoded = le_method.transform([method])[0]
        location_encoded = le_location.transform([location])[0]

        # Make prediction
        input_features = np.array([[amount, method_encoded, location_encoded]])
        fraud_probability = model.predict_proba(input_features)[0][1]
        fraud_score = int(fraud_probability * 100)

        if fraud_score >= 50:
            return f"⚠️ Potential Fraudulent Transaction (Risk: {fraud_score}%)", fraud_score
        return "✅ Transaction appears safe", fraud_score

    except Exception as e:
        # Fallback to statistical approach if ML fails
        fraud_score = 0
        if data.get('amount', 0) > 8000:
            fraud_score += 25
        if data.get('location') in ['FR', 'CN', 'US']:
            fraud_score += 15
        if data.get('method') in ['wallet', 'upi']:
            fraud_score += 10

        # Enhanced IP-country validation for fallback
        ip_details = get_ip_details(ip)
        ip_country = ip_details.get('owner_info', {}).get('country', 'N/A')

        country_match = True
        if data.get('location') and ip_country and data.get('location') != ip_country:
            country_mapping = {
                'US': 'UNITED STATES',
                'USA': 'UNITED STATES',
                'IN': 'INDIA',
                'INDIA': 'INDIA',
                'CN': 'CHINA',
                'CHINA': 'CHINA',
                'UK': 'UNITED KINGDOM',
                'GB': 'UNITED KINGDOM'
            }

            mapped_location = country_mapping.get(data.get('location'), data.get('location'))
            mapped_ip_country = country_mapping.get(ip_country, ip_country)

            if mapped_location != mapped_ip_country:
                country_match = False

        if not country_match:
            quick_risk = 0
            if data.get('amount', 0) > 50000:
                quick_risk += 30
            if data.get('method') in ['crypto', 'wire_transfer', 'money_order', 'gift_card']:
                quick_risk += 20
            if ip_country in ['CN', 'RU', 'IR', 'KP', 'SY', 'VE', 'CU']:
                quick_risk += 30

            if quick_risk >= 50:
                return f"⚠️ Potential Fraudulent Transaction (IP Location Mismatch)", 80
        if fraud_score >= 50:
            return f"⚠️ Potential Fraudulent Transaction (Risk: {fraud_score}%)", fraud_score
        return "✅ Transaction appears safe", fraud_score

# ✅ Configure Gemini with API Key and model
GEMINI_MODEL = "gemini-1.5-pro"
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY environment variable is not set")
genai.configure(api_key=GEMINI_API_KEY)

#  Home Page
def UserHome(request):
    return render(request, 'users/UserHome.html')
def base(request):
    return render(request, 'base.html')

#  Registration
def UserRegisterActions(request):
    if request.method == 'POST':
        form = UserRegistrationForm(request.POST)
        if form.is_valid():
            form.save()
            messages.success(request, ' Registration successful.')
            return render(request, 'UserRegistration.html')
        else:
            messages.error(request, '❌ Email or Mobile already exists.')
    else:
        form = UserRegistrationForm()
    return render(request, 'UserRegistration.html', {'form': form})

# 🔐 Login
def UserLoginCheck(request):
    if request.method == "POST":
        loginid = request.POST.get('loginid')
        pswd = request.POST.get('password')
        try:
            user = UserRegistrationModel.objects.get(loginid=loginid, password=pswd)
            if user.status == "activated":
                request.session['id'] = user.id
                request.session['loggeduser'] = user.name
                return redirect('UserHome')
            else:
                messages.error(request, 'Your account is not activated.')
        except UserRegistrationModel.DoesNotExist:
            messages.error(request, 'Invalid Login ID or Password')
    return render(request, 'UserLogin.html')

# 📊 Dataset Analysis + Gemini Summary

def analyse_dataset(request):
    context = {}
    file_path = os.path.join(settings.MEDIA_ROOT, 'transactions.csv')
    if not os.path.exists(file_path):
        messages.error(request, "Dataset not found.")
        return render(request, 'users/analyse.html', context)

    try:
        df = pd.read_csv(file_path)
        context['shape'] = df.shape
        context['describe_html'] = df.describe(include='all').fillna('').to_html(classes='table table-bordered')

        try:
            import matplotlib.pyplot as plt
            import seaborn as sns

            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm', fmt=".2f", ax=ax)
            stream = io.BytesIO()
            fig.savefig(stream, format='png')
            stream.seek(0)
            context['heatmap'] = base64.b64encode(stream.read()).decode('utf-8')
        except ImportError:
            messages.warning(request, 'matplotlib and seaborn are not installed. Dataset heatmap will not be generated.')
            context['heatmap'] = None

        prompt = f"""
You are a fraud analytics expert. Based on the below transaction data:
1. Identify common e-commerce fraud patterns
2. Suggest AI models suitable for real-time detection (GAN, VAE, Hybrid)
3. Analyze any ethical risks or biases

Sample:
{df[['amount','payment_method','location','is_fraud']].head(10).to_csv(index=False)}
        """
        model = genai.GenerativeModel(GEMINI_MODEL)
        response = model.generate_content(prompt)
        context['ai_insight'] = response.text

    except Exception as e:
        messages.error(request, f"Error: {e}")
    return render(request, 'users/analyse.html', context)

# 🤖 Train Models (GAN, VAE, Hybrid)
def train_models(request):
    context = {}
    file_path = os.path.join(settings.MEDIA_ROOT, 'transactions.csv')
    if not os.path.exists(file_path):
        messages.error(request, "Dataset not found.")
        return render(request, 'users/train.html', context)

    try:
        df = pd.read_csv(file_path)
        results = {}
        results['gan'] = train_gan(df)
        results['vae'] = train_vae(df)
        results['hybrid'] = train_hybrid(df)
        context['results'] = results
    except Exception as e:
        messages.error(request, f"Error: {e}")
    return render(request, 'users/train.html', context)

# 🧪 Predict Fraud

def predict_fraud(request):
    context = {}
    context['recipient_email'] = ''
    if request.session.get('id'):
        context['recipient_email'] = get_user_email(request.session.get('id')) or ''

    if request.method == 'POST':
        try:
            form_action = request.POST.get('form_action', '')
            if form_action == 'send_alert':
                recipient_email = request.POST.get('recipient_email', '') or context.get('recipient_email', '')
                if not recipient_email:
                    messages.error(request, 'Cannot send alert mail: recipient email is not available.')
                else:
                    risk_score = {
                        'total_score': request.POST.get('risk_score_total', '0'),
                        'risk_level': request.POST.get('risk_level', 'HIGH RISK'),
                    }
                    upi_info = {
                        'sender': request.POST.get('sender_upi', 'N/A'),
                        'receiver': request.POST.get('receiver_upi', 'N/A')
                    }
                    ip_details = {
                        'ip_address': request.POST.get('ip_address', 'N/A'),
                        'owner_info': {
                            'country': request.POST.get('location_country', 'N/A'),
                            'city': request.POST.get('location_city', 'N/A')
                        }
                    }
                    email_body = build_alert_email_body(risk_score, upi_info, ip_details, {})
                    subject = '⚠ Fraud Alert – Suspicious Transaction Detected'
                    from_email = getattr(settings, 'DEFAULT_FROM_EMAIL', 'no-reply@example.com')
                    try:
                        send_mail(subject, email_body, from_email, [recipient_email], fail_silently=False)
                        messages.success(request, 'Alert email sent successfully.')
                    except Exception as e:
                        messages.error(request, f'Failed to send alert email: {e}')

                # Preserve the manual result view when returning after sending alert
                context['alert_sent'] = True
                context['alert_sender'] = request.POST.get('sender_upi', 'N/A')
                context['alert_receiver'] = request.POST.get('receiver_upi', 'N/A')
                context['alert_ip'] = request.POST.get('ip_address', 'N/A')
                context['alert_location'] = f"{request.POST.get('location_country', 'N/A')}, {request.POST.get('location_city', 'N/A')}"
                context['risk_score'] = {
                    'total_score': int(request.POST.get('risk_score_total', 0)),
                    'risk_level': request.POST.get('risk_level', 'HIGH RISK'),
                    'risk_color': request.POST.get('risk_color', '#ff4444'),
                    'max_score': 200,
                    'percentage': int(min(max(int(request.POST.get('risk_score_total', 0)) * 100 / 200, 0), 100)),
                    'breakdown': json.loads(request.POST.get('risk_score_breakdown', '[]')) if request.POST.get('risk_score_breakdown') else []
                }
                context['upi_info'] = upi_info
                context['ip_details'] = ip_details
                return render(request, 'users/predict.html', context)

            # Check if this is a CSV upload request
            upload_type = request.POST.get('upload_type', 'manual')
            
            if upload_type == 'csv':
                # Handle CSV file upload and batch prediction
                if 'csv_file' not in request.FILES:
                    messages.error(request, 'No CSV file provided')
                    return render(request, 'users/predict.html', context)
                
                csv_file = request.FILES['csv_file']
                csv_method = request.POST.get('csv_method', '')
                
                if not csv_method:
                    messages.error(request, 'Please select a payment method')
                    return render(request, 'users/predict.html', context)
                
                try:
                    # Read CSV file
                    import io
                    decoded_file = csv_file.read().decode('utf-8')
                    io_string = io.StringIO(decoded_file)
                    df = pd.read_csv(io_string)
                    
                    # Validate required columns
                    # Dynamic required columns for net banking
                    if csv_method == 'net_banking':
                        required_cols = ['amount', 'login_attempts', 'device_change', 'beneficiary_added', 'otp_failures', 'location', 'ip']
                    elif csv_method == 'card':
                        required_cols = ['amount', 'card_number', 'location', 'ip']
                    elif csv_method == 'upi':
                        required_cols = ['amount', 'upi_txn', 'failed_pin', 'location', 'ip']
                    elif csv_method == 'crypto':
                        required_cols = ['amount', 'wallet_address', 'transaction_hash', 'gas_fee', 'frequency', 'wallet_age', 'location', 'ip']
                    else:
                        required_cols = ['amount', 'location', 'ip']
                    missing_cols = [col for col in required_cols if col not in df.columns]
                    if missing_cols:
                        messages.error(request, f'CSV must contain columns: {", ".join(missing_cols)}')
                        return render(request, 'users/predict.html', context)
                    
                    # Process each row
                    results = []
                    safe_count = 0
                    risk_count = 0
                    fraud_count = 0
                    
                    for idx, row in df.iterrows():
                        try:
                            data = {
                                'amount': float(row.get('amount', 0)) if pd.notna(row.get('amount')) else 0,
                                'method': csv_method,
                                'location': str(row.get('location', '')) if pd.notna(row.get('location')) else '',
                                'ip': str(row.get('ip', '')) if pd.notna(row.get('ip')) else '',
                                'timestamp': datetime.utcnow().isoformat(),
                                'failed_attempts': 0
                            }
                            # Card
                            if csv_method == 'card':
                                data['card_number'] = str(row.get('card_number', '')) if pd.notna(row.get('card_number')) else ''
                            # UPI
                            if csv_method == 'upi':
                                data['upi_txn'] = str(row.get('upi_txn', '')) if pd.notna(row.get('upi_txn')) else ''
                                data['failed_pin'] = int(row.get('failed_pin', 0)) if pd.notna(row.get('failed_pin')) else 0
                            # Net Banking
                            if csv_method == 'net_banking':
                                data['login_attempts'] = int(row.get('login_attempts', 0)) if pd.notna(row.get('login_attempts')) else 0
                                data['device_change'] = str(row.get('device_change', '')) if pd.notna(row.get('device_change')) else ''
                                data['beneficiary_added'] = str(row.get('beneficiary_added', '')) if pd.notna(row.get('beneficiary_added')) else ''
                                data['otp_failures'] = int(row.get('otp_failures', 0)) if pd.notna(row.get('otp_failures')) else 0
                            # Crypto
                            if csv_method == 'crypto':
                                data['wallet_address'] = str(row.get('wallet_address', '')) if pd.notna(row.get('wallet_address')) else ''
                                data['transaction_hash'] = str(row.get('transaction_hash', '')) if pd.notna(row.get('transaction_hash')) else ''
                                data['gas_fee'] = float(row.get('gas_fee', 0)) if pd.notna(row.get('gas_fee')) else 0
                                data['frequency'] = str(row.get('frequency', '')) if pd.notna(row.get('frequency')) else ''
                                data['wallet_age'] = int(row.get('wallet_age', 0)) if pd.notna(row.get('wallet_age')) else 0
                            
                            # Get IP details
                            ip_details = get_ip_details(data['ip']) if data['ip'] else {}
                            
                            # Calculate risk score
                            risk_score = calculate_risk_score(data, ip_details)
                            
                            # Get ML prediction
                            prediction = predict_transaction(data)
                            ml_result = prediction[0] if isinstance(prediction, tuple) else prediction
                            ml_score = prediction[1] if isinstance(prediction, tuple) else 0
                            
                            # Prepare row-specific intelligence details
                            card_info = None
                            upi_info = None
                            crypto_info = None
                            if csv_method == 'card':
                                card_num = data.get('card_number', '')
                                masked_card = ('*' * max(0, len(card_num) - 4)) + card_num[-4:] if card_num else 'N/A'
                                card_info = {
                                    'cardholder_name': 'N/A',
                                    'masked_number': masked_card,
                                    'issuer_country': 'N/A'
                                }
                            elif csv_method == 'upi':
                                upi_info = {
                                    'sender': data.get('upi_txn', 'N/A'),
                                    'receiver': 'N/A'
                                }
                            elif csv_method == 'crypto':
                                wallet_address = data.get('wallet_address', '')
                                masked_wallet = wallet_address
                                if len(wallet_address) > 10:
                                    masked_wallet = wallet_address[:6] + '...' + wallet_address[-4:]
                                crypto_info = {
                                    'wallet_masked': masked_wallet,
                                    'tx_hash': data.get('transaction_hash', 'N/A'),
                                    'gas_fee': data.get('gas_fee', 0),
                                    'frequency': data.get('frequency', 'N/A'),
                                    'wallet_age': data.get('wallet_age', 0)
                                }
                            
                            # Determine final result
                            level = risk_score.get('risk_level', '').upper()
                            if level in ['VERY LOW RISK', 'LOW RISK']:
                                if ml_score < 70:
                                    final_result = "✅ Transaction appears safe"
                                    safe_count += 1
                                else:
                                    final_result = "⚠️ Potential Fraudulent Transaction"
                                    risk_count += 1
                            elif level == 'MEDIUM RISK':
                                if ml_score < 70:
                                    final_result = "✅ Transaction appears safe"
                                    safe_count += 1
                                else:
                                    final_result = "⚠️ Potential Fraudulent Transaction"
                                    fraud_count += 1
                            else:  # HIGH RISK or VERY HIGH RISK
                                final_result = "❌ Fraudulent Transaction Detected"
                                fraud_count += 1
                            
                            results.append({
                                'row_num': idx + 2,  # +2 because CSV row 1 is header
                                'amount': data['amount'],
                                'prediction': final_result,
                                'ip': data['ip'],
                                'location': data['location'],
                                'method': csv_method,
                                'ip_details': ip_details,
                                'risk_score': risk_score,
                                'card_info': card_info,
                                'upi_info': upi_info,
                                'crypto_info': crypto_info
                            })
                        
                        except Exception as e:
                            results.append({
                                'row_num': idx + 2,
                                'amount': row.get('amount', 'N/A'),
                                'prediction': f'❌ Error processing row: {str(e)[:50]}',
                                'ip': str(row.get('ip', '')) if pd.notna(row.get('ip')) else ''
                            })
                    
                    context['csv_results'] = {
                        'total': len(results),
                        'safe_count': safe_count,
                        'risk_count': risk_count,
                        'fraud_count': fraud_count,
                        'results': results
                    }
                    context['csv_results_json'] = json.dumps(results).replace('</', '<\/')
                    context['csv_file_name'] = csv_file.name
                    messages.success(request, f'Batch prediction completed for {len(results)} transactions')
                    
                except Exception as e:
                    messages.error(request, f'Error processing CSV file: {str(e)}')
                    return render(request, 'users/predict.html', context)
                
                return render(request, 'users/predict.html', context)
            
            # Original manual prediction logic
            method = request.POST.get('method', '')
            
            # Extract amount, location, and IP based on payment method
            if method == 'card':
                amount = request.POST.get('card_amount', '')
                location = request.POST.get('card_location', '')
                ip = request.POST.get('card_ip', '')
            elif method == 'upi':
                amount = request.POST.get('upi_amount', '')
                location = request.POST.get('upi_location', '')
                ip = request.POST.get('upi_ip', '')
                # extra UPI-specific fields
                txn_id = request.POST.get('upi_txn', '')
                try:
                    failed_pin = int(request.POST.get('failed_pin', '0'))
                except Exception:
                    failed_pin = 0
            elif method == 'net_banking':
                amount = request.POST.get('nb_amount', '')
                location = request.POST.get('nb_location', '')
                ip = request.POST.get('nb_ip', '')
            elif method == 'crypto':
                amount = request.POST.get('crypto_amount', '')
                location = request.POST.get('crypto_location', '')
                ip = request.POST.get('crypto_ip', '')
                # crypto specific fields
                wallet_addr = request.POST.get('wallet_address', '')
                tx_hash = request.POST.get('transaction_hash', '')
                try:
                    gas_fee = float(request.POST.get('gas_fee', '0'))
                except Exception:
                    gas_fee = 0
                frequency = request.POST.get('frequency', '')
                try:
                    wallet_age = int(request.POST.get('wallet_age', '0'))
                except Exception:
                    wallet_age = 0

            else:
                return render(request, 'users/predict.html', {'error': 'Invalid payment method'})
            
            data = {
                'amount': float(amount) if amount else 0,
                'method': method,
                'location': location,
                'ip': ip
            }
            # include UPI-specific extras
            if method == 'upi':
                data['upi_txn'] = txn_id
                data['failed_pin'] = failed_pin
            # include mobile banking extras

            # include crypto extras
            if method == 'crypto':
                data['wallet_address'] = wallet_addr
                data['transaction_hash'] = tx_hash
                data['gas_fee'] = gas_fee
                data['frequency'] = frequency
                data['wallet_age'] = wallet_age
            # attach transaction timestamp (client-provided or server UTC now)
            ts_in = request.POST.get('timestamp')
            try:
                data['timestamp'] = ts_in if ts_in else datetime.utcnow().isoformat()
            except Exception:
                data['timestamp'] = datetime.utcnow().isoformat()
            # optional reported failed attempts from the form
            try:
                data['failed_attempts'] = int(request.POST.get('failed_attempts', 0))
            except Exception:
                data['failed_attempts'] = 0
            # Attach optional user_id and history if available from session
            if request.session.get('id'):
                data['user_id'] = request.session.get('id')
                try:
                    user_csv = os.path.join(settings.MEDIA_ROOT, f"user_transactions_{data.get('user_id')}.csv")
                    if os.path.exists(user_csv):
                        df_hist = pd.read_csv(user_csv)
                        if 'amount' in df_hist.columns:
                            data['history'] = df_hist['amount'].dropna().astype(float).tolist()
                except Exception:
                    pass
            # Get IP details first
            ip_details = get_ip_details(data['ip'])

            # Prepare card-specific info for display (dummy data, auto-generated)
            card_info = None
            upi_info = None
            mobile_info = None
            crypto_info = None
            if method == 'card':
                card_num = request.POST.get('card_number', '')
                masked = ''
                if card_num:
                    # mask all but last 4 digits
                    clean = ''.join(filter(str.isdigit, card_num))
                    if len(clean) >= 4:
                        masked = '**** **** **** ' + clean[-4:]
                    else:
                        masked = clean
                # choose a fake cardholder name from a small list
                import random
                names = ['Alice Smith', 'Bob Johnson', 'Charlie Lee', 'Dana White', 'Eve Black']
                card_info = {
                    'masked_number': masked,
                    'cardholder_name': random.choice(names),
                    'issuer_country': data.get('location', '') or 'Unknown'
                }
            elif method == 'upi':
                txn = request.POST.get('upi_txn', '')
                # generate dummy sender/receiver based on txn id
                def fake_upi(id):
                    # build pseudo-random upi from txn
                    return (id[:3] + 'user') + '@bank'
                upi_info = {
                    'sender': fake_upi(txn),
                    'receiver': fake_upi(txn[::-1])
                }

            elif method == 'crypto':
                crypto_info = {
                    'wallet_masked': wallet_addr[:10] + '...' + wallet_addr[-10:] if len(wallet_addr) > 20 else wallet_addr,
                    'tx_hash': tx_hash[:16] + '...' + tx_hash[-16:] if len(tx_hash) > 32 else tx_hash,
                    'gas_fee': gas_fee,
                    'frequency': frequency,
                    'wallet_age': wallet_age
                }

            # attach ip-derived location fields to data for later persistence and scoring
            try:
                data['ip_country'] = ip_details.get('owner_info', {}).get('country', '') if ip_details else ''
                data['ip_city'] = ip_details.get('owner_info', {}).get('city', '') if ip_details else ''
                data['ip_coordinates'] = ip_details.get('geolocation', {}).get('coordinates', '') if ip_details else ''
            except Exception:
                data['ip_country'] = ''
                data['ip_city'] = ''
                data['ip_coordinates'] = ''

            # Calculate comprehensive risk score
            risk_score = calculate_risk_score(data, ip_details)

            # If a repeat/duplicate transaction was detected, force a suspicious result
            try:
                if any('Repeat transaction detected' in b for b in risk_score.get('breakdown', [])):
                    final_result = "⚠️ Potential Fraudulent Transaction (Repeat Transaction)"
                    final_score = max(80, risk_score.get('total_score', 0))
                    context['prediction'] = final_result
                    context['prediction_score'] = final_score
                    context['input_data'] = data
                    context['ip_details'] = ip_details
                    context['risk_score'] = risk_score
                    # persist transaction and render
                    try:
                        if request.session.get('id'):
                            user_id = request.session.get('id')
                            user_csv = os.path.join(settings.MEDIA_ROOT, f"user_transactions_{user_id}.csv")
                            import csv
                            file_exists = os.path.exists(user_csv)
                            with open(user_csv, 'a', newline='', encoding='utf-8') as f:
                                writer = csv.DictWriter(f, fieldnames=['amount', 'payment_method', 'timestamp', 'failed_attempts', 'location', 'ip', 'ip_country', 'ip_city', 'ip_coordinates'])
                                if not file_exists:
                                    writer.writeheader()
                                row = {
                                    'amount': data.get('amount'),
                                    'payment_method': data.get('method'),
                                    'timestamp': data.get('timestamp'),
                                    'failed_attempts': data.get('failed_attempts', 0),
                                    'location': data.get('location', ''),
                                    'ip': data.get('ip', ''),
                                    'ip_country': data.get('ip_country', ''),
                                    'ip_city': data.get('ip_city', ''),
                                    'ip_coordinates': data.get('ip_coordinates', '')
                                }
                                if data.get('method') == 'upi':
                                    row['upi_txn'] = data.get('upi_txn', '')
                                    row['failed_pin'] = data.get('failed_pin', 0)
                                writer.writerow(row)
                    except Exception:
                        pass
                    return render(request, 'users/predict.html', context)
            except Exception:
                pass

            # Get ML prediction
            prediction = predict_transaction(data)
            ml_result = prediction[0] if isinstance(prediction, tuple) else prediction
            ml_score = prediction[1] if isinstance(prediction, tuple) else 0
            # Determine final result based on risk level and ML prediction
            level = risk_score.get('risk_level', '').upper()
            if level in ['VERY LOW RISK', 'LOW RISK']:
                # low risk ==> mostly safe
                if ml_score < 70:
                    final_result = "✅ Transaction appears safe"
                else:
                    final_result = "⚠️ Potential Fraudulent Transaction (Low Risk)"
                final_score = max(10, ml_score // 2)
            elif level == 'MEDIUM RISK':
                # medium risk: use ML to tilt
                if ml_score < 70:
                    final_result = "✅ Transaction appears safe (with some risk factors)"
                else:
                    final_result = "⚠️ Potential Fraudulent Transaction (Moderate Risk)"
                final_score = ml_score
            elif level == 'HIGH RISK':
                final_result = "⚠️ Potential Fraudulent Transaction (High Risk)"
                final_score = max(ml_score, risk_score['total_score'])
            else:  # VERY HIGH RISK or unknown
                final_result = "⚠️ Potential Fraudulent Transaction (Very High Risk)"
                final_score = max(ml_score, risk_score['total_score'])

            context['prediction'] = final_result
            context['prediction_score'] = final_score
            context['input_data'] = data
            context['ip_details'] = ip_details
            context['risk_score'] = risk_score
            # include card or upi info if generated
            if card_info is not None:
                context['card_info'] = card_info
            if upi_info is not None:
                context['upi_info'] = upi_info
            if mobile_info is not None:
                context['mobile_info'] = mobile_info
            if crypto_info is not None:
                context['crypto_info'] = crypto_info

            # Persist this transaction to per-user CSV so subsequent requests can detect duplicates
            try:
                if request.session.get('id'):
                    user_id = request.session.get('id')
                    user_csv = os.path.join(settings.MEDIA_ROOT, f"user_transactions_{user_id}.csv")
                    import csv
                    file_exists = os.path.exists(user_csv)
                    with open(user_csv, 'a', newline='', encoding='utf-8') as f:
                        writer = csv.DictWriter(f, fieldnames=['amount', 'payment_method', 'timestamp', 'failed_attempts', 'location', 'ip', 'ip_country', 'ip_city', 'ip_coordinates'])
                        if not file_exists:
                            writer.writeheader()
                        row = {
                            'amount': data.get('amount'),
                            'payment_method': data.get('method'),
                            'timestamp': data.get('timestamp'),
                            'failed_attempts': data.get('failed_attempts', 0),
                            'location': data.get('location', ''),
                            'ip': data.get('ip', ''),
                            'ip_country': data.get('ip_country', ''),
                            'ip_city': data.get('ip_city', ''),
                            'ip_coordinates': data.get('ip_coordinates', '')
                        }
                        if data.get('method') == 'upi':
                            row['upi_txn'] = data.get('upi_txn', '')
                            row['failed_pin'] = data.get('failed_pin', 0)
                        writer.writerow(row)
            except Exception:
                pass
            # Also persist to a global recent_transactions.csv (by IP) so anonymous users are tracked
            try:
                recent_csv = os.path.join(settings.MEDIA_ROOT, 'recent_transactions.csv')
                import csv
                file_exists = os.path.exists(recent_csv)
                with open(recent_csv, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=['ip', 'amount', 'payment_method', 'timestamp', 'failed_attempts', 'user_id', 'location', 'ip_country', 'ip_city', 'ip_coordinates'])
                    if not file_exists:
                        writer.writeheader()
                    row = {
                        'ip': data.get('ip'),
                        'amount': data.get('amount'),
                        'payment_method': data.get('method'),
                        'timestamp': data.get('timestamp'),
                        'failed_attempts': data.get('failed_attempts', 0),
                        'user_id': request.session.get('id') if request.session.get('id') else '',
                        'location': data.get('location', ''),
                        'ip_country': data.get('ip_country', ''),
                        'ip_city': data.get('ip_city', ''),
                        'ip_coordinates': data.get('ip_coordinates', '')
                    }
                    if data.get('method') == 'upi':
                        row['upi_txn'] = data.get('upi_txn', '')
                        row['failed_pin'] = data.get('failed_pin', 0)
                    writer.writerow(row)
            except Exception:
                pass

        except Exception as e:
            messages.error(request, f"Prediction Error: {e}")
    return render(request, 'users/predict.html', context)
