"""Recovered Risk feature definitions; corrected and cleaned as verified in H3.02."""
import re
import numpy as np

DANGEROUS_PERMISSION_KEYWORDS = ['READ_SMS', 'SEND_SMS', 'RECEIVE_SMS', 'READ_PHONE_STATE', 'READ_CALL_LOG', 'WRITE_CALL_LOG', 'READ_CONTACTS', 'WRITE_CONTACTS', 'ACCESS_FINE_LOCATION', 'ACCESS_COARSE_LOCATION', 'RECORD_AUDIO', 'CAMERA', 'READ_EXTERNAL_STORAGE', 'WRITE_EXTERNAL_STORAGE', 'MANAGE_EXTERNAL_STORAGE', 'SYSTEM_ALERT_WINDOW', 'REQUEST_INSTALL_PACKAGES']

SENSITIVE_API_KEYWORDS = ['Runtime.exec', 'ProcessBuilder', 'DexClassLoader', 'PathClassLoader', 'loadClass', 'Class.forName', 'getDeviceId', 'getSubscriberId', 'getLine1Number', 'SmsManager', 'sendTextMessage', 'HttpURLConnection', 'Socket', 'Cipher', 'MessageDigest', 'SecretKeySpec', 'WebView', 'loadUrl']

SMS_PERMISSION_KEYWORDS = ['READ_SMS', 'SEND_SMS', 'RECEIVE_SMS']

PHONE_PERMISSION_KEYWORDS = ['READ_PHONE_STATE', 'READ_CALL_LOG', 'WRITE_CALL_LOG', 'CALL_PHONE']

LOCATION_PERMISSION_KEYWORDS = ['ACCESS_FINE_LOCATION', 'ACCESS_COARSE_LOCATION', 'ACCESS_BACKGROUND_LOCATION']

STORAGE_PERMISSION_KEYWORDS = ['READ_EXTERNAL_STORAGE', 'WRITE_EXTERNAL_STORAGE', 'MANAGE_EXTERNAL_STORAGE']

RUNTIME_EXEC_KEYWORDS = ['Runtime.exec', 'ProcessBuilder']

DYNAMIC_LOADING_KEYWORDS = ['DexClassLoader', 'PathClassLoader', 'loadClass', 'Class.forName']

CRYPTO_KEYWORDS = ['Cipher', 'MessageDigest', 'SecretKeySpec', 'KeyGenerator']

NETWORK_KEYWORDS = ['HttpURLConnection', 'Socket', 'URL.openConnection', 'OkHttp', 'Retrofit']

def extract_prompt_text(record):
    if 'messages' in record:
        parts = []
        for msg in record['messages']:
            role = msg.get('role', '')
            content = msg.get('content', '')
            if role in ['user', 'system']:
                parts.append(content)
        return '\n'.join(parts)
    if 'prompt' in record:
        return str(record['prompt'])
    if 'input' in record:
        return str(record['input'])
    if 'text' in record:
        return str(record['text'])
    return ''

def split_permission_api_text(prompt_text):
    text = str(prompt_text)
    perm_match = re.search('Permissions\\s*:\\s*(.*?)(?:\\n\\s*API\\s*Calls\\s*:|\\n\\s*API calls\\s*:|API\\s*Calls\\s*:|API calls\\s*:)', text, flags=re.IGNORECASE | re.DOTALL)
    api_match = re.search('API\\s*Calls\\s*:\\s*(.*?)(?:\\n\\s*Label\\s*:|\\n\\s*Class\\s*:|\\n\\s*Answer\\s*:|\\n\\s*Output\\s*:|$)', text, flags=re.IGNORECASE | re.DOTALL)
    if perm_match:
        permission_text = perm_match.group(1).strip()
    else:
        permission_text = ''
    if api_match:
        api_text = api_match.group(1).strip()
    else:
        api_text = ''
    if permission_text == '' and api_text == '':
        api_text = text
    if permission_text == '':
        permission_text = 'No permissions'
    if api_text == '':
        api_text = 'No API calls'
    return (permission_text, api_text)

def count_keywords(text, keywords):
    text = str(text)
    count = 0
    for keyword in keywords:
        if keyword in text:
            count += 1
    return count

def has_any_keyword(text, keywords):
    return int(any((keyword in str(text) for keyword in keywords)))

def build_risk_features(permission_texts, api_texts):
    rows = []
    for perm_text, api_text in zip(permission_texts, api_texts):
        perm_tokens = [p for p in re.split('[,\\n]+', str(perm_text)) if p.strip()]
        api_tokens = [a for a in re.split('[,\\n]+', str(api_text)) if a.strip()]
        num_permissions = len(perm_tokens)
        num_api_calls = len(api_tokens)
        dangerous_permission_count = count_keywords(perm_text, DANGEROUS_PERMISSION_KEYWORDS)
        sensitive_api_count = count_keywords(api_text, SENSITIVE_API_KEYWORDS)
        permission_api_ratio = num_permissions / max(num_api_calls, 1)
        api_permission_ratio = num_api_calls / max(num_permissions, 1)
        row = [num_permissions, num_api_calls, dangerous_permission_count, sensitive_api_count, permission_api_ratio, api_permission_ratio, has_any_keyword(perm_text, SMS_PERMISSION_KEYWORDS), has_any_keyword(perm_text, PHONE_PERMISSION_KEYWORDS), has_any_keyword(perm_text, LOCATION_PERMISSION_KEYWORDS), has_any_keyword(perm_text, STORAGE_PERMISSION_KEYWORDS), has_any_keyword(api_text, RUNTIME_EXEC_KEYWORDS), has_any_keyword(api_text, DYNAMIC_LOADING_KEYWORDS), has_any_keyword(api_text, CRYPTO_KEYWORDS), has_any_keyword(api_text, NETWORK_KEYWORDS)]
        rows.append(row)
    return np.array(rows, dtype=np.float32)

FEATURES = ["num_permissions", "num_api_calls", "dangerous_permission_count",
    "sensitive_api_count", "permission_api_ratio", "api_permission_ratio",
    "has_sms_permission", "has_phone_permission", "has_location_permission",
    "has_storage_permission", "has_runtime_exec_api", "has_dynamic_loading_api",
    "has_crypto_api", "has_network_api"]
def corrected_risk(permission_texts, api_texts):
    if len(permission_texts) != len(api_texts):
        raise ValueError("Unaligned views")
    fixed = build_risk_features(permission_texts, api_texts)
    empty = np.array([not s.strip() or s.strip().lower() == "no permissions" for s in permission_texts])
    fixed[empty, 0] = 0.
    fixed[:, 4] = fixed[:, 0] / np.maximum(fixed[:, 1], 1)
    return np.ascontiguousarray(np.clip(np.nan_to_num(fixed.astype(np.float32), nan=0., posinf=0., neginf=0.), -1e6, 1e6))
