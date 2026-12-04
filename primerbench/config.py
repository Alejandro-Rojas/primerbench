"""Endpoint configuration validation."""
import json
import os
from pathlib import Path
from urllib.parse import urlsplit


def load_config(path):
    config = json.loads(Path(path).read_text())
    endpoints = config['endpoints']
    if not isinstance(endpoints, list) or not endpoints:
        raise ValueError('At least one endpoint is required')
    names = set()
    for ep in endpoints:
        for key in ('name', 'model', 'base_url'):
            if not isinstance(ep.get(key), str) or not ep[key].strip():
                raise ValueError(f'Endpoint {key} is required')
        url = urlsplit(ep['base_url'])
        if url.scheme not in ('http', 'https') or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError('Use HTTP(S) base URLs without embedded credentials, query or fragment')
        if ep['name'] in names:
            raise ValueError('Endpoint names must be unique')
        names.add(ep['name'])
        for key, low, high in (('max_concurrency', 1, 128), ('max_tokens', 1, 32768)):
            if key in ep and (type(ep[key]) is not int or not low <= ep[key] <= high):
                raise ValueError(f'Invalid endpoint {key}')
        for key in ("model_revision", "engine_revision"):
            if key in ep and (not isinstance(ep[key], str) or not ep[key].strip() or len(ep[key])>128):
                raise ValueError(f"Invalid endpoint {key}")
        if 'enable_thinking' in ep and type(ep['enable_thinking']) is not bool:
            raise ValueError('enable_thinking must be boolean')
        if ep.get('api_key_env') and not os.environ.get(ep['api_key_env']):
            raise ValueError(f"API key environment variable missing for {ep['name']}")
    return endpoints


