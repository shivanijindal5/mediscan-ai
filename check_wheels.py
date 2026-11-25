import urllib.request
import re

url = 'https://download.pytorch.org/whl/cu126/torch/'
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
with urllib.request.urlopen(req) as resp:
    html = resp.read().decode('utf-8')
    matches = re.findall(r'torch-([0-9\.\+a-zA-Z]+)-cp310-cp310-win_amd64\.whl', html)
    print('All cp310 win_amd64 versions in cu126:')
    for v in sorted(set(matches)):
        print(' ', v)
