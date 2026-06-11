#!/usr/bin/env python3
"""仅重新获取人工智能概念，修复被覆盖的文件"""
import os, sys, json, time
import requests

for key in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy']:
    os.environ.pop(key, None)
os.environ['no_proxy'] = '*'

session = requests.Session()
session.headers.update({
    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36',
    'Referer': 'https://quote.eastmoney.com/',
})

UT = "bd1d9ddb04089700cf9c27f6f7426281"
BASE = "https://push2.eastmoney.com/api/qt/clist/get"

stocks = set()
page = 1
while True:
    params = {
        'pn': page, 'pz': 200, 'po': 1, 'np': 1,
        'ut': UT, 'fltt': 2, 'invt': 2, 'fid': 'f3',
        'fs': 'b:BK0800+f:!50',
        'fields': 'f12,f14'
    }
    resp = session.get(BASE, params=params, timeout=30)
    data = resp.json()
    if data.get('rc') == 0 and data.get('data') and data['data'].get('diff'):
        for item in data['data']['diff']:
            stocks.add(item['f12'])
        total = data['data'].get('total', 0)
        if page * 200 >= total: break
        page += 1
        time.sleep(0.5)
    else:
        break

PROJECT_DIR = "/Users/felix/Library/Mobile Documents/com~apple~CloudDocs/Dev/vnpy"
os.chdir(PROJECT_DIR)
with open('concept_人工智能.txt', 'w') as f:
    for s in sorted(stocks):
        f.write(f"{s}\n")
print(f"✅ concept_人工智能.txt: {len(stocks)} 只")
