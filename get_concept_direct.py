#!/usr/bin/env python3
"""直接通过东方财富 HTTP API 获取概念股（绕过akshare）"""
import os, sys, json, time
import requests

for key in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy']:
    os.environ.pop(key, None)
os.environ['no_proxy'] = '*'

PROJECT_DIR = "/Users/felix/Library/Mobile Documents/com~apple~CloudDocs/Dev/vnpy"
os.chdir(PROJECT_DIR)

session = requests.Session()
session.headers.update({
    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36',
    'Referer': 'https://quote.eastmoney.com/',
})

BASE = "https://push2.eastmoney.com/api/qt/clist/get"
UT = "bd1d9ddb04089700cf9c27f6f7426281"

def eastmoney_get(params, max_retries=5):
    """带重试的东方财富API请求"""
    for attempt in range(max_retries):
        try:
            resp = session.get(BASE, params=params, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                if data.get('rc') == 0:
                    return data
            time.sleep(2)
        except Exception as e:
            if attempt < max_retries - 1:
                delay = 3 * (2 ** attempt)
                print(f"    重试{attempt+1}/{max_retries}: {str(e)[:50]}...等待{delay}s", flush=True)
                time.sleep(delay)
            else:
                print(f"    ❌ 失败: {str(e)[:80]}", flush=True)
    return None

# Step 1: 获取所有概念板块名称和代码
print("📋 获取概念板块列表...", flush=True)
concept_list = []
page = 1
while True:
    params = {
        'pn': page, 'pz': 100, 'po': 1, 'np': 1,
        'ut': UT, 'fltt': 2, 'invt': 2, 'fid': 'f3',
        'fs': 'm:90+t:3+f:!50',
        'fields': 'f12,f14'
    }
    data = eastmoney_get(params)
    if not data or not data.get('data') or not data['data'].get('diff'):
        break
    
    for item in data['data']['diff']:
        concept_list.append((item['f12'], item['f14']))
    
    total = data['data'].get('total', 0)
    if page * 100 >= total:
        break
    page += 1
    time.sleep(1)

print(f"✅ 获取 {len(concept_list)} 个概念板块", flush=True)

# Step 2: 查找目标概念
targets = {
    '人工智能': ['人工智能'],
    '固态电池': ['固态电池'],
    '存储芯片': ['存储芯片'],
    '机器人': ['机器人执行器', '人形机器人', '机器人概念', '虚拟机器人'],
    '高带宽内存': ['高带宽内存'],
}

concept_codes = {}  # {concept_name: [code1, code2, ...]}
for concept_name, search_names in targets.items():
    codes = []
    for code, cname in concept_list:
        for sn in search_names:
            if sn in cname:
                codes.append((code, cname))
                break
    concept_codes[concept_name] = codes
    print(f"  {concept_name}: {[f'{c}({n})' for c,n in codes]}", flush=True)

# Step 3: 获取每个概念的成分股
all_concept_stocks = set()

for concept_name, codes in concept_codes.items():
    stocks = set()
    for code, cname in codes:
        print(f"  获取 {cname}({code})...", end=" ", flush=True)
        
        page = 1
        while True:
            params = {
                'pn': page, 'pz': 200, 'po': 1, 'np': 1,
                'ut': UT, 'fltt': 2, 'invt': 2, 'fid': 'f3',
                'fs': f'b:{code}+f:!50',
                'fields': 'f12,f14'
            }
            data = eastmoney_get(params)
            if not data or not data.get('data') or not data['data'].get('diff'):
                break
            
            for item in data['data']['diff']:
                stocks.add(item['f12'])  # f12 = stock code
            
            total = data['data'].get('total', 0)
            if page * 200 >= total:
                break
            page += 1
            time.sleep(0.5)
        
        print(f"{len(stocks)} 只", flush=True)
        time.sleep(2)
    
    # 保存概念文件
    with open(f'concept_{concept_name}.txt', 'w') as f:
        for s in sorted(stocks):
            f.write(f"{s}\n")
    
    all_concept_stocks.update(stocks)
    print(f"  💾 concept_{concept_name}.txt: {len(stocks)} 只", flush=True)
    time.sleep(3)

print(f"\n📊 5个概念合计(去重): {len(all_concept_stocks)} 只")
with open('concept_all_stocks.json', 'w') as f:
    json.dump(sorted(list(all_concept_stocks)), f, ensure_ascii=False)
print("💾 concept_all_stocks.json")
