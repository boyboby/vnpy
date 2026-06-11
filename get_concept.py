#!/usr/bin/env python3
"""逐个获取概念股，每个概念独立进程避免限流"""
import os, sys, json, time

for key in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy']:
    os.environ.pop(key, None)
os.environ['no_proxy'] = '*'

import akshare as ak

PROJECT_DIR = "/Users/felix/Library/Mobile Documents/com~apple~CloudDocs/Dev/vnpy"
os.chdir(PROJECT_DIR)

concept_map = {
    '人工智能': ['人工智能'],
    '固态电池': ['固态电池'],
    '存储芯片': ['存储芯片'],
    '机器人': ['机器人执行器', '人形机器人', '机器人概念', '虚拟机器人'],
    '高带宽内存': ['高带宽内存'],
}

all_stocks = set()
for concept_name, names in concept_map.items():
    stocks = set()
    for sub_name in names:
        for attempt in range(5):
            try:
                time.sleep(3 + attempt * 5)
                df = ak.stock_board_concept_cons_em(symbol=sub_name)
                count = len(df)
                stocks.update(df['代码'].tolist())
                print(f"✅ {sub_name}: {count} 只", flush=True)
                break
            except Exception as e:
                err = str(e)[:60]
                if attempt < 4:
                    print(f"  ⏳ {sub_name} 重试{attempt+1}/4: {err}", flush=True)
                    time.sleep(10 * (attempt+1))
                else:
                    print(f"  ❌ {sub_name} 最终失败: {err}", flush=True)
        time.sleep(3)
    
    # 保存概念文件
    with open(f'concept_{concept_name}.txt', 'w') as f:
        for code in sorted(stocks):
            f.write(f"{code}\n")
    
    print(f"💾 concept_{concept_name}.txt: {len(stocks)} 只", flush=True)
    all_stocks.update(stocks)
    time.sleep(5)  # 概念间长延迟

print(f"\n📊 总计: {len(all_stocks)} 只")
# 保存汇总
with open('concept_all_stocks.json', 'w') as f:
    json.dump(sorted(list(all_stocks)), f, ensure_ascii=False)
print("💾 concept_all_stocks.json")
