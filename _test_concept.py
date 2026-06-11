"""Step 0: 测试概念股获取和北交所数据"""
import akshare as ak

# 测试获取概念成分股
concept_map = {
    '人工智能': ['人工智能'],
    '固态电池': ['固态电池'],
    '存储芯片': ['存储芯片'],
    '机器人': ['机器人执行器', '人形机器人', '机器人概念', '虚拟机器人'],
    '高带宽内存': ['高带宽内存'],
}

all_concept_stocks = set()
for concept_key, names in concept_map.items():
    stocks = set()
    for name in names:
        df = ak.stock_board_concept_cons_em(symbol=name)
        codes = set(df['代码'].tolist())
        stocks.update(codes)
    all_concept_stocks.update(stocks)
    print(f"{concept_key}: {len(stocks)} 只股票")

print(f"\n全部概念股合计(去重): {len(all_concept_stocks)}")
print(f"示例: {list(all_concept_stocks)[:10]}")

# 测试获取A股全量列表
print("\n--- 获取A股全量 ---")
df_all = ak.stock_zh_a_spot_em()
print(f"A股总数: {len(df_all)}")

# 创业板+科创板+北交所
cyb = df_all[df_all['代码'].str.startswith('30')]
kcb = df_all[df_all['代码'].str.startswith('688')]
bse = df_all[df_all['代码'].str.startswith(('8','9'))]  # 北交所92xxxx
print(f"创业板(30xxxx): {len(cyb)}")
print(f"科创板(688xxx): {len(kcb)}")
print(f"北交所(8/92xxx): {len(bse)}")
print(f"北交所示例: {bse['代码'].tolist()[:10]}")

# 剔除ST
pool = set()
for _, row in df_all.iterrows():
    code = row['代码']
    name = str(row['名称'])
    if 'ST' in name:
        continue
    if code.startswith('30'):
        pool.add(code)
    elif code.startswith('688'):
        pool.add(code)
    elif code.startswith(('8','92')):
        pool.add(code)

print(f"\n股票池(创业+科创+北交所,剔除ST): {len(pool)}")

# 与概念股交集 -> 预测池
predict_pool = pool & all_concept_stocks
print(f"\n预测股票池(交集): {len(predict_pool)}")
print(f"示例: {sorted(list(predict_pool))[:20]}")

# 测试北交所数据获取
print("\n--- 测试北交所数据 ---")
if predict_pool:
    sample = sorted(list(predict_pool))[0]
    print(f"测试 {sample}...")
    df = ak.stock_zh_a_hist(symbol=sample, period="daily", start_date="20250603", end_date="20260603", adjust="qfq")
    print(f"数据行数: {len(df)}")
    print(df.tail(3))
