import akshare as ak
print("akshare loaded")
concepts = ak.stock_board_concept_name_em()
print('概念数量:', len(concepts))
targets = ['人工智能', '固态电池', '存储芯片', '机器人', '高带宽内存']
for t in targets:
    match = concepts[concepts['板块名称'].str.contains(t)]
    if len(match) > 0:
        print(f'{t}: {match["板块名称"].tolist()}')
    else:
        print(f'{t}: 未找到')
