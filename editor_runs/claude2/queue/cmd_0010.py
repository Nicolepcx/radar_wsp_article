# print texts 0-4 as JSON strings for pasting
json.dump(dict(texts=[t for t,m in S],meta=[m for t,m in S]),open(os.path.join(WORK,'tf1_compact.json'),'w'))
print(',\n'.join(json.dumps(t,ensure_ascii=False) for t,m in S[:5]))
