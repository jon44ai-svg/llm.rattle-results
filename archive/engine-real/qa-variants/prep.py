import json, os, sys
HERE=os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE,"..","..","tokenizer-encode"))
from reference import ReferenceEncoder, UNI2BYTE
vocab=[]; kinds=[]
for line in open(os.path.join(HERE,"..","..","tokenizer-real","vocab.txt"),encoding="utf-8"):
    k,s=line.rstrip("\n").split("\t",1); kinds.append(int(k)); vocab.append(s)
merges=[tuple(l.rstrip("\n").split(" ")) for l in open(os.path.join(HERE,"..","..","tokenizer-real","merges.txt"),encoding="utf-8")]
enc=ReferenceEncoder(vocab,kinds,merges)
res=json.load(open(os.path.join(HERE,"..","..","tokenizer-real","results.json")))
by={r["id"]:r for r in res["results"]}
# verify encoder reproduces baseline system+question (ordinary empty-think)
for r in res["results"]:
    ids=enc.assemble_chatml(151644,151645,res["system"],r["prompt"],empty_think=True)
    assert ids==r["chatml_ids"], r["id"]
print("encoder reproduces all 5 baseline chatml_ids exactly")

def date_system(system, question):
    # assemble_chatml empty_think gives ordinary think pieces; replace last 6 with special-think 4
    ids=enc.assemble_chatml(151644,151645,system,question,empty_think=True)
    assert ids[-6:]==[13708,766,1339,522,26865,1339], ids[-6:]
    return ids[:-6]+[151667,271,151668,271]

def rendered(ids):
    out=bytearray()
    for i in ids:
        if kinds[i] in (3,4): out+=vocab[i].encode()
        else: out+=bytes(UNI2BYTE[c] for c in vocab[i])
    return out.decode()

variants={}
for qid,name in [("js-vs-ts","q3_thinking"),("sqrt-of-i","q5_thinking")]:
    ids=by[qid]["chatml_ids_special_think"]
    assert ids[-4:]==[151667,271,151668,271]
    variants[name]={"question_id":qid,"prompt":by[qid]["prompt"],"gen":256,"ids":ids[:-4]}
sys_q4="You are Qwen, created by Alibaba Cloud. You are a helpful assistant. Today's date is 26-12-2026."
variants["q4_date_system"]={"question_id":"date-dd-mm-yyyy","prompt":by["date-dd-mm-yyyy"]["prompt"],"system":sys_q4,"gen":32,"ids":date_system(sys_q4,by["date-dd-mm-yyyy"]["prompt"])}
sys_q2="You are Qwen, created by Alibaba Cloud. You are a helpful assistant. The current date is 26-12-2026."
variants["q2_date_system"]={"question_id":"potus","prompt":by["potus"]["prompt"],"system":sys_q2,"gen":64,"ids":date_system(sys_q2,by["potus"]["prompt"])}
for name,v in variants.items():
    v["rendered"]=rendered(v["ids"]); v["prompt_len"]=len(v["ids"])
    print(name, "len",len(v["ids"]),"gen",v["gen"],"\n",repr(v["rendered"]),"\n ids",v["ids"])
json.dump(variants,open(os.path.join(HERE,"prompts.json"),"w"),indent=1)
