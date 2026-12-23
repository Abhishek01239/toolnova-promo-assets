"""Rebuild output/history.json from saved Zernio post lists, so a fresh copy never repeats a story.
Usage: python3 scripts/history_from_posts.py page1.json [page2.json ...]  (each file: the JSON answer of GET /posts)"""
import json,os,re,sys
def rows(paths):
    out=[]
    for p in paths:
        for x in json.load(open(p)).get("posts",[]):
            m=x.get("metadata") or {}; t=x.get("title") or next((q.get("platformSpecificData",{}).get("title") for q in x.get("platforms",[])),"") or ""
            if m.get("studio")!="oneblock": continue
            out.append(dict(id=x.get("_id"),title=re.sub(r"[^\x20-\x7e]","",t).strip(),signature="",actions=[a for a in (m.get("actions") or "").split(",") if a],when=x.get("scheduledFor") or x.get("createdAt") or ""))
    return sorted(out,key=lambda r:r["when"])
if __name__=="__main__":
    d=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","output"); os.makedirs(d,exist_ok=True); r=rows(sys.argv[1:])
    json.dump(r,open(d+"/history.json","w"),indent=1); print(len(r),"One Block posts in history")
