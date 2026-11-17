"""Transcribe the five supplied interface templates without inventing business values."""
import argparse
from bisect import bisect
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re


NAMES = (("BaseData.json", "BaseData.json"), ("layout-input .json", "layout-input.json"),
         ("layout-output.json", "layout-output.json"), ("route_input .json", "route_input.json"),
         ("route_output.json", "route_output.json"))
STRING = r'"(?:\\.|[^"\\])*"'
COMMENTS = re.compile(STRING + r"|//[^\n]*|\#[^\n]*")
KEYS = re.compile("(" + STRING + r")(\s*:)?")


class Pairs(list):
    pass


def decode(text, filename):
    """Keep key source lines; reject unequal duplicates instead of applying last-wins."""
    source = text.splitlines()
    clean = COMMENTS.sub(lambda m: m[0] if m[0].startswith('"') else "", text)
    lines = clean.splitlines()
    edits = []
    def replace(line, before, after):
        if lines[line-1].strip() != before:
            raise ValueError(f"{filename}:{line}: expected {before!r}")
        lines[line-1] = after
        edits.append({"line":line, "before":before, "after":after})

    if filename.startswith("layout"):
        for i,s in enumerate(lines):
            if re.fullmatch(r'\s*"init":\s*true/false,\s*',s):
                replace(i+1,s.strip(),'"init": null,')
            if s.strip() == '"nextLayouts":':
                replace(i,"]","],")
        if filename == "layout-input.json":
            # End of last batch, followed by end of batches and root object.
            if [s.strip() for s in lines[-3:]] != ["]","]","}"]:
                raise ValueError("unexpected layout-input tail")
            replace(len(lines)-1,"]","}]")
    if filename == "route_input.json":
        for i in (6,10,39,51,63):
            replace(i,"[x1,y1","")
            if not re.fullmatch(r"\],\s*\.\.\.\s+\.\.\.",lines[i].strip()):
                raise ValueError(f"unexpected contour placeholder at {filename}:{i+1}")
            replace(i+1,lines[i].strip(),"")
        for i in (8,12,41,53,65):
            replace(i,"],","null,")
            # Remove the value's opening bracket, preserving the field and its line.
            key_line = {8:5,12:9,41:38,53:50,65:62}[i]
            s = lines[key_line-1].strip()
            if not s.endswith(": ["):
                raise ValueError(f"unexpected contour at {key_line}")
            replace(key_line,s,s[:-1])
        for i in (19,33,60,94,96):
            replace(i,"]" if i in (19,94,96) else "... ...","")
        for i in (34,61):
            replace(i,"]","],")
    clean = "\n".join(lines)
    clean = re.sub(STRING+r"|,\s*(?=[}\]])|\u00a0",lambda m:
                   m[0][1:] if m[0].startswith(",") else " " if m[0]=="\u00a0" else m[0],clean)
    rows = json.loads(clean,object_pairs_hook=Pairs)
    breaks = [i for i,c in enumerate(clean) if c=="\n"]
    tokens = iter((json.loads(m[1]),bisect(breaks,m.start())+1) for m in KEYS.finditer(clean) if m[2])
    locations, duplicates = {"":1}, []
    def walk(value,path):
        if isinstance(value,Pairs):
            obj = {}
            for k,v in value:
                key,line = next(tokens)
                if key != k:
                    raise ValueError("source location mismatch")
                p = f"{path}/{k}"
                previous = locations.get(p)
                locations[p] = line
                val = walk(v,p)
                if k in obj:
                    if type(val)!=type(obj[k]) or val!=obj[k]:
                        raise ValueError(f"{filename}:{line}: conflicting duplicate {p}")
                    duplicates.append(dict(path=p,lines=[previous,line]))
                obj[k] = val
            return obj
        if isinstance(value,list):
            return [walk(v,f"{path}/{i}") for i,v in enumerate(value)]
        return value
    obj = walk(rows,"")
    return obj,locations,dict(structuralEdits=edits,identicalDuplicateKeys=duplicates,
                              sourceLines=len(source))


def intake(docs, locations):
    issues = []
    def note(n,path,message,category="待补"):
        parent = path
        while parent not in locations[n]:
            parent = parent.rpartition("/")[0]
        issues.append(dict(file=n,path=path,sourceLineOrParent=locations[n][parent],
                           category=category,request=message))
    base,original,plan,req,res = docs.values()
    bn,inn,out,rq,rs = docs.keys()
    for p in ("deck/frameID","deck/positionToleranceM","deck/angleToleranceDeg","siteAnchorMap"):
        note(bn,"/"+p,"提供统一坐标基准、有效容差或阵位到路网锚点的版本化映射。")
    for table,field in (("fixres","time"),("cursite","museTimeInterval"),("cursite","vloTimeIntervals")):
        for i,row in enumerate(base[table]):
            note(bn,f"/{table}/{i}/{field}","提供字段字典及空值/零值含义；启用时明确单位、范围与边界。","待释义")
    site_ids = {x["ssitesID"] for x in base["cursite"]}
    for n,d in ((inn,original),(out,plan)):
        for k in ["schemeID","sceStartTime","sceEndTime","baselineVersion","timeZone"]:
            if not d.get(k):
                note(n,"/"+k,"提供该次交换的实际值或可追溯的同版基线。")
        if n==inn:
            for k in ("snapshotRef","eventID"):
                note(n,"/"+k,"提供特情时刻的实况与事件依据，能解析到事件前快照和已发生记录。")
        else:
            for k in ("curTime","eventID","snapshotRef","unAaliResID","unAaliSiteID"):
                note(n,"/"+k,"回包需可追溯到同次事件与快照；无不可变引用时请回传原值。","条件补充")
            for k in ("status","selectedRoutes","score","scoreDetailRef","reason"):
                note(n,"/"+k,{"status":"提供实际整案结论。","reason":"非成功时提供结构化原因与依据。",
                                "selectedRoutes":"成功时提供采用的请求引用，确无移动可为空。",
                                "score":"成功时提供 C、D、L、H。","scoreDetailRef":"成功时提供可复算的评分明细。"}[k])
        tids = defaultdict(list)
        for i,b in enumerate(d["batches"]):
            prefix=f"/batches/{i}"
            if not b.get("batchID"):
                note(n,prefix+"/batchID","提供输入波次标识；旧回包中的示例 1 未证实与此输入同批。")
            for group in ("layouts","nextLayouts"):
                for j,l in enumerate(b[group]):
                    lp=f"{prefix}/{group}/{j}"
                    for k in ("layoutID","init","name"):
                        if l[k] in ("",None):
                            note(n,lp+"/"+k,"填写实际布列标识、名称或唯一初始标志。")
                    for k in ("time","order"):
                        if sum(x[k]==l[k] for x in b["layouts"]+b["nextLayouts"])>1:
                            note(n,lp+"/"+k,"同波次出现相同示意时间或顺序，请提供能唯一定位的计划。","歧义")
                    for aidx,a in enumerate(l["aircrafts"]):
                        ap=f"{lp}/aircrafts/{aidx}"
                        for k in ("sid","stype","ewingStatus"):
                            if not a.get(k):
                                note(n,ap+"/"+k,"提供对象身份、机型或翼状态的实际值。")
                        if a.get("scurSite") and a["pointType"]==0:
                            note(n,ap+"/scurSite","pointType=0 却给出阵位名；确认是未布列还是有效工位，提供业务编号。","歧义")
                        if a.get("flightSite") and (l["type"]!=1 or a["flightSite"] not in site_ids):
                            note(n,ap+"/flightSite","核定目标位适用性及业务编号。","歧义")
                        for k,typ in (("takeoffTime",1),("landingTime",2)):
                            if k in a and l["type"]!=typ:
                                note(n,ap+"/"+k,"与当前布列类型不一致，请确认该示意时间是否适用。","歧义")
                        if "tasks" not in a:
                            note(n,ap+"/tasks","确认是否确无任务；缺列表不能按 [] 验收。")
                        for tix,t in enumerate(a.get("tasks",[])):
                            tp=f"{ap}/tasks/{tix}"
                            tids[t["taskID"]].append(tp+"/taskID")
                            if sum(j["sname"]==t["taskType"] for j in base["job"])!=1:
                                note(n,tp+"/jobTemplateID","作业名称不能唯一匹配基础目录，提供真实模板关联。")
                            for k in ("resourceID","auxResourceID"):
                                if not t.get(k):
                                    note(n,tp+"/"+k,"指明不适用、待分配或实际占用实例；依所需资源类型核对。")
                            if n==inn and t.get("statue")=="1":
                                note(n,tp+"/executionSegments","提供执行段的实际起点、已占用主辅资源和暂停/完成记录。")
                            if n==out:
                                note(n,tp+"/statue","输出实例实况应可回溯；执行中/暂停还应提供 TODotime。")
                                note(n,tp+"/TODotime","若实际为进行中或暂停，请提供本次快照的剩余分钟数字串。","条件补充")
        for paths in tids.values():
            if len(paths)>1:
                for path in paths:
                    note(n,path,"同一 taskID 出现在多条任务记录，需提供稳定实例标识及真实前置关系。","冲突")
    for p in ("aircraft/boundary_0","aircraft/boundary_1","deck"):
        note(rq,"/"+p,"源值仅为坐标变量和省略号，已标 null，请提供完整数值轮廓。")
    for i,ob in enumerate(req["anchors_obstacles"]):
        note(rq,f"/anchors_obstacles/{i}/boundary","源值仅为占位，已标 null，提供完整数值轮廓。")
        note(rq,f"/anchors_obstacles/{i}/ids","确认实际占用锚点。原件为空数组。","待确认")
        note(rq,f"/anchors_obstacles/{i}/angle","原值不能说明角度单位、零向和正向。","待释义")
    note(rq,"/aircraft/angle","提供 angle 的原单位、零向与正向。","待释义")
    for k in ("anchors","anchors_obstacles"):
        note(rq,"/"+k,"当前仅转录示意条目，原件有省略号，请补齐清单。")
    for k in ("start","goal"):
        note(rq,"/"+k,"保留原键和数字串。源注释方向相反，且端点不在已展示锚点中；请确认端点及完整路网。","歧义")
    for k in ("movementID","requestID","sceneVersion","sid","taskID","fromLayoutID","toLayoutID","segmentNo","frameID"):
        note(rq,"/"+k,"提供本次移动、对象、现场或端点的关联依据；taskID 仅显式移动任务适用。")
    for k,msg in (("requestID","回传实际请求键。"),("samplePeriodMs","契约为 20 ms，原结果注释有问号，请确认生成结果的实际周期。"),
                  ("paths","保留每帧四列；须确认原列顺序、单位和完整首末帧。"),
                  ("path_nodes","节点不能在已展示锚点中完整回查；补充对应路网及端点。"),
                  ("cost","补充单次代价的单位和定义。")):
        note(rs,"/"+k,msg)
    return issues


def write_json(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def convert(src,dest):
    docs,locations,manifest = {},{},{}
    for raw,name in NAMES:
        content = (src/raw).read_bytes()
        obj,lines,details = decode(content.decode("utf-8-sig"),name)
        docs[name],locations[name] = obj,lines
        manifest[name] = dict(source=raw,sourceSHA256=sha256(content).hexdigest(),**details)
    base,original,plan,req,res = docs.values()
    if original["baseData"]!={} or plan["baseData"]!={}:
        raise ValueError("expected the original templates with empty baseData")
    original["baseData"] = base
    manifest["layout-input.json"]["baseDataSource"]="BaseData.json（源注释指定）"
    normalized = []
    for i,job in enumerate(base["job"]):
        for key in ("vpreJobs","vmutexJobs"):
            if job[key]==[""]:
                job[key]=[]
                normalized.append(f"/job/{i}/{key}")
    manifest["BaseData.json"]["normalizedEmptyJobLists"]=normalized
    # Template data is not evidence that the example response used the same revision.
    issues = intake(docs,locations)
    issues.append(dict(file="layout-output.json",path="/baseData",sourceLineOrParent=locations["layout-output.json"]["/baseData"],
                       category="待确认",request="输出原值为空对象且没有版本引用；请确认适用版本或提供不可变引用。"))
    for name,d in (("layout-input.json",original),("layout-output.json",plan)):
        for batch in d["batches"]:
            for layout in batch["layouts"]+batch["nextLayouts"]:
                for a in layout["aircrafts"]:
                    if a.get("vusableTimeIntervals")==[{"start":"","end":""}]:
                        a["vusableTimeIntervals"]=[]
                        manifest[name]["normalizedEmptyWindows"]=manifest[name].get("normalizedEmptyWindows",0)+1
    checks = {}
    for group in ("aircraft","cursite","fixres","moveres","job","path"):
        checks[group+"Records"]=len(base[group])
    sites = {s["ssitesID"] for s in base["cursite"]}
    jobs = {j["id"] for j in base["job"]}
    types = {a["stype"] for a in base["aircraft"]}
    rtypes = {r["type"] for r in base["fixres"]+base["moveres"]}
    checks["catalogKeysUnique"]=all(len(set(row[k] for row in base[g]))==len(base[g]) for g,k in
                                  (("cursite","ssitesID"),("aircraft","stype"),("job","id")))
    resources=base["fixres"]+base["moveres"]
    checks["resourceIDsUnique"]=len({r["id"] for r in resources})==len(resources)
    checks["siteAliasesAgree"]=all(row["ssitesid"]==row["ssitesID"] for row in base["cursite"])
    checks["pathSiteAndTypeRefs"]=all(r["startCursite"] in sites and r["stopcursite"] in sites
                                     and r["stype"] in types for r in base["path"])
    checks["resourceSiteRefs"]=all(k in sites for r in base["fixres"] for k in r["zwids"] if k) and all(
                               r["cspos"] in sites for r in base["moveres"])
    checks["nonemptyJobRefs"]=all(k in jobs for j in base["job"] for k in j["vpreJobs"]+j["vmutexJobs"] if k)
    checks["jobResourceTypes"]=all(k in rtypes for j in base["job"] for k in j["vneedResTypes"] if k)
    checks["routeFrameShape"]=all(len(f)==4 and all(type(x) in (int,float) for x in f[:3]) and
                                 type(f[3])==int and f[3] in (0,1) for f in res["paths"])
    dest.mkdir(parents=True,exist_ok=False)
    for name,data in docs.items():
        path = dest/name
        write_json(path,data)
        disk,_,_ = decode(path.read_text(encoding="utf-8"),"strict.json")
        if disk!=data or json.loads(path.read_bytes())!=data:
            raise ValueError(f"round trip failed: {name}")
        manifest[name]["convertedSHA256"]=sha256(path.read_bytes()).hexdigest()
    for raw,name in NAMES:
        if sha256((src/raw).read_bytes()).hexdigest()!=manifest[name]["sourceSHA256"]:
            raise ValueError(f"source changed during import: {raw}")
    write_json(dest/"conversion.json",dict(files=manifest,checks=checks,issues=issues))
    rows=["# 数据提供方逐项补充清单","",
          "行号指桌面原文件。原件缺少某键时给出最近父字段所在行。标准 JSON 中的 null 标记无法从示意文字确定的值；部分数组只包含原文可见记录。未给出的字段不生成占位 ID。","","| 文件 | 原行或父行 | JSON Pointer | 分类 | 待提供或确认 |","|---|---:|---|---|---|"]
    for issue in issues:
        rows.append("| {file} | {sourceLineOrParent} | `{path}` | {category} | {request} |".format(**issue))
    (dest/"供方补充清单.md").write_text("\n".join(rows)+"\n",encoding="utf-8")
    print(json.dumps(dict(directory=str(dest),checks=checks,issues=len(issues)),ensure_ascii=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("destination",type=Path)
    args=parser.parse_args()
    convert(args.source,args.destination)
