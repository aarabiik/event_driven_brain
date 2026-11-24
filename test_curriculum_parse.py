with open("school_code_curriculum.md", "r", encoding="utf-8") as f:
    lines = f.readlines()

items = []
curr = None
mode = None

for line in lines:
    s = line.rstrip("\r\n")
    if s.startswith("[Q]:"):
        if curr: items.append(curr)
        curr = {"q": s[4:].strip(), "c": [], "a": "", "rust": [], "py": [], "cpp": []}
        mode = None
    elif not curr:
        continue
    elif s.startswith("[C]:"):
        raw_c = s[4:].strip()
        curr["c"] = [x.strip() for x in raw_c.split("->") if x.strip()]
        mode = None
    elif s.startswith("[A]:"):
        curr["a"] = s[4:].strip()
        mode = None
    elif s.startswith("[RUST]:"):
        mode = "rust"
    elif s.startswith("[PYTHON]:"):
        mode = "py"
    elif s.startswith("[CPP]:"):
        mode = "cpp"
    elif s.startswith("====") or (s.startswith("#") and mode is None):
        mode = None
    else:
        if mode == "rust":
            curr["rust"].append(s)
        elif mode == "py":
            curr["py"].append(s)
        elif mode == "cpp":
            curr["cpp"].append(s)
        elif mode is None and curr["a"]:
            if s.strip():
                curr["a"] += " " + s.strip()

if curr: items.append(curr)

print(f"Parsed {len(items)} items:")
for i, it in enumerate(items):
    print(f"{i+1}. Q: {it['q'][:35]} | C: {len(it['c'])} | R: {len(it['rust'])} P: {len(it['py'])} C++: {len(it['cpp'])}")
