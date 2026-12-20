"""Print blind prompts compactly: show.py START END (indices into blind.json)."""
import json, sys
b = json.load(open(r"D:\Dev\krillion-solved\data\experiments\chatcurator\blind.json", encoding="utf-8"))
for i in range(int(sys.argv[1]), int(sys.argv[2])):
    p = b[i]
    print(f"#{i} [{p['id']}] {p['text']} (n={len(p['answers'])})")
    print("; ".join(p["answers"]))
    print()
