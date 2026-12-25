"""Retrieval metrics always; answer, citation and abstention metrics when GEMINI_API_KEY is set."""
import json, time
from app.rag import Assistant

bot, qs = Assistant(), json.load(open("eval/questions.json"))
norm = lambda s: s.lower().replace(" ", "")
ans = [x for x in qs if x["doc"]]
for k in (1, 3, 6):
    hit = ev = rr = 0
    for x in ans:
        hits = bot.retriever.search(x["q"], k)
        good = [i for i, c in enumerate(hits, 1) if c["doc"] == x["doc"] and norm(x["must"]) in norm(c["text"])]
        hit += any(c["doc"] == x["doc"] for c in hits); ev += bool(good); rr += 1 / good[0] if good else 0
    print(f"k={k} doc_hit={hit/len(ans):.2f} evidence_recall={ev/len(ans):.2f} MRR={rr/len(ans):.2f}")
if bot.client:
    correct = cited = grounded = abstain = 0
    for x in qs:
        r = bot.ask(x["q"]); time.sleep(5)
        if not x["doc"]: abstain += r["status"] == "not_found"; continue
        ok = norm(x["must"]) in norm(r["answer"]); correct += ok
        cited += any(s["document"] == x["doc"] for s in r["sources"]); grounded += r["status"] == "grounded"
        if not ok: print("CHECK:", x["q"], "->", r["answer"])
    n = len(ans)
    print(f"keyword_correct={correct/n:.2f} citation_acc={cited/n:.2f} number_grounded={grounded/n:.2f} abstention={abstain/(len(qs)-n):.2f}")
