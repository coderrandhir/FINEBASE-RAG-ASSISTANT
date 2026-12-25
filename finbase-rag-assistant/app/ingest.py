"""PDF -> clean, section-aware, de-duplicated chunks. Metadata comes from document position."""
import re
from pathlib import Path
import pdfplumber

def clean(t):
    t = re.sub(r"\(cid:127\)", "₹", t)
    t = re.sub(r"■(?=\s?\d)", "₹", t).replace("**", "")
    return re.sub(r"[ \t]+", " ", t)

def load(path):
    lines = []
    with pdfplumber.open(path) as pdf:
        for n, page in enumerate(pdf.pages, 1):
            lines += [(n, l) for l in clean(page.extract_text() or "").split("\n")]
    return lines

def build_chunks(data_dir="data"):
    chunks, seen = [], {}
    for path in sorted(Path(data_dir).glob("*.pdf")):
        lines = load(path)
        title, section, cur = lines[0][1], "Overview", None
        blocks = []
        for page, line in lines:
            sec = re.match(r"Section (\d+(?:\.\d+)?):\s*(.*)", line)
            sub = re.match(r"(\d+\.\d+) \D", line)
            faq = re.match(r"(Q\d{3}):", line)
            if "](#" in line: continue
            if sec: section = f"Section {sec[1]}: {sec[2]}"
            if faq: section = f"FAQ {faq[1]}"
            if sec or sub or faq or cur is None:
                head = line if sub else section
                cur = {"doc": path.name, "title": title, "section": head, "page": page, "lines": []}
                blocks.append(cur)
                if sec or sub or faq: continue
            cur["lines"].append(line)
        for b in blocks:
            text = "\n".join(b.pop("lines"))
            if b["section"].startswith("FAQ"):
                flat = " ".join(text.split())
                # drop question tail, internal metadata and the PDF's (sometimes wrong) references
                flat = re.split(r"\[Ref|•", flat)[0]
                flat = re.sub(r"(Under|As per|According to)[^,]*Section [\d.]+,", "", flat)
                text = re.sub(r"\((?:\w+ )+(?:case|inquiry|query|scenario) \d+\)", "", flat).strip()
            if not text.strip(): continue
            # identical apart from numbering = duplicate
            key = (path.name, re.sub(r"\d+(\.\d+)?|\W", "", text) if re.search(r"FAQ|Standards? \d", b["section"]) else text)
            if key in seen: continue
            seen[key] = True
            for i, part in enumerate(split(text)):
                chunks.append({**b, "id": f"{path.stem}-{len(chunks)}", "text": part})
    return chunks

def split(text, size=1400, overlap=2):
    out, cur = [], []
    for line in text.split("\n"):
        if cur and sum(map(len, cur)) + len(line) > size:
            out.append("\n".join(cur)); cur = cur[-overlap:]
        cur.append(line)
    return out + ["\n".join(cur)]
