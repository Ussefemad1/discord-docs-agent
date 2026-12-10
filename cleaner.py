import re

from loader import load_docs

COMPONENTS = [
    "Card", "CardGroup", "Accordion", "AccordionGroup", "Step", "Steps",
    "Info", "Warning", "Note", "Tip", "Check", "Tabs", "Tab",
    "LinkButton", "ManualAnchor", "YouTubeEmbed",
    "WrenchIcon", "GlobeEarthIcon", "ForumIcon",
]

FRONTMATTER = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)
TITLED_TAG = re.compile(r"<(?:Card|Accordion|Step|Tab)\b[^\n]*?title=\"([^\"]*)\"[^\n]*>")
COMPONENT_TAG = re.compile(r"</?(?:" + "|".join(COMPONENTS) + r")\b[^\n]*?/?>")
HTML_IMG = re.compile(r"<img\b[^>]*?alt=\"([^\"]*)\"[^>]*/?>")
MD_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
RELATIVE_LINK = re.compile(r"\[([^\]]+)\]\((?:/|\.|#)[^)]*\)")
VIDEO_EMBED = re.compile(r"<YouTubeEmbed\b.*?title=\"([^\"]*)\".*?/>", re.DOTALL)

BASE_URL = "https://discord.com/developers/"


def parse_frontmatter(text):
    match = FRONTMATTER.match(text)
    if not match:
        return {}, text
    meta = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip().strip("\"'")
    return meta, text[match.end():]


def clean_line(line):
    line = TITLED_TAG.sub(r"\1", line)
    line = COMPONENT_TAG.sub("", line)
    line = HTML_IMG.sub(r"Image: \1", line)
    line = MD_IMAGE.sub(r"Image: \1", line)
    line = RELATIVE_LINK.sub(r"\1", line)
    return line


def clean_body(body):
    body = VIDEO_EMBED.sub(r"Video: \1", body)
    lines = []
    in_code = False
    for line in body.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
            lines.append(line.strip())
            continue
        if in_code:
            lines.append(line)
            continue
        if line.startswith("import ") or line.strip() == "---":
            continue
        lines.append(clean_line(line).strip())
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def clean_doc(doc):
    meta, body = parse_frontmatter(doc["text"])
    return {
        "source": doc["source"],
        "url": BASE_URL + doc["source"].removesuffix(".mdx"),
        "title": meta.get("title", doc["source"]),
        "description": meta.get("description", ""),
        "text": clean_body(body),
    }


def clean_docs():
    return [clean_doc(doc) for doc in load_docs()]


if __name__ == "__main__":
    raw = load_docs()
    cleaned = clean_docs()
    before = sum(len(d["text"]) for d in raw)
    after = sum(len(d["text"]) for d in cleaned)
    print(f"{len(cleaned)} docs, {before:,} -> {after:,} chars\n")
    for doc in cleaned:
        print(f"{doc['title']}  ({doc['url']})")
    sample = next(d for d in cleaned if d["source"].endswith("linked-roles.mdx"))
    print("\n" + sample["text"][:1200])
