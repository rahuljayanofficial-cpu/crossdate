"""Fills README.md and docs/UNROLL.md (and the submission form, where its template is at hand) from results.json.

    python docs/build.py                 write the files and list the names that are still open
    python docs/build.py --links [FILES_URL]   also: does every address in the pages answer, and every file and picture they name exist? With a value,
                                         FILES_URL is set to it first (https://github.com/<login>/crossdate/releases/download/<tag>)

One figure lives in one place: change it in docs/results.json and build again. A name without a value stays as {NAME}.
SCORES in results.json holds the score of every height and start by kind; tests/test_scores.py checks the pages against it.
"""
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

DOCS = Path(__file__).resolve().parent
sys.path.insert(0, str(DOCS))
import chart  # noqa: E402

REPO = DOCS.parent
FORM = Path(os.environ["CROSSDATE_FORM"]) if os.environ.get("CROSSDATE_FORM") else None
NAME = re.compile(r"\{([A-Z][A-Z0-9_]*)\}")


def links(values):
    """Every address of the release and of the repository from the one value FILES_URL, https://github.com/<login>/crossdate/releases/download/<tag>."""
    m = re.fullmatch(r"https://github\.com/([^/]+)/([^/]+)/releases/download/([^/]+)/?", values.get("FILES_URL") or "")
    if not m:
        return {}
    login, repo, tag = m.groups()
    home = f"https://github.com/{login}/{repo}"
    return {"FILES_URL": f"{home}/releases/download/{tag}", "REPO_URL": home, "RELEASE_URL": f"{home}/releases/tag/{tag}", "SHOW_URL": f"https://{login.lower()}.github.io/{repo}/show/"}


BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/"


def fill(text, values):
    return NAME.sub(lambda m: values.get(m.group(1)) or m.group(0), text)


def answers(url):
    """None if the address answers, else what came instead"""
    ask = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Range": "bytes=0-0"})
    try:
        with urllib.request.urlopen(ask, timeout=30):
            return None
    except urllib.error.HTTPError as e:
        return None if e.code == 416 else f"{e.code}"
    except OSError as e:
        return repr(e)


def check_links(pages, files_url):
    """[(page, target, what is wrong)] for the addresses and the files named in the pages, and for every file listed in the release's SHA256SUMS"""
    asked, bad = {}, []
    for page in pages:
        text = page.read_text(encoding="utf-8")
        for url in sorted(set(re.findall(r"https?://[^\s)\"'>`]+", text))):
            url = url.rstrip(".,;:").split("#")[0]
            if url == BUCKET:        # a folder of the bucket, named so that the paths below it can be short: it never answers by itself
                continue
            if url not in asked:
                asked[url] = answers(url)
            if asked[url]:
                bad.append((page.name, url, asked[url]))
        for target in re.findall(r"\]\(([^)#\s]+)[^)]*\)", text):
            if not target.startswith("http") and not (page.parent / target).exists():
                bad.append((page.name, target, "no such file"))
    if files_url and not asked.get(f"{files_url}/SHA256SUMS", "not named in a page"):
        with urllib.request.urlopen(f"{files_url}/SHA256SUMS", timeout=30) as r:
            for name in (line.split()[-1].lstrip("*") for line in r.read().decode().splitlines() if line.strip()):
                asked[name] = answers(f"{files_url}/{name}")
                if asked[name]:
                    bad.append(("SHA256SUMS", name, asked[name]))
    print(f"{len(asked)} addresses asked, {len(bad)} wrong")
    return bad


def main(argv):
    if argv[:1] == ["--links"] and len(argv) > 1:
        if not links({"FILES_URL": argv[1]}):
            sys.exit("FILES_URL must look like https://github.com/<login>/crossdate/releases/download/<tag>")
        f = DOCS / "results.json"
        data = json.loads(f.read_text(encoding="utf-8"))
        data["FILES_URL"] = [argv[1].rstrip("/")]
        f.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    data = json.loads((DOCS / "results.json").read_text(encoding="utf-8"))
    data.pop("SCORES", None)
    values = {name: entry[0] for name, entry in data.items()}
    made = links(values)
    values |= made
    pairs = [(DOCS / "README.tmpl.md", REPO / "README.md"), (DOCS / "UNROLL.tmpl.md", DOCS / "UNROLL.md")]
    if FORM:
        pairs += [(t, FORM / t.name.replace(".tmpl", "")) for t in sorted(FORM.glob("*.tmpl.md"))]
    used, open_names = set(), {}
    chart.draw(DOCS)
    for template, out in pairs:
        text = template.read_text(encoding="utf-8")
        used |= set(NAME.findall(text))
        filled = fill(text, values)
        out.write_text(filled, encoding="utf-8", newline="\n")
        open_names[out.name] = sorted(set(NAME.findall(filled)))
    for out, names in open_names.items():
        print(f"{out}: {len(names)} open: {' '.join(names)}")
    print("used in a template but not in results.json:", " ".join(sorted(used - set(data) - {"REPO_URL", "RELEASE_URL", "SHOW_URL"})) or "none")
    print("in results.json but used nowhere:", " ".join(sorted(set(data) - used)) or "none")
    if argv[:1] == ["--links"]:
        bad = check_links([out for _, out in pairs] + [p for p in sorted(DOCS.glob("*.md")) if not p.name.endswith(".tmpl.md") and p != DOCS / "UNROLL.md"],
                          values.get("FILES_URL"))
        for row in bad:
            print("WRONG", *row)
        still = sum(map(len, open_names.values()))
        print("all filled and all answer" if not bad and not still else "NOT READY")
        return int(bool(bad or still))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
