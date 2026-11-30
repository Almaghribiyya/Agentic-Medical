import json
import re
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .contracts import Evidence

DOMAINS = ("who.int", "cdc.gov", "kemkes.go.id", "medlineplus.gov")


def search_web(query, key):
    terms = set(re.findall(r"\w+", query.casefold()))
    request = Request(
        "https://api.tavily.com/search",
        data=json.dumps({
            "query": query[:300], "search_depth": "basic", "max_results": 3,
            "include_domains": list(DOMAINS), "include_raw_content": True,
            "include_answer": False, "auto_parameters": False,
        }).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urlopen(request, timeout=8) as response:
        result = json.loads(response.read(1_000_000))
    evidence = []
    for item in result.get("results", [])[:3]:
        url = item.get("url", "")
        parsed = urlsplit(url)
        host = parsed.hostname or ""
        if parsed.scheme != "https" or not any(
            host == domain or host.endswith("." + domain) for domain in DOMAINS
        ):
            continue
        raw = item.get("raw_content")
        if not isinstance(raw, str) or not raw.strip():
            continue
        lines = [line.strip() for line in raw[:50_000].splitlines() if len(line.strip()) >= 40]
        if not lines:
            continue
        excerpt = max(lines, key=lambda line: len(terms.intersection(re.findall(r"\w+", line.casefold()))))
        evidence.append(Evidence(
            f"W{len(evidence) + 1}", str(item.get("title") or host),
            excerpt[:1800], url=url,
        ))
    return evidence
