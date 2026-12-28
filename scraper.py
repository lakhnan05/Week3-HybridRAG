from pathlib import Path
import requests
from bs4 import BeautifulSoup

DEFAULT_URL = "https://agritech.tnau.ac.in/expert_system/paddy/Schemes.html"
DEFAULT_OUTPUT = Path("data/scraped_schemes.md")
HEADERS = {"User-Agent": "Mozilla/5.0"}


def scrape_tnau_schemes(url: str = DEFAULT_URL, output_path: Path = DEFAULT_OUTPUT) -> Path:
    """Fetch TNAU schemes HTML and write cleaned text/rows to Markdown."""
    response = requests.get(url, headers=HEADERS, timeout=30)
    response.raise_for_status()
    response.encoding = response.apparent_encoding or "utf-8"

    soup = BeautifulSoup(response.text, "html.parser")
    content = soup.body or soup

    for tag in content(["script", "style", "nav", "footer", "noscript"]):
        tag.decompose()

    blocks: list[str] = []
    for tr in content.find_all("tr"):
        cells = [
            " ".join(td.get_text(" ", strip=True).split()).replace("|", "\\|")
            for td in tr.find_all(["th", "td"], recursive=False)
        ]
        cells = [c for c in cells if c]
        if cells:
            blocks.append("| " + " | ".join(cells) + " |")

    body = "\n".join(blocks) if blocks else content.get_text(separator="\n", strip=True)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(f"# Tamil Nadu Agricultural Schemes\n\n{body}\n", encoding="utf-8")
    return output_path


if __name__ == "__main__":
    saved = scrape_tnau_schemes()
    print(f"Scraping completed successfully: {saved.resolve()}")