
import ipaddress
import socket

import requests
from urllib.parse import urlparse, urljoin
from bs4 import BeautifulSoup
from ddgs import DDGS
from langchain_core.tools import tool


# ==========================================
# 1. WEB SEARCH TOOL
# ==========================================

@tool
def web_search(query: str, max_results: int = 3) -> str:
    """
    Search the internet for relevant research sources.

    Args:
        query: Research topic or search phrase.
        max_results: Maximum number of search results (1 to 3).
    """

    try:

        query = query.strip()

        if not query:
            return "Search error: Empty search query."

        if len(query) > 500:
            return "Search error: Search query is too long."

        # Enforce maximum search-result limit
        max_results = max(1, min(int(max_results), 3))

        with DDGS() as ddgs:

            results = list(
                ddgs.text(
                    query,
                    max_results=max_results
                )
            )

        if not results:
            return "No relevant search results were found."

        formatted_results = []

        for index, item in enumerate(results, start=1):

            title = item.get("title") or "Title unavailable"
            url = item.get("href") or ""
            snippet = item.get("body") or "Summary unavailable"

            if not url.startswith(("http://", "https://")):
                continue

            formatted_results.append(
                f"SOURCE {index}\n"
                f"Title: {title[:300]}\n"
                f"URL: {url}\n"
                f"Summary: {snippet[:800]}\n"
            )

        if not formatted_results:
            return "No usable URLs were returned by the search engine."

        return (
            "WEB SEARCH RESULTS\n\n"
            + "\n".join(formatted_results)
        )[:4000]

    except Exception as e:

        return (
            "Web search failed. "
            f"Error: {str(e)[:300]}"
        )


# ==========================================
# 2. URL VALIDATION
# ==========================================

def is_safe_public_url(url: str) -> bool:
    """
    Allow only public HTTP/HTTPS URLs.

    Blocks localhost, private IP addresses and
    hostnames resolving to non-public IP addresses.
    """

    try:

        parsed = urlparse(url)

        if parsed.scheme not in ("http", "https"):
            return False

        hostname = parsed.hostname

        if not hostname:
            return False

        if parsed.username or parsed.password:
            return False

        if hostname.lower() == "localhost":
            return False

        # Check literal IP addresses
        try:

            ip = ipaddress.ip_address(hostname)

            if not ip.is_global:
                return False

        except ValueError:

            # Resolve domain name and check returned IP addresses
            addresses = socket.getaddrinfo(
                hostname,
                None,
                type=socket.SOCK_STREAM
            )

            if not addresses:
                return False

            for address in addresses:

                ip = ipaddress.ip_address(address[4][0])

                if not ip.is_global:
                    return False

        return True

    except Exception:
        return False


# ==========================================
# 3. WEB SCRAPING TOOL
# ==========================================

@tool
def scrape_url(url: str) -> str:
    """
    Extract readable text from a public webpage.

    Args:
        url: Full HTTP or HTTPS URL of the webpage.
    """

    try:

        url = url.strip()

        if not url:
            return "Scraping error: URL is empty."

        if not is_safe_public_url(url):
            return (
                "Scraping blocked: Only valid public "
                "HTTP/HTTPS webpage URLs are allowed."
            )

        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 Chrome/120.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml"
        }

        current_url = url
        response = None

        # Follow a limited number of redirects,
        # validating every redirect destination.
        for _ in range(4):

            if not is_safe_public_url(current_url):
                return "Scraping blocked: Unsafe redirect destination."

            response = requests.get(
                current_url,
                headers=headers,
                timeout=(5, 15),
                allow_redirects=False,
                stream=True
            )

            if response.status_code in (301, 302, 303, 307, 308):

                location = response.headers.get("Location")

                response.close()

                if not location:
                    return "Scraping error: Redirect location missing."

                current_url = urljoin(current_url, location)
                continue

            break

        else:
            return "Scraping error: Too many redirects."

        if response is None:
            return "Scraping error: No response received."

        try:

            response.raise_for_status()

            content_type = response.headers.get(
                "Content-Type",
                ""
            ).lower()

            if "text/html" not in content_type and "application/xhtml+xml" not in content_type:
                return (
                    f"Unsupported content type: {content_type}. "
                    "Only HTML webpages are supported."
                )

            # Limit downloaded response size to approximately 2 MB.
            content_length = response.headers.get("Content-Length")

            if content_length and int(content_length) > 2_000_000:
                return "Scraping error: Webpage is too large."

            chunks = []
            downloaded = 0
            max_download = 2_000_000

            for chunk in response.iter_content(chunk_size=8192):

                if not chunk:
                    continue

                downloaded += len(chunk)

                if downloaded > max_download:
                    return "Scraping error: Download limit exceeded."

                chunks.append(chunk)

            html_content = b"".join(chunks)

        finally:
            response.close()

        soup = BeautifulSoup(
            html_content,
            "html.parser"
        )

        # Remove unnecessary webpage elements
        for element in soup([
            "script",
            "style",
            "nav",
            "footer",
            "header",
            "iframe",
            "noscript",
            "form",
            "aside",
            "svg"
        ]):

            element.decompose()

        # Extract page title
        page_title = (
            soup.title.get_text(strip=True)
            if soup.title
            else "Title unavailable"
        )

        # Extract readable webpage text
        page_text = soup.get_text(
            separator=" ",
            strip=True
        )

        page_text = " ".join(page_text.split())

        if not page_text:
            return f"No readable content found at: {current_url}"

        # Keep content compact to reduce LLM context usage
        max_chars = 4000
        page_text = page_text[:max_chars]

        return (
            f"SOURCE TITLE: {page_title[:300]}\n"
            f"SOURCE URL: {current_url}\n"
            f"EXTRACTED CONTENT:\n"
            f"{page_text}\n\n"
            f"NOTE: Extracted text may be incomplete. "
            f"Verify important claims against the original source."
        )

    except requests.Timeout:

        return f"Scraping error: Request timed out for {url}"

    except requests.RequestException as e:

        return (
            f"Scraping error for {url}: "
            f"{str(e)[:300]}"
        )

    except Exception as e:

        return (
            f"Unexpected scraping error: "
            f"{str(e)[:300]}"
        )
