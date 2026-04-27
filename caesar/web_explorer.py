"""Web Explorer - Web fetching, content extraction, and navigation strategy"""
from collections import Counter
import io
from typing import Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlparse, quote

from bs4 import BeautifulSoup
from curl_cffi import requests
import numpy as np
from PyPDF2 import PdfReader
import trafilatura

from rome.config import LONGER_SUMMARY_LEN
from rome.logger import get_logger
from .brave_search import BraveSearch
from .caesar_config import (MAX_NUM_LINKS, MAX_NUM_VISITED_LINKS, MAX_TEXT_LENGTH,
    REQUESTS_TIMEOUT, REQUESTS_HEADERS, BASELINE_BLOCKED_DOMAINS)


class WebExplorer:
    """Web fetching, content extraction, and navigation strategy for CaesarAgent"""

    def __init__(self, agent, config: Dict = None):
        self.agent = agent
        self.logger = get_logger()
        self.kb_manager = agent.kb_manager
        self._last_fetched_url = None

    # ── Web Fetching ─────────────────────────────────────────────────────

    def is_allowed_url(self, url: str) -> bool:
        """Check if URL is within allowed domains, and not in blocked domains when no allow-list is in effect"""
        parsed = urlparse(url)
        # Always check baseline + user-configured blocked domains
        all_blocked = BASELINE_BLOCKED_DOMAINS + (self.agent.blocked_domains or [])
        if any(d in parsed.netloc for d in all_blocked):
            return False
        if self.agent.allow_all_domains:
            return True
        return any(domain in parsed.netloc for domain in self.agent.allowed_domains)

    def compute_nav_headers(self, url: str, referer_url: Optional[str] = None) -> Dict[str, str]:
        """Compute Referer + Sec-Fetch-Site based on the previous URL.

        If referer_url is given, use it (for parallel callers that know the
        logical previous URL). Otherwise fall back to self._last_fetched_url.

        First fetch: simulate arriving from Google.
        Same host as previous: same-origin navigation.
        Different host: cross-site navigation (also used for same-site —
        we under-report rather than risk a wrong same-origin label).
        """
        prev = referer_url if referer_url is not None else self._last_fetched_url
        if not prev:
            return {'Referer': 'https://www.google.com/', 'Sec-Fetch-Site': 'cross-site'}
        prev_host = urlparse(prev).netloc
        curr_host = urlparse(url).netloc
        site = 'same-origin' if prev_host and prev_host == curr_host else 'cross-site'
        # Percent-encode non-ASCII so latin-1 header encoding (RFC 7230) never raises
        return {'Referer': quote(prev, safe=":/?#[]@!$&'()*+,;=~-._%"), 'Sec-Fetch-Site': site}

    def fetch_html(self, url: str, referer_url: Optional[str] = None) -> Optional[str]:
        """Fetch HTML or PDF content from URL or local file.

        referer_url: optional explicit Referer. Set by parallel callers to
        avoid racing on self._last_fetched_url. When provided, shared state
        is NOT updated (this request isn't part of the sequential navigation).
        """
        try:
            # Local file handling
            if url.startswith('file://'):
                file_path = url[7:]
                if file_path.lower().endswith('.pdf'):
                    with open(file_path, 'rb') as f:
                        text = '\n\n'.join(page.extract_text() for page in PdfReader(f).pages)
                    return f"<html><body><div>{text}</div></body></html>"
                with open(file_path, 'r', encoding='utf-8') as f:
                    return f.read()

            # Remote URL handling — merge static headers with per-request nav headers
            headers = {**REQUESTS_HEADERS, **self.compute_nav_headers(url, referer_url)}
            response = requests.get(
                url,
                impersonate="chrome",  # Matches a modern Chrome browser
                timeout=REQUESTS_TIMEOUT,
                headers=headers,
                allow_redirects=True
            )
            response.raise_for_status()
            if referer_url is None:
                self._last_fetched_url = url

            # PDF detection and extraction
            is_pdf = ('application/pdf' in response.headers.get('content-type', '').lower() or
                      response.content[:4] == b'%PDF')
            if is_pdf:
                text = '\n\n'.join(page.extract_text()
                                  for page in PdfReader(io.BytesIO(response.content)).pages)
                return f"<html><body><div>{text}</div></body></html>"

            return response.text

        except Exception as e:
            self.logger.error(f"Fetch failed for {url}: {e}")
            return None

    def extract_links(self, html: str, base_url: str) -> List[Tuple[str, str]]:
        """Extract links with anchor text"""
        try:
            soup = BeautifulSoup(html, 'html.parser')
        except Exception:
            return []

        links = []
        seen = set()
        base_parsed = urlparse(base_url)
        base_path = f"{base_parsed.scheme}://{base_parsed.netloc}{base_parsed.path}"

        for a in soup.find_all('a', href=True):
            try:
                url = urljoin(base_url, a['href'])
            except Exception:
                continue

            if not self.agent.same_page_links:
                parsed = urlparse(url)
                url_without_fragment = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
                if url_without_fragment == base_path:
                    continue

            text = a.get_text(strip=True)[:LONGER_SUMMARY_LEN] or "[no text]"

            if url not in seen and \
                self.is_allowed_url(url) and \
                url not in self.agent.failed_urls and \
                self.agent.visited_urls.get(url, 0) <= self.agent.max_allowed_revisits and \
                url.startswith('http'):
                links.append((url, text))
                seen.add(url)

        return links

    def extract_text_from_html(self, html: str, max_length: int = MAX_TEXT_LENGTH) -> str:
        """Extract clean text content from HTML using trafilatura for robust boilerplate removal"""
        try:
            text = trafilatura.extract(
                html,
                include_comments=False,
                include_tables=True,
                no_fallback=False,
                favor_recall=True,
            )
            if not text:
                soup = BeautifulSoup(html, 'html.parser')
                for tag in soup(["script", "style"]):
                    tag.decompose()
                text = soup.get_text(separator=' ', strip=True)
            return ' '.join(text.split())[:max_length]
        except Exception as e:
            self.logger.error(f"HTML text extraction failed: {e}")
            return ""

    # ── Navigation Strategy ──────────────────────────────────────────────

    def determine_exploration_strategy(self, kb_context, memory_context) -> Dict:
        """Chooses best exploration strategy based on current knowledge and memory"""
        if self.agent.web_searches_used < self.agent.max_web_searches:
            web_search_option = f"\n4. **WEB_SEARCH** relevant topics to address current exploration insights (remaining uses: {self.agent.max_web_searches - self.agent.web_searches_used}/{self.agent.max_web_searches})"
        else:
            web_search_option = f"\n4. **WEB_SEARCH** (do NOT pick, no uses remaining)"

        query_task = f' that bests answers the starting query: {self.agent.starting_query}' if self.agent.starting_query else '.'
        prompt = f"""Based on accumulated knowledge and navigation patterns, determine the optimal exploration strategy{query_task}

CURRENT EXPLORATION CONTEXT:
- Current iteration: {self.agent.current_iteration}/{self.agent.max_iterations}
- Current depth: {self.agent.current_depth}/{self.agent.max_depth}
- Current page: {self.agent.current_url}
- Web pages visited: {len(self.agent.visited_urls)}
- Average visits per page: {float(np.mean(list(self.agent.visited_urls.values())))}

CURRENT EXPLORATION INSIGHTS:
{kb_context if kb_context else "No exploration insights available."}

HISTORICAL NAVIGATION PATTERNS:
{memory_context if memory_context else "No exploration history available."}

Analyze whether the agent should:
1. **REVISIT** previously visited pages to deepen understanding of relevant known areas
2. **EXPLORE** new un-visited pages to discover novel information or knowledge
3. **BACKTRACK** to the immediate previously visited page to try alternative paths{web_search_option}

Consider:
- Knowledge gaps vs areas of saturation
- Depth of current exploration branch
- Success patterns from previous decisions
- Risk/reward of new exploration vs consolidation

IMPORTANT: Only select WEB_SEARCH if exploration has stagnated and there are still uses remaining. The less uses remaining, the most sparingly WEB_SEARCH should be used.
IMPORTANT: Use your role as a guide on how to respond!

Respond with a JSON object in this exact format:
{{
    "action": "choose one action from EXPLORE, REVISIT, BACKTRACK, or WEB_SEARCH",
    "reasoning": "strategic recommendation of exploration strategy in 2-3 sentences",
    "search_query": "short query to find relevant topics or N/A if not WEB_SEARCH"
}}"""

        try:
            response = self.agent.chat_completion(prompt,
                override_config=self.agent.exploration_llm_config,
                response_format={"type": "json_object"})
            data = self.agent.parse_json_response(response)
            if not data or "action" not in data or "reasoning" not in data or \
                "search_query" not in data:
                raise ValueError("Missing required keys in response")
            return data
        except Exception as e:
            self.logger.error(f"Exploration strategy determination failed: {e}")
            return ""

    def get_web_search_links(self, query: str) -> List[Tuple[str, str]]:
        """Execute web search and return links"""
        if self.agent.web_searches_used >= self.agent.max_web_searches:
            self.logger.error(f"Web search limit reached during exploration: {self.agent.max_web_searches}")
            return []

        try:
            search_engine = BraveSearch(agent=self.agent, config=self.agent.config.get("BraveSearch", {}))
            search_results_url = search_engine.search_and_save([query])
            self.agent.web_searches_used += 1

            html = self.fetch_html(search_results_url)
            if not html: return []

            links = self.extract_links(html, search_results_url)
            self.logger.info(f"Web search '{query}' returned {len(links)} links")
            return links

        except Exception as e:
            self.logger.error(f"Web search during exploration failed for '{query}': {e}")
            return []

    def format_link_options(self, links: List[Tuple[str, str]]) -> Tuple[List[str], List[str]]:
        """Format links into display options, returns (link_options, url_map)"""
        link_options, url_map = [], []

        if self.agent.fancy_link_display:
            parent_url = self.agent._get_parent_url()
            visited_links = [(url, text, self.agent.visited_urls.get(url, 0))
                             for url, text in links
                             if url in self.agent.visited_urls and url != self.agent.current_url]
            new_links = [(url, text)
                         for url, text in links
                         if url not in self.agent.visited_urls and url != self.agent.current_url]

            link_options.extend([
                "- INITIAL STARTING LINK -",
                f"1. [Back to starting LINK] ({self.agent.visited_urls.get(self.agent.starting_url, 0)} visits) {self.agent.starting_url}"
            ])
            url_map.append(self.agent.starting_url)

            if parent_url:
                link_options.extend([
                    "\n- IMMEDIATE PREVIOUS LINK -",
                    f"2. [Back to previous link] ({self.agent.visited_urls.get(parent_url, 0)} visits) {parent_url}"
                ])
                url_map.append(parent_url)

            if visited_links:
                link_options.append("\n- PREVIOUSLY VISITED LINKS -")
                for url, text, visit_count in visited_links[:MAX_NUM_VISITED_LINKS]:
                    link_options.append(f"{len(url_map)+1}. [{text}] ({visit_count} visits) {url}")
                    url_map.append(url)

            if new_links:
                link_options.append("\n- NEW UNEXPLORED LINKS -")
                for url, text in new_links[:MAX_NUM_LINKS]:
                    link_options.append(f"{len(url_map)+1}. [{text}] {url}")
                    url_map.append(url)
        else:
            for url, text in links[:MAX_NUM_LINKS]:
                if url == self.agent.current_url:
                    continue
                visit_count = self.agent.visited_urls.get(url, 0)
                visit_info = f" ({visit_count} visits so far) " if visit_count else " "
                link_options.append(f"{len(url_map)+1}. [{text}]{visit_info}{url}")
                url_map.append(url)

        return link_options, url_map

    def recall_navigation_history(self, kb_context: str = None, num_kb_terms: int = 5) -> str:
        """Recall navigation history with optional context awareness"""
        # Base navigation query
        base_query = "visited domains pages backtracked repeated"

        # If kb_context exists and is substantial, enhance query
        if kb_context:
            # Extract and count key terms
            words = kb_context.lower().split()
            stop_words = {'the', 'a', 'an', 'and', 'or', 'is', 'are', 'was', 'were',
                          'this', 'that', 'with', 'from', 'about', 'has', 'have'}

            # Filter and clean words
            filtered_words = [w.strip('.,!?:;') for w in words
                             if len(w) > 5 and w not in stop_words]

            # Count frequency and get top 5
            word_counts = Counter(filtered_words)
            key_terms = [term for term, count in word_counts.most_common(num_kb_terms)]

            if key_terms:
                # Append up to 5 key terms to base query
                enhanced_query = f"{base_query} {' '.join(key_terms)}"
                return self.agent.recall(enhanced_query)

        # TODO: Use agent memory's summarize_past instead of recall
        # Default is just navigation query
        return self.agent.recall(base_query)

    def select_next_link(self, links: List[Tuple[str, str]]) -> Tuple[Optional[str], str]:
        """Use LLM to select best link, returns (url, reason)"""
        kb_context = memory_context = explore_strategy = ""
        try:
            # TODO: Replace with Qdrant or SummaryIndex?
            if self.agent.starting_query:
                kb_context = self.kb_manager.query(f"In order to answer this query ({self.agent.starting_query}), what should we explore next?")
            else:
                kb_context = self.kb_manager.query("What patterns, gaps, or questions have emerged from our knowledge? What should we explore next?")

            # memory_context = self.agent.recall(
            #     f"What webpages have I frequently visited and has exploration stagnated? What navigation patterns have emerged in relation to the following insights:\n{kb_context}")
            memory_context = self.recall_navigation_history(kb_context)

            if self.agent.use_explore_strategy:
                strat = self.determine_exploration_strategy(kb_context, memory_context)
                if strat['action'] == "WEB_SEARCH":
                    explore_strategy = ""
                    web_search_links = self.get_web_search_links(strat['search_query'])
                    if web_search_links: links = web_search_links
                else:
                    explore_strategy = f"{strat['reasoning']}"

        except Exception as e:
            self.logger.error(f"KB/memory/explore for link selection failed: {e}")

        link_options, url_map = self.format_link_options(links)

        prompt = f"""You are selecting the next webpage link to explore

CURRENT EXPLORATION CONTEXT:
- Current iteration: {self.agent.current_iteration}/{self.agent.max_iterations}
- Current depth: {self.agent.current_depth}/{self.agent.max_depth}
- Web pages visited: {len(self.agent.visited_urls)}
- Average visits per page: {float(np.mean(list(self.agent.visited_urls.values())))}
- Current URL: {self.agent.current_url}

CURRENT EXPLORATION INSIGHTS:
{kb_context if kb_context else "No exploration insights available."}

HISTORICAL EXPLORATION PATTERNS:
{memory_context if memory_context else "No exploration history available."}

EXPLORATION STRATEGY:
{explore_strategy if explore_strategy else "No exploration strategy available"}

AVAILABLE PATHS FORWARD:
{'\n'.join(link_options)}

TASK: Based on current exploration context/insights, historical exploration patterns, and exploration strategy, which page link is the most interesting, deepens understanding, and offers the most promising direction to explore?

IMPORTANT: Use your role as a guide on how to respond!

Respond with a JSON object in this exact format:
{{
    "choice": <number from 1 to {len(url_map)}>,
    "reason": "<brief explanation of why this path is promising>"
}}

Your response must be valid JSON only, nothing else."""

        try:
            response = self.agent.chat_completion(
                prompt,
                override_config=self.agent.exploration_llm_config,
                response_format={"type": "json_object"}
            )
            decision = self.agent.parse_json_response(response)
            if decision and 'choice' in decision:
                choice_num = max(0, min(int(decision['choice']) - 1, len(url_map) - 1))
                url = url_map[choice_num]
                reason = decision.get('reason', 'No reason provided')
                return url, reason
        except Exception as e:
            self.logger.error(f"LLM decision failed: {e}")

        return url_map[0] if url_map else None, "Fallback due to error"
