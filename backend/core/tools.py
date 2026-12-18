"""External Due Diligence tools: OpenAlex academic API & DuckDuckGo market/red-flag search."""

from __future__ import annotations

import asyncio
import os
import time
from typing import Dict, List, Optional, Tuple

import httpx
from ddgs import DDGS
from pydantic import BaseModel, Field

_ACADEMIC_CACHE: Dict[str, Tuple[float, "OpenAlexReport"]] = {}
_CACHE_TTL_SECONDS = 3600.0


class AcademicPaper(BaseModel):
    """Summary of an academic work returned by OpenAlex."""

    title: str
    publication_year: Optional[int] = None
    cited_by_count: int = 0
    venue: Optional[str] = None
    url: Optional[str] = None


class OpenAlexReport(BaseModel):
    """Academic literature & TRL corroboration summary from OpenAlex."""

    query: str
    status: str  # "live" | "unavailable"
    total_works_found: int = 0
    recent_works_2022_plus: int = 0
    avg_citations_top_papers: float = 0.0
    top_papers: List[AcademicPaper] = Field(default_factory=list)
    error_detail: Optional[str] = None


class WebSearchSnippet(BaseModel):
    """Single DuckDuckGo web search result."""

    title: str
    href: str
    body: str


class MarketRedFlagReport(BaseModel):
    """Market intelligence and red-flag search results via DuckDuckGo."""

    status: str  # "live" | "unavailable"
    market_query: str
    red_flag_query: str
    market_snippets: List[WebSearchSnippet] = Field(default_factory=list)
    red_flag_snippets: List[WebSearchSnippet] = Field(default_factory=list)
    error_detail: Optional[str] = None


async def _query_crossref_fallback(
    client: httpx.AsyncClient,
    query: str,
) -> OpenAlexReport:
    """Fallback to Crossref open academic API when OpenAlex hits 429 rate limits."""
    resp = await client.get(
        "https://api.crossref.org/works",
        params={
            "query": query,
            "rows": 5,
            "sort": "is-referenced-by-count",
            "order": "desc",
            "select": "DOI,title,published,created,is-referenced-by-count,container-title,URL",
        },
    )
    resp.raise_for_status()
    msg = resp.json().get("message", {})
    total_count = int(msg.get("total-results", 0))
    papers: List[AcademicPaper] = []

    for item in msg.get("items", []):
        titles = item.get("title") or []
        title = titles[0] if titles else "Başlıksız Akademik Yayın"
        venues = item.get("container-title") or []
        venue = venues[0] if venues else None
        date_parts = (
            (item.get("published") or {}).get("date-parts")
            or (item.get("created") or {}).get("date-parts")
            or [[]]
        )
        pub_year = int(date_parts[0][0]) if date_parts and date_parts[0] else None
        doi = item.get("DOI")
        url = item.get("URL") or (f"https://doi.org/{doi}" if doi else None)
        papers.append(
            AcademicPaper(
                title=str(title),
                publication_year=pub_year,
                cited_by_count=int(item.get("is-referenced-by-count") or 0),
                venue=str(venue) if venue else None,
                url=url,
            )
        )

    avg_cites = round(sum(p.cited_by_count for p in papers) / len(papers), 1) if papers else 0.0
    recent_in_top = sum(1 for p in papers if (p.publication_year or 0) >= 2022)
    return OpenAlexReport(
        query=f"{query} (Crossref)",
        status="live",
        total_works_found=total_count,
        recent_works_2022_plus=recent_in_top,
        avg_citations_top_papers=avg_cites,
        top_papers=papers,
    )


async def search_openalex_works(
    keywords: List[str],
    technology_summary: str,
    sector: str,
) -> OpenAlexReport:
    """Query OpenAlex API (with caching, 429 retry, and Crossref fallback) for academic papers."""
    clean_terms = [kw.strip() for kw in keywords if kw.strip()]
    if not clean_terms:
        clean_terms = [sector.strip(), " ".join(technology_summary.split()[:5])]
    query = clean_terms[0]

    cache_key = query.lower()
    cached = _ACADEMIC_CACHE.get(cache_key)
    if cached and (time.monotonic() - cached[0]) < _CACHE_TTL_SECONDS:
        return cached[1]

    base_url = "https://api.openalex.org/works"
    api_key = os.getenv("OPENALEX_API_KEY", "").strip()
    headers = {"User-Agent": "DeepTechICMemoAgent/1.0 (mailto:deeptech-dd@example.org)"}
    params: Dict[str, object] = {
        "search": query,
        "sort": "cited_by_count:desc",
        "per-page": 5,
        "select": "id,title,publication_year,cited_by_count,doi,primary_location",
    }
    if api_key:
        params["api_key"] = api_key

    openalex_err: Optional[Exception] = None
    try:
        async with httpx.AsyncClient(timeout=15.0, headers=headers) as client:
            top_resp: Optional[httpx.Response] = None
            for attempt in range(2):
                resp = await client.get(base_url, params=params)
                if resp.status_code == 429 and attempt == 0:
                    retry_after = min(float(resp.headers.get("retry-after", "1.2")), 2.5)
                    await asyncio.sleep(retry_after)
                    continue
                top_resp = resp
                break

            if top_resp is not None and top_resp.status_code == 200:
                top_data = top_resp.json()
                total_count = int(top_data.get("meta", {}).get("count", 0))

                papers: List[AcademicPaper] = []
                for work in top_data.get("results", []):
                    loc = work.get("primary_location") or {}
                    source = loc.get("source") or {}
                    papers.append(
                        AcademicPaper(
                            title=work.get("title") or "Başlıksız Akademik Yayın",
                            publication_year=work.get("publication_year"),
                            cited_by_count=int(work.get("cited_by_count") or 0),
                            venue=source.get("display_name"),
                            url=work.get("doi") or work.get("id"),
                        )
                    )

                avg_cites = (
                    round(sum(p.cited_by_count for p in papers) / len(papers), 1)
                    if papers
                    else 0.0
                )
                recent_in_top = sum(1 for p in papers if (p.publication_year or 0) >= 2022)
                report = OpenAlexReport(
                    query=query,
                    status="live",
                    total_works_found=total_count,
                    recent_works_2022_plus=recent_in_top,
                    avg_citations_top_papers=avg_cites,
                    top_papers=papers,
                )
                _ACADEMIC_CACHE[cache_key] = (time.monotonic(), report)
                return report

            if top_resp is not None:
                try:
                    top_resp.raise_for_status()
                except Exception as exc:
                    openalex_err = exc

            # OpenAlex returned 429 or non-200 -> automatically fall back to Crossref
            report = await _query_crossref_fallback(client, query)
            _ACADEMIC_CACHE[cache_key] = (time.monotonic(), report)
            return report
    except Exception as exc:
        detail = openalex_err or exc
        return OpenAlexReport(
            query=query,
            status="unavailable",
            error_detail=f"Akademik API erişilemedi: {type(detail).__name__}: {detail}",
        )


def _sync_ddgs_search(query: str, max_results: int = 4) -> List[WebSearchSnippet]:
    """Run synchronous DDGS text search safely."""
    snippets: List[WebSearchSnippet] = []
    with DDGS(timeout=8) as ddgs:
        results = ddgs.text(query, max_results=max_results)
        for item in results or []:
            snippets.append(
                WebSearchSnippet(
                    title=str(item.get("title") or "").strip(),
                    href=str(item.get("href") or "").strip(),
                    body=str(item.get("body") or "").strip(),
                )
            )
    return snippets


async def search_market_and_redflags(
    company_name: str,
    sector: str,
    keywords: List[str],
) -> MarketRedFlagReport:
    """Run parallel DuckDuckGo searches for market landscape and red flags."""
    kw_part = keywords[0] if keywords else sector
    market_query = f"{sector} {kw_part} market size competitors"
    red_flag_query = f'"{company_name}" OR "{kw_part}" deep tech risk OR regulation OR bottleneck'

    try:
        market_res, red_flag_res = await asyncio.gather(
            asyncio.to_thread(_sync_ddgs_search, market_query, 4),
            asyncio.to_thread(_sync_ddgs_search, red_flag_query, 4),
        )
        if not red_flag_res:
            fallback_rf_query = f"{sector} {kw_part} regulation supply chain commercialization risk"
            red_flag_res = await asyncio.to_thread(_sync_ddgs_search, fallback_rf_query, 4)
            if red_flag_res:
                red_flag_query = fallback_rf_query
        return MarketRedFlagReport(
            status="live",
            market_query=market_query,
            red_flag_query=red_flag_query,
            market_snippets=market_res,
            red_flag_snippets=red_flag_res,
        )
    except Exception as exc:
        return MarketRedFlagReport(
            status="unavailable",
            market_query=market_query,
            red_flag_query=red_flag_query,
            error_detail=f"DuckDuckGo araması tamamlanamadı: {type(exc).__name__}: {exc}",
        )
