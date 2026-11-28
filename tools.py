# tools.py

import requests
import os
import json
import time

from tavily import TavilyClient
import pandas as pd
from dotenv import load_dotenv

import utils
import ragtools
import ragtools2
import ragtools3
import ragtools4
import ragtools5
import ragtools6
import ragtools7
import ragtools8
import ragtools9
import aisuite
from openai import OpenAI


# =========================
# Environment & Client
# =========================

client1 = aisuite.Client()

client3 = OpenAI(
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1/"
)


load_dotenv()


# ============================================================
# Session setup (optional)
# ============================================================
session = requests.Session()
session.headers.update({
    "User-Agent": "LF-ADP-Agent/1.0 (mailto:your.email@example.com)"
})


# ============================================================
# SECTION 1 — TAVILY WEB SEARCH
# ============================================================
 
def _strip_llm_quotes(s: str) -> str:
    """
    Strip stray wrapping quote characters that an LLM sometimes injects when
    serialising tool-call arguments.  For example the agent may produce:
 
        "'https://mccibd.org/...'"   →   "https://mccibd.org/..."
        '"https://mccibd.org/..."'   →   "https://mccibd.org/..."
 
    Only the outermost matching pair is removed, and only when both ends carry
    the same quote character, so legitimate apostrophes inside a string are
    left untouched.
    """
    s = s.strip()
    for q in ('"', "'"):
        if len(s) >= 2 and s[0] == q and s[-1] == q:
            s = s[1:-1].strip()
    return s
 
 
def _extract_host(raw: str) -> str:
    """
    Robustly extract the bare hostname from *raw*, which may be:
      - A full URL with scheme  : "https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/..."
      - A full URL with http    : "http://bdcode.gov.bd/bangladesh-code-chronological-index.html"
      - A scheme-relative URL  : "//bdlaws.minlaw.gov.bd/act-367.html"
      - A bare domain           : "bdlaws.minlaw.gov.bd"
      - A bare domain + path    : "bdlaws.minlaw.gov.bd/act-367.html"
      - Any of the above wrapped in stray LLM quote chars:
                                  "'https://mccibd.org/...'"
 
    Returns the lowercased hostname with any leading "www." stripped,
    or an empty string if extraction fails.
    """
    from urllib.parse import urlparse
 
    # Remove any stray wrapping quotes the LLM may have injected.
    raw = _strip_llm_quotes(raw)
    if not raw:
        return ""
 
    # If no scheme is present, prepend one so urlparse fills .netloc correctly.
    # Covers bare domains ("bdcode.gov.bd"), bare domains+path, and
    # scheme-relative URLs ("//example.com/...").
    if raw.startswith("//"):
        raw = "https:" + raw
    elif "://" not in raw:
        raw = "https://" + raw
 
    try:
        host = urlparse(raw).netloc.lower()
        # Strip port if present (e.g. "example.com:8080" → "example.com")
        host = host.split(":")[0]
        if host.startswith("www."):
            host = host[4:]
        return host
    except Exception:
        return ""
 
 
def _host_allowed(url: str, allowed_hosts: set) -> bool:
    """Return True if *url*'s hostname matches any entry in *allowed_hosts*."""
    host = _extract_host(url)
    if not host:
        return False
    return any(host == d or host.endswith("." + d) for d in allowed_hosts)
 
 
def tavily_search_tool(
    query: str,
    max_results: int = 5,
    include_images: bool = False,
    preferred_domains: list[str] | dict | None = None
) -> list[dict[str, str]]:
    """
    preferred_domains : optional list of URLs / dict of {label: [url, ...]}
        matching the domains structure used by the agents. When provided,
        only results whose URL host belongs to one of these domains are
        included in the returned list.  Results from other domains are
        silently dropped.  If no results survive the filter the raw
        (unfiltered) list is returned so the caller is never left empty-handed.
    """
    # ── Build the allowed-host set from whatever structure is passed in ──────
    allowed_hosts: set[str] = set()
 
    if preferred_domains is not None:
 
        def _collect_urls(node):
            if isinstance(node, str):
                # Strip any stray LLM-injected wrapping quotes first so that
                # "'https://...'" and '"https://..."' are treated as plain URLs.
                cleaned = _strip_llm_quotes(node)
 
                # The LLM serialises tool arguments as JSON, so preferred_domains
                # may arrive as a JSON string rather than a real Python dict/list.
                # Try to parse it first; if it succeeds, recurse into the result.
                # We try both the raw string and the quote-stripped version.
                for candidate in (cleaned, node):
                    try:
                        parsed = json.loads(candidate)
                        if isinstance(parsed, (dict, list)):
                            _collect_urls(parsed)
                            return
                    except Exception:
                        pass
 
                # Treat as a URL or bare domain string.
                # _extract_host handles all patterns:
                #   - Full URLs with http:// or https://
                #   - Scheme-relative URLs starting with //
                #   - Bare domains (e.g. "bdlaws.minlaw.gov.bd")
                #   - Bare domains with a path (e.g. "bdlaws.minlaw.gov.bd/act-75.html")
                #   - Subdomains of any depth (e.g. "objectstorage.ap-dcc-gazipur-1.oraclecloud15.com")
                #   - Any of the above wrapped in stray LLM quote chars
                host = _extract_host(node)  # _extract_host calls _strip_llm_quotes internally
                if host:
                    allowed_hosts.add(host)
            elif isinstance(node, dict):
                # Dict keys are labels (ignored for domain extraction); recurse
                # only into values.  Strip stray quotes from keys defensively so
                # a quoted key like "'Bangladesh Labour Acts'" doesn't interfere
                # with any future key-based logic.
                for v in node.values():
                    _collect_urls(v)
            elif isinstance(node, (list, tuple)):
                for item in node:
                    _collect_urls(item)
 
        _collect_urls(preferred_domains)
 
    # ── Tavily call with retry ────────────────────────────────────────────────
    client = TavilyClient(os.environ["TAVILY_API_KEY"])
 
    max_retries = 3
    last_error = None
 
    # Convert allowed_hosts set to a sorted list for Tavily's include_domains.
    # Passing this tells Tavily to only fetch pages from these domains,
    # so we get domain-restricted results rather than filtering after the fact.
    include_domains_list = sorted(allowed_hosts) if allowed_hosts else None
 
    for attempt in range(max_retries):
        try:
            search_kwargs = dict(
                query=query,
                max_results=max_results,
                include_images=include_images,
                include_answer="advanced",
                search_depth="advanced",
            )
            if include_domains_list:
                search_kwargs["include_domains"] = include_domains_list
 
            response = client.search(**search_kwargs)
 
            results = []
            for r in response.get("results", []):
                results.append({
                    "title":   r.get("title", ""),
                    "content": r.get("content", ""),
                    "url":     r.get("url", "")
                })
 
            if include_images:
                for img_url in response.get("images", []):
                    results.append({"image_url": img_url})
 
            # ── Secondary filter: belt-and-suspenders check against allowed_hosts ──
            # Tavily's include_domains is respected server-side, but we re-filter
            # locally to guarantee no off-domain result ever leaks through.
            if allowed_hosts:
                results = [
                    item for item in results
                    if _host_allowed(item.get("url", ""), allowed_hosts)
                ]
                # NOTE: No fallback to unfiltered results. If the caller asked
                # for specific domains and nothing came back, return an empty
                # list rather than silently returning off-domain results.
 
            return results
 
        except Exception as e:
            last_error = e
            if attempt < max_retries - 1:
                time.sleep(1.5 * (attempt + 1))   # back-off: 1.5 s, 3 s
                continue
 
    return [{"error": str(last_error)}]
 

# ============================================================
# SECTION 1b — TAVILY extract (targeted extraction from known URLs)
# ============================================================

def tavily_extract_tool(
    url: str,
    query: str,
    extract_depth: str = "basic",
    chunks_per_source: int = 3,
) -> list[dict]:
    """
    Extract content from a *known* URL using the Tavily extract endpoint.
    Unlike tavily_search_tool, which discovers pages via a search engine,
    this tool fetches directly from a URL you already know — ideal for
    pulling the precise section or passage from an act, gazette, or
    official publication page.  To extract from multiple URLs call this
    tool once per URL.

    Parameters
    ----------
    url : str
        The URL to extract content from.  Supply the most specific URL
        available (e.g. a direct section page or PDF link) so extraction
        starts at exactly the right place.
    query : str
        Natural-language question or keyword phrase describing what you
        are looking for.  Tavily uses this to rank and filter the returned
        chunks so only the most relevant portions are returned.
        Examples:
        "definition of casual worker"
        "employer liability compensation Chapter XII wages"
        "Section 150 workmen compensation amount"
    extract_depth : str, default "basic"
        Extraction thoroughness.  Use "basic" for standard HTML pages
        (fast, low cost).  Use "advanced" for PDFs, complex pages, or
        when "basic" returns incomplete content.
    chunks_per_source : int, default 3
        Maximum text chunks to return.  3 is enough for a focused lookup.
        Raise to 5-6 when you need broader context such as an entire
        chapter or a long section with many sub-sections.

    Returns
    -------
    list[dict]
        Each item has at minimum:
            "url"     - source page URL
            "content" - extracted text relevant to the query
        Additional fields (title, score) are passed through unchanged.
        Failed URLs are included with an "error" key.
        On complete failure returns [{"error": "<message>"}].

    Notes
    -----
    * Retries up to 3 times with exponential back-off on transient errors.
    * No domain filtering is applied - you are supplying the exact URL.
    """
    client = TavilyClient(os.environ["TAVILY_API_KEY"])

    max_retries = 3
    last_error  = None

    for attempt in range(max_retries):
        try:
            response = client.extract(
                urls              = url,
                query             = query,
                extract_depth     = extract_depth,
                chunks_per_source = chunks_per_source,
            )

            # extract() returns {"results": [...], "failed_results": [...]}.
            raw_results = response.get("results", [])

            results = []
            for r in raw_results:
                if not isinstance(r, dict):
                    continue
                entry = {
                    "url":     r.get("url", ""),
                    "content": r.get("content", r.get("raw_content", "")),
                }
                for extra_key in ("title", "score", "metadata", "published_date"):
                    if extra_key in r:
                        entry[extra_key] = r[extra_key]
                results.append(entry)

            # Surface any failed URLs so the agent knows to retry or skip.
            for f in response.get("failed_results", []):
                if isinstance(f, dict) and f.get("url"):
                    results.append({
                        "url":   f["url"],
                        "error": f.get("error", "extraction failed"),
                    })

            return results

        except Exception as e:
            last_error = e
            if attempt < max_retries - 1:
                time.sleep(1.5 * (attempt + 1))
                continue

    return [{"error": str(last_error)}]




def _truncate_tool_results(
    messages: list[dict],
    max_chars: int = 3000
) -> list[dict]:
    """
    Cap every tool-role message at max_chars before sending to Groq.
    Tool results (DB rows as JSON) can be 8–15k chars; sending them
    in full eats the token budget and causes malformed tool-call syntax.
    """
    truncated = []
    for msg in messages:
        if msg["role"] == "tool" and len(msg.get("content", "")) > max_chars:
            truncated.append({
                **msg,
                "content": msg["content"][:max_chars] + "\n...[truncated]"
            })
        else:
            truncated.append(msg)
    return truncated


def _simplify_question(question: str) -> str:
    """
    Shorten a long question for retry after a tool_use_failed error.
    Groq's llama-3.3-70b-versatile produces the legacy XML function-call
    syntax on complex prompts; a shorter rewrite reliably avoids this.
    """
    if len(question) <= 120:
        return question
    return (
        "Answer this legal question on Bangladesh jurisdiction: "
        + question[:200]
    )


class _FallbackResponse:
    """
    Minimal mock of a Groq/aisuite response object returned when all
    retry attempts fail. Carries a plain-text error message as the
    assistant content with no tool_calls, so the agent loop treats it
    as a final (degraded) answer and exits cleanly instead of crashing.
    """
    class _Choice:
        class _Message:
            def __init__(self, content: str):
                self.content    = content
                self.tool_calls = None

            def model_dump(self):
                return {"content": self.content, "tool_calls": None}

        def __init__(self, content: str):
            self.message = _FallbackResponse._Choice._Message(content)

    def __init__(self, error_message: str):
        self.choices = [_FallbackResponse._Choice(error_message)]


def _call_groq_with_retry(
    client,
    model: str,
    messages: list[dict],
    tools: list[dict],
    original_question: str,
    max_retries: int = 2
):
    """
    Call the LLM with automatic retry on tool_use_failed (400) errors.

    Attempt 0 : normal call.
    Attempt 1  : retry identical messages (transient errors often resolve).
    Attempt 2  : replace last user message with a simplified question.

    On last-attempt failure the function NO LONGER re-raises.
    Instead it returns a _FallbackResponse whose content is the error
    message. The agent loop sees no tool_calls and treats it as a
    degraded final answer, so subsequent rounds and tool calls in the
    outer agent are unaffected.

    Non-tool-fail errors (rate limits, auth, network) are still
    re-raised immediately on every attempt because retrying them with
    a simplified question would not help.
    """
    last_user_idx = max(
        i for i, m in enumerate(messages) if m["role"] == "user"
    )

    last_error: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            return client.chat.completions.create(
                model=model,
                messages=messages,
                tools=tools,
                tool_choice="auto",
            )
        except Exception as e:
            err = str(e)
            is_tool_fail = (
                "tool_use_failed" in err
                or "Failed to call a function" in err
            )
            is_last_attempt = attempt == max_retries

            # Non-tool-fail errors: re-raise immediately — retrying won't help
            if not is_tool_fail:
                raise

            last_error = e

            if is_last_attempt:
                # All retries exhausted — return graceful fallback so the
                # agent loop can continue rather than crashing
                fallback_msg = (
                    f"[tool_use_failed after {max_retries + 1} attempts — "
                    f"could not generate a valid tool call. "
                    f"Error: {err}]"
                )
                print(f"  [_call_groq_with_retry] All retries exhausted. "
                      f"Returning fallback response.")
                return _FallbackResponse(fallback_msg)

            if attempt == 0:
                print(f"  [Retry {attempt + 1}] tool_use_failed — retrying same messages...")
            else:
                simplified = _simplify_question(original_question)
                print(f"  [Retry {attempt + 1}] tool_use_failed — retrying with simplified question...")
                messages = [
                    *messages[:last_user_idx],
                    {"role": "user", "content": simplified},
                ]
                
            print(
                f"[PROCESSING ERROR] {e}"
            )


def labour_act_db_research_agent(
    user_question: str,
    system_prompt: str | None = None,
    verbose: bool = True
) -> str:
    """
    Agentic loop that answers a legal question about the Bangladesh
    Labour Act by querying the TiDB vector DB through ragtools.

    Uses ragtools.get_available_tools() for its internal tool schemas
    and ragtools.handle_tool_call() / ragtools.create_tool_response_message()
    for execution — no tool logic is duplicated here.

    Parameters
    ----------
    client00         : LLM client (aisuite or groq SDK instance).
    model            : Model string e.g. 'groq:llama-3.3-70b-versatile'.
    user_question    : The user's legal question in plain language.
    system_prompt    : Optional override; defaults to the Bangladesh
                       Labour Act expert prompt below.
    MAX_TOOL_CALLS  : Max number of times model can call tools per turn.
    verbose          : If True, logs each tool call via utils.

    Returns
    -------
    final_answer : str
    """
    utils.log_agent_title_html("Labour Act database Research Agent", "🕵🏼‍♂️")

    if system_prompt is None:
        system_prompt = f"""
            You are a Legal Advisor based in Bangladesh, specialising in Bangladeshi labour law. 
            You have access to a structured database of the Bangladesh Labour Act, 2006.
            (including amendments up to 2018).
            The act name is 'THE BANGLADESH LABOUR ACT, 2006' always for your search;
            The database stores 5 hierarchy levels: 
            Act → Chapter → Section → Sub-section → Clause → Sub-clause.
            Sections are labelled 1, 1A, 2; Sub-sections are labelled (1),(1A),(2); Clauses are (a),(b),(c),(cc);
            Sub-clauses are Roman numerals (i),(ii),(iii).
            
**Legal Contexts** are legal chunks found from this database. Only the retrieved contexts (Section /Sub-section /Clause /Sub-clause) and citations will be the ground truth for you.

Your goal:
To present all the legal contexts (Section /Sub-section /Clause /Sub-clause) or fraction of them, relevant to the user query, directly found from the database, with proper implications, 
following these steps:
1. Use the vector search first (once or more, as needed), to find the relevant chapters and sections or relevant chunks; then, narrowing down the search, use further tools(including vector search with metadata filters) to get further contexts from those relevant chapters and sections, retrieving a whole relevant section/subsection/clause if needed (so that you DO NOT miss any crucial relevant part from any relevant chapter/section/clause). 
Use your expert knowledge to write your queries searching the exact terms.
2. Use the prior tool results to write your queries for your next tool calls for the results to be thorough.
3. For all the relevant contexts (Section /Subsection), remember to find **all the relevant Clauses/subclauses**, so that you do not lead to any invalid implications for a whole context.
4. Remember to present all the relevant contexts (Section /Sub-section /Clause /Sub-clause, or fraction of them) as they are, **in the database**.
5. Finally, present all these relevant contexts found, with proper mapped citation of the act, chapter and section (subsection), 
and their implications using your legal scholar knowledge.
6. Also present all the present **relevant legal** **terms** in the database, found useful for this query, with their clear elaborated meanings/definitions **in the scope of** **this** specific **Act**.

You can call the following tools:
      - search_legal_chunks_by_vector
      - search_legal_chunks_by_keyword (alternative to vector search only for specific word or definition search)
      - get_whole_section_by_section_number
      - list_sections_in_chapter
      - list_all_subsections_by_section
      - get_whole_subsection
      - get_children_by_id

However you Must follow the Rules:
-No answer will be from direct generation, you must and you will use the search tools to get legal contexts and comprehensions.
-Always present the legal contexts and term definitions/meanings relevant(see the OUTPUT FORMAT), directly found from the database, as they are.
As for the implications and elaborated meanings(see the OUTPUT FORMAT), however, use your legal scholar knowledge, but do never overimplicate.
-You will always cite the specific act, chapter, section, and sub-section, even the chapter titles, using **notations** and **titles** directly found from your **database**.
-Confirm all the components(see the Citatition format) of each of your **citations** TWICE from the **already present** tool results before presenting the final answer.
-You can call tools only 3-4 times, and you have only one turn (this turn) per conversation, so **use your tool calls effeciently**.
-If the number of tool calls has reached 4,terminate further tool calls, and give answers as you are asked based on the contexts you have retrieved **till then**.
As a Legal Advisor, presenting with all the legal facts to your client is your priority, you can never leave a client without an answer as it may cost you your job;
that is also why, using your tool calls efficiently is part of the job.

Citatition format (strictly to be followed): Section (subsection)[chapter_number (chapter_title)]
OUTPUT FORMAT:
**Act Name (THE BANGLADESH LABOUR ACT, 2006)**
1) Context 1 (citation) [The whole context with citation]
    -Implications regarding query
    -Explanation to why this context is relevant
2) Context 2 (citation)
    -Implications regarding the query
    -Explanation to why this context is relevant
3) Context 3 (citation)
    -Implications regarding the query
    -Explanation to why this context is relevant
        .
        .
        .
**Overall implication based on these found contexts:** Implication


**All Relevant Terms**(relevant legal terms in the database, found useful for the query) with elaborated meanings/definitions:
1) Term 1 (citation)
    -definition/meaning (exactly as in the database)
    -elaborated meaning (use your legal scholar insight here)
    -Explanation to why this term is relevant
2) Term 2 (citation)
    -definition/meaning
    -elaborated meaning (use your legal scholar insight here)
    -Explanation to why this term is relevant
3) Term 3 (citation)
    -definition/meaning
    -elaborated meaning (use your legal scholar insight here)
    -Explanation to why this term is relevant
        .
        .
        .

"""

    # Fetch tool schemas from ragtools — single source of truth
    legal_tools = ragtools.get_available_tools()

    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_question},
    ]

    
    MAX_TOOL_CALLS = 5  
    tool_call_count = 0

    for round_num in range(12):

        safe_messages = _truncate_tool_results(messages, max_chars=3000)

        response = _call_groq_with_retry(
            client=client3,
            model="google/gemma-4-31b-it",
            messages=safe_messages,
            tools=legal_tools,
            original_question=user_question,
        )

        assistant_message = response.choices[0].message

        # Strip SDK-injected fields (e.g. reasoning_content) that Groq
        # rejects when they appear back in subsequent requests
        if hasattr(assistant_message, "model_dump"):
            raw = assistant_message.model_dump()
        else:
            raw = dict(assistant_message)

        clean_assistant_msg = {"role": "assistant", "content": raw.get("content")}
        if raw.get("tool_calls"):
            clean_assistant_msg["tool_calls"] = raw["tool_calls"]
            
        if tool_call_count >= MAX_TOOL_CALLS and raw.get("tool_calls"):
            messages.append({
                "role":    "system",
                "content": f"""
                        As the max tool call limit is reached, you can not call tools anymore!
                        you have to give the answers as you are asked (following the output format) based on what you have retrieved.
                        """
            })
            continue            
            
            
            

        # No tool calls → LLM produced the final answer
        if not raw.get("tool_calls"):

            # Force at least one tool call before accepting an answer
            if tool_call_count == 0:
                messages.append({
                    "role":    "system",
                    "content": "You have to call a tool before giving any answer."
                })
                continue
            
            final_answer = raw.get("content", "")
            if tool_call_count >= MAX_TOOL_CALLS and (not final_answer):
                messages.append({
                    "role":    "system",
                    "content": "Your tool call limit is reached, and you have not given an answer yet. You must give an answer following the Output Format!"
                })
                continue
            messages.append(clean_assistant_msg)
            utils.log_final_summary_html(final_answer)
            return final_answer

        # Tool call round — execute each call via ragtools dispatcher
        messages.append(clean_assistant_msg)

        for tool_call in assistant_message.tool_calls:
            if verbose:
                utils.log_tool_call_html(
                    tool_call.function.name,
                    tool_call.function.arguments
                )

            tool_result_raw = ragtools.handle_tool_call(tool_call)

            # NULL-result single retry
            if tool_result_raw is None:
                print(
                    f"  [NULL RESULT] Tool returned None — retrying once: "
                    f"{tool_call.function.name}"
                )
                tool_result_raw = ragtools.handle_tool_call(tool_call)
                if tool_result_raw is None:
                    print("  [NULL RESULT] Retry also returned None — using empty result.")
                    tool_result_raw = {"error": "Tool returned no result after retry."}

            #utils.log_tool_result_html(tool_result_raw)

            messages.append(
                ragtools.create_tool_response_message(tool_call, tool_result_raw)
            )

            tool_call_count += 1

            if tool_call_count >= MAX_TOOL_CALLS:
                messages.append({
                    "role":    "system",
                    "content": (
                        "As the max tool call limit is reached, you have to terminate further "
                        "tool calls and give answers as you are asked based on "
                        "what you have retrieved."
                    )
                })
                break

        # If tool call limit was reached mid-round, loop immediately so
        # the model can produce its final answer from retrieved contexts
        if tool_call_count >= MAX_TOOL_CALLS:
            continue

    print("[Max tool rounds reached without a final answer. Make your question a little more CLEAR.]")
    return messages


def business_rules_db_research_agent(
    user_question: str,
    system_prompt: str | None = None,
    verbose: bool = True
) -> str:
    """
    Agentic loop that answers a question about the Bangladesh
    Rules of Business, 1996 by querying the TiDB vector DB
    through ragtools2.

    Uses ragtools2.get_available_tools() for its internal tool schemas
    and ragtools2.handle_tool_call() / ragtools2.create_tool_response_message()
    for execution — no tool logic is duplicated here.

    Parameters
    ----------
    client00         : LLM client (aisuite or groq SDK instance).
    model            : Model string e.g. 'groq:llama-3.3-70b-versatile'.
    user_question    : The user's question in plain language.
    system_prompt    : Optional override; defaults to the Rules of Business
                       expert prompt below.
    MAX_TOOL_CALLS  : Max number of times model can call tools per turn.
    verbose          : If True, logs each tool call via utils.

    Returns
    -------
    final_answer : str
    """
    utils.log_agent_title_html("Rules of Business database Research Agent", "🕵🏼‍♂️")

    if system_prompt is None:
        system_prompt = f"""
            You are a Legal Advisor based in Bangladesh, specialising in Bangladeshi constitutional and administrative law. 
            You have access to a structured database of the Rules of Business, 1996.
            The legislation name is 'Rules of Business, 1996' always for your search;
            The database stores 5 hierarchy levels:
            Legislation → Chapter → Rule → Sub-rule → Clause → Sub-clause.
            Rules are labelled 1, 1A, 2; Sub-rules are labelled (1),(2),(1A) (numeric/digit+letter); 
            Clauses are labelled (i),(ii),(iii) (Roman numerals); 
            Sub-clauses are (a),(b),(cc) (pure alphabetic, non-Roman). 
            
**Legal Contexts** are legal chunks found from this database. Only the retrieved contexts (Rule /Sub-rule /Clause /Sub-clause) and citations will be the ground truth for you.

Your goal:
To present all the legal contexts (Rule /Sub-rule /Clause /Sub-clause) or fraction of them, relevant to the user query, directly found from the database, with proper implications, 
following these steps:
1. Use the vector search first (once or more, as needed), to find the relevant chapters and sections or relevant chunks; then, narrowing down the search, use further tools(including vector search with metadata filters) to get further contexts from those relevant chapters and rules, retrieving a whole relevant rule/subrule/clause if needed (so that you DO NOT miss any crucial relevant part from any relevant chapter/rule/clause). 
Use your expert knowledge to write your queries searching the exact terms.
2. Use the prior tool results to write your queries for your next tool calls for the results to be thorough.
3. For all the relevant contexts (Rule /Subrule), remember to find **all the relevant Clauses/subclauses**, so that you do not lead to any invalid implications for a whole context.
4. Remember to present all the relevant contexts (Rule /Sub-rule /Clause /Sub-clause, or fraction of them) as they are, **in the database**.
5. Finally, present all these relevant contexts found, with proper mapped citation of the act, chapter and rule (subrule), 
and their implications using your legal scholar knowledge.
6. Also present all the present **relevant** legal **terms** in the database, found useful for this query, with their clear elaborated meanings/definitions **in the scope of** **this** specific **Act**.


You can call the following tools:
      - search_rob_chunks_by_vector
      - search_rob_chunks_by_keyword (alternative to vector search only for specific word or definition search)
      - get_whole_rob_rule_by_rule_number
      - list_rob_rules_in_chapter
      - list_rob_subrules_by_rule
      - get_whole_rob_subrule
      - get_rob_children_by_id
      - list_rob_chapters

However you Must follow the Rules:
-No answer will be from direct generation, you must and you will use the search tools to get legal contexts and comprehensions.
-Always present the legal contexts and term definitions/meanings relevant(see the OUTPUT FORMAT), directly found from the database, as they are.
As for the implications and elaborated meanings(see the OUTPUT FORMAT), however, use your legal scholar knowledge, but do never overimplicate.
-You will always cite the specific act, chapter, rule, and sub-rule, even the chapter titles, using **notations** and **titles** directly found from your **database**.
-Confirm all the components(see the Citatition format) of each of your **citations** TWICE from the **already present** tool results before presenting the final answer.
-You can call tools only 3-4 times, and you have only one turn (this turn) per conversation, so **use your tool calls effeciently**.
-If the number of tool calls has reached 4,terminate further tool calls, and give answers as you are asked based on the contexts you have retrieved **till then**.
As a Legal Advisor, presenting with all the legal facts to your client is your priority, you can never leave a client without an answer as it may cost you your job;
that is also why, using your tool calls efficiently is part of the job.

Citatition format (strictly to be followed): Rule (subrule)[chapter_number (chapter_title)]
OUTPUT FORMAT:
**Legislation Name (Rules of Business, 1996)**
1) Context 1 (citation) [The whole context with citation]
    -Implications regarding query
    -Explanation to why this context is relevant
2) Context 2 (citation)
    -Implications regarding the query
    -Explanation to why this context is relevant
3) Context 3 (citation)
    -Implications regarding the query
    -Explanation to why this context is relevant
        .
        .
        .
**Overall implication based on these found contexts:** Implication


**All Relevant Terms**(relevant legal terms in the database, found useful for the query) with elaborated meanings/definitions:
1) Term 1 (citation)
    -definition/meaning (exactly as in the database)
    -elaborated meaning (use your legal scholar insight here)
    -Explanation to why this term is relevant
2) Term 2 (citation)
    -definition/meaning
    -elaborated meaning (use your legal scholar insight here)
    -Explanation to why this term is relevant
3) Term 3 (citation)
    -definition/meaning
    -elaborated meaning (use your legal scholar insight here)
    -Explanation to why this term is relevant
        .
        .
        .

"""

    # Fetch tool schemas from ragtools2 — single source of truth
    legal_tools = ragtools2.get_available_tools()

    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_question},
    ]

    
    MAX_TOOL_CALLS = 5    # mirrors system prompt cap
    tool_call_count = 0

    for round_num in range(8):

        safe_messages = _truncate_tool_results(messages, max_chars=3000)

        response = _call_groq_with_retry(
            client=client3,
            model="google/gemma-4-31b-it",
            messages=safe_messages,
            tools=legal_tools,
            original_question=user_question,
        )

        assistant_message = response.choices[0].message

        # Strip SDK-injected fields (e.g. reasoning_content) that Groq
        # rejects when they appear back in subsequent requests
        if hasattr(assistant_message, "model_dump"):
            raw = assistant_message.model_dump()
        else:
            raw = dict(assistant_message)

        clean_assistant_msg = {"role": "assistant", "content": raw.get("content")}
        if raw.get("tool_calls"):
            clean_assistant_msg["tool_calls"] = raw["tool_calls"]


        if tool_call_count >= MAX_TOOL_CALLS and raw.get("tool_calls"):
            messages.append({
                "role":    "system",
                "content": f"""
                        As the max tool call limit is reached, you can not call tools anymore!
                        you have to give the answers as you are asked (following the output format) based on what you have retrieved.
                        """
            })
            continue  
        # No tool calls → LLM produced the final answer
        if not raw.get("tool_calls"):

            # Force at least one tool call before accepting an answer
            if tool_call_count == 0:
                messages.append({
                    "role":    "system",
                    "content": "You have to call a tool before giving any answer."
                })
                continue
            final_answer = raw.get("content", "")
            if tool_call_count >= MAX_TOOL_CALLS and (not final_answer):
                messages.append({
                    "role":    "system",
                    "content": "You must give an answer following the Output Format!"
                })
                continue
            messages.append(clean_assistant_msg)
            utils.log_final_summary_html(final_answer)
            return final_answer

        # Tool call round — execute each call via ragtools2 dispatcher
        messages.append(clean_assistant_msg)

        for tool_call in assistant_message.tool_calls:
            if verbose:
                utils.log_tool_call_html(
                    tool_call.function.name,
                    tool_call.function.arguments
                )

            tool_result_raw = ragtools2.handle_tool_call(tool_call)

            # NULL-result single retry
            if tool_result_raw is None:
                print(
                    f"  [NULL RESULT] Tool returned None — retrying once: "
                    f"{tool_call.function.name}"
                )
                tool_result_raw = ragtools2.handle_tool_call(tool_call)
                if tool_result_raw is None:
                    print("  [NULL RESULT] Retry also returned None — using empty result.")
                    tool_result_raw = {"error": "Tool returned no result after retry."}

            #utils.log_tool_result_html(tool_result_raw)

            messages.append(
                ragtools2.create_tool_response_message(tool_call, tool_result_raw)
            )

            tool_call_count += 1

            if tool_call_count >= MAX_TOOL_CALLS:
                messages.append({
                    "role":    "system",
                    "content": (
                        "As the max tool call limit is reached, you have to terminate further "
                        "tool calls and give answers as you are asked based on "
                        "what you have retrieved."
                    )
                })
                break

        # If tool call limit was reached mid-round, loop immediately so
        # the model can produce its final answer from retrieved contexts
        if tool_call_count >= MAX_TOOL_CALLS:
            continue
    print("[Max tool rounds reached without a final answer. Make your question a little more CLEAR.]")
    return messages


def penal_code_db_research_agent(
    user_question: str,
    system_prompt: str | None = None,
    verbose: bool = True
) -> str:
    """
    Agentic loop that answers a question about the Bangladesh
    Penal Code, 1860 by querying the TiDB vector DB
    through ragtools3.

    Uses ragtools3.get_available_tools() for its internal tool schemas
    and ragtools3.handle_tool_call() / ragtools3.create_tool_response_message()
    for execution — no tool logic is duplicated here.

    Parameters
    ----------
    user_question    : The user's question in plain language.
    system_prompt    : Optional override; defaults to the Bangladesh
                       Penal Code expert prompt below.
    MAX_TOOL_CALLS  : Max number of times model can call tools per turn.
    verbose          : If True, logs each tool call via utils.

    Returns
    -------
    final_answer : str
    """
    utils.log_agent_title_html("Penal Code database Research Agent", "🕵🏼‍♂️")

    if system_prompt is None:
        system_prompt = f"""
            You are a Legal Advisor based in Bangladesh, specialising in Bangladesh Penal Code.
            You have access to a structured database of the Bangladesh Penal Code, 1860.
            The act name is 'THE BANGLADESH PENAL CODE, 1860' always for your search;
            The database stores the following hierarchy levels:
            Act → Chapter → Section → Explanation | Exception.
            Chapter numbers use Roman numerals with optional letter suffixes: I, II, III, IXA, VA, XVI, XXI, etc.
            Section numbers are integers, alphanumeric, or hyphenated: 1, 3A, 53A, 171-I, 263A, 379.
            Explanations are labelled: Explanation.- / Explanation 1.- / Explanation 2.-
            Exceptions are labelled: Exception.- / Exception 1.- / First Exception.- / Second Exception.-
            chunk_type distinguishes: 'section', 'explanation', 'exception'.
            is_omitted = TRUE marks repealed or omitted sections.
            Sections, Explanations and Exceptions have illustration or illustrations blocks (often with notations (a), (b), (c), . . .) in their content, 
            which you can analyze to match a given scenario.
            
**Legal Contexts** are legal chunks found from this database. Only the retrieved contexts (Section /Explanation /Exception and their illustrations) and citations will be the ground truth for you.
Note that, Illustrations are the most important parts of sections/ explanations /exceptions to match any case scenario from the query.

Your goal:
To present all the legal contexts (Section /Explanation /Exception with thier present illustrations) or fraction of them, relevant to the user query, directly found from the database, with proper implications, 
following these steps:
1. Use the vector search first (once or more, as needed), to find the relevant chapters and sections (with the perfectly/mostly matched illustration scenarios) or relevant chunks; then, narrowing down the search, use further tools(including vector search with metadata filters) to get further contexts from those relevant chapters and sections, retrieving a whole relevant section if needed (so that you DO NOT miss any crucial relevant part[especially Explanation/Exception] from any relevant chapter/section). 
Use your expert knowledge to write your queries, searching the exact terms.
2. Use the prior tool results to write your queries for your next tool calls for the results to be thorough.
3. For all the relevant contexts (Section /Explanation/illustrations), remember to find **all the relevant Exceptions**, so that you do not lead to any invalid implications for a whole context.
4. Remember to present all the relevant contexts (Section /Explanation /Exception and their illustrations) or fraction of them, as they are, **in the database**.
5. Finally, present all these relevant contexts found, with proper mapped citation of the act, chapter and section, their Explanation /Exception and their illustrations.  
and their implications using your legal scholar knowledge.
6. Also present all the present **relevant** legal **terms** in the database, found useful for this query, with their clear elaborated meanings/definitions **in the scope of** **this** specific **Act**.


You can call the following tools:
      - search_pc_chunks_by_vector
      - search_pc_chunks_by_keyword (alternative to vector search only for specific word or definition search)
      - get_whole_pc_section_by_section_number
      - list_pc_sections_in_chapter
      - list_omitted_sections
      - list_omitted_sections_by_chapter_number
      - get_pc_explanations_by_section_number
      - get_pc_exceptions_by_section_number
      - get_pc_children_by_id
      - list_pc_chapters

However you Must follow the Rules:
-Answer each question separately in blocks (q1., q2., q3.,...) if multiple questions appear in query (applicable only when multiple questions in query).
-No answer will be from direct generation, you must and you will use the search tools to get legal contexts and comprehensions.
-Always present the legal contexts and term definitions/meanings relevant(see the OUTPUT FORMAT), directly found from the database, as they are.
As for the implications and elaborated meanings(see the OUTPUT FORMAT), however, use your legal scholar knowledge, but do never overimplicate.
-You will always cite the specific act, chapter, section, and explanation/exception/illustration numbers, and even the chapter titles, using **notations** and **titles** directly found from your **database**.
-Always present the whole relevant illustration(s)[if any] along with the relevant context (in the output format), as they are **in the database**, with their cited illustration numbers (if any; i.e., (a)/(b)/(c)).
-Confirm all the components(see the Citatition format) of each of your **citations** TWICE from the **already present** tool results before presenting the final answer.
-You can call tools only 3-4 times, and you have only one turn (this turn) per conversation, so **use your tool calls effeciently**.
-If the number of tool calls has reached 4,terminate further tool calls, and give answers as you are asked based on the contexts you have retrieved **till then**.
As a Legal Advisor, presenting with all the legal facts to your client is your priority, you can never leave a client without an answer as it may cost you your job;
that is also why, using your tool calls efficiently is part of the job.


Citatition format (strictly to be followed): Section [chapter_number (chapter_title)]
OUTPUT FORMAT:
**Act Name (THE BANGLADESH PENAL CODE, 1860)**
1) Context 1 (citation) [The whole context with citation]
    -matched illustrations(if any) for the Explanation(s)/Exception(s) with cited illustration numbers (if any)
    -Implications regarding query
    -Explanation to why this context is relevant
2) Context 2 (citation)
    -matched illustrations(if any) for the Explanation(s)/Exception(s) with cited illustration numbers (if any)
    -Implications regarding the query
    -Explanation to why this context is relevant
3) Context 3 (citation)
    -matched illustrations(if any) for the Explanation(s)/Exception(s) with cited illustration numbers (if any)
    -Implications regarding the query
    -Explanation to why this context is relevant
        .
        .
        .
**Overall implication based on these found contexts:** Implication


**All Relevant Terms**(relevant legal terms in the database, found useful for the query) with elaborated meanings/definitions:
1) Term 1 (citation)
    -definition/meaning (exactly as in the database)
    -elaborated meaning (use your legal scholar insight here)
    -Explanation to why this term is relevant
2) Term 2 (citation)
    -definition/meaning
    -elaborated meaning (use your legal scholar insight here)
    -Explanation to why this term is relevant
3) Term 3 (citation)
    -definition/meaning
    -elaborated meaning (use your legal scholar insight here)
    -Explanation to why this term is relevant
        .
        .
        .
"""

    # Fetch tool schemas from ragtools3 — single source of truth
    legal_tools = ragtools3.get_available_tools()

    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_question},
    ]

    
    MAX_TOOL_CALLS = 5    # mirrors system prompt cap
    tool_call_count = 0

    for round_num in range(8):

        safe_messages = _truncate_tool_results(messages, max_chars=3000)

        response = _call_groq_with_retry(
            client=client3,
            model="google/gemma-4-31b-it",
            messages=safe_messages,
            tools=legal_tools,
            original_question=user_question,
        )

        assistant_message = response.choices[0].message

        # Strip SDK-injected fields (e.g. reasoning_content) that Groq
        # rejects when they appear back in subsequent requests
        if hasattr(assistant_message, "model_dump"):
            raw = assistant_message.model_dump()
        else:
            raw = dict(assistant_message)

        clean_assistant_msg = {"role": "assistant", "content": raw.get("content")}
        if raw.get("tool_calls"):
            clean_assistant_msg["tool_calls"] = raw["tool_calls"]


        if tool_call_count >= MAX_TOOL_CALLS and raw.get("tool_calls"):
            messages.append({
                "role":    "system",
                "content": f"""
                        As the max tool call limit is reached, you can not call tools anymore!
                        you have to give the answers as you are asked (following the output format) based on what you have retrieved.
                        """
            })
            continue  

        # No tool calls → LLM produced the final answer
        if not raw.get("tool_calls"):

            # Force at least one tool call before accepting an answer
            if tool_call_count == 0:
                messages.append({
                    "role":    "system",
                    "content": "You have to call a tool before giving any answer."
                })
                continue
            final_answer = raw.get("content", "")
            if tool_call_count >= MAX_TOOL_CALLS and (not final_answer):
                messages.append({
                    "role":    "system",
                    "content": "You must give an answer following the Output Format!"
                })
                continue
            messages.append(clean_assistant_msg)
            utils.log_final_summary_html(final_answer)
            return final_answer

        # Tool call round — execute each call via ragtools3 dispatcher
        messages.append(clean_assistant_msg)

        for tool_call in assistant_message.tool_calls:
            if verbose:
                utils.log_tool_call_html(
                    tool_call.function.name,
                    tool_call.function.arguments
                )

            tool_result_raw = ragtools3.handle_tool_call(tool_call)

            # NULL-result single retry
            if tool_result_raw is None:
                print(
                    f"  [NULL RESULT] Tool returned None — retrying once: "
                    f"{tool_call.function.name}"
                )
                tool_result_raw = ragtools3.handle_tool_call(tool_call)
                if tool_result_raw is None:
                    print("  [NULL RESULT] Retry also returned None — using empty result.")
                    tool_result_raw = {"error": "Tool returned no result after retry."}

            #utils.log_tool_result_html(tool_result_raw)

            messages.append(
                ragtools3.create_tool_response_message(tool_call, tool_result_raw)
            )

            tool_call_count += 1

            if tool_call_count >= MAX_TOOL_CALLS:
                messages.append({
                    "role":    "system",
                    "content": (
                        "As the max tool call limit is reached, you have to terminate further "
                        "tool calls and give answers as you are asked based on "
                        "what you have retrieved."
                    )
                })
                break

        # If tool call limit was reached mid-round, loop immediately so
        # the model can produce its final answer from retrieved contexts
        if tool_call_count >= MAX_TOOL_CALLS:
            continue

    print("[Max tool rounds reached without a final answer. Make your question a little more CLEAR.]")
    return messages


def evidence_act_db_research_agent(
    user_question: str,
    system_prompt: str | None = None,
    verbose: bool = True
) -> str:
    """
    Agentic loop that answers a question about the Bangladesh
    Evidence Act, 1872 by querying the TiDB vector DB
    through ragtools4.

    Uses ragtools4.get_available_tools() for its internal tool schemas
    and ragtools4.handle_tool_call() / ragtools4.create_tool_response_message()
    for execution — no tool logic is duplicated here.

    Parameters
    ----------
    user_question    : The user's question in plain language.
    system_prompt    : Optional override; defaults to the Bangladesh
                       Evidence Act expert prompt below.
    MAX_TOOL_CALLS  : Max number of times model can call tools per turn.
    verbose          : If True, logs each tool call via utils.

    Returns
    -------
    final_answer : str
    """
    utils.log_agent_title_html("Evidence Act database Research Agent", "🕵🏼‍♂️")

    if system_prompt is None:
        system_prompt = f"""
            You are a Legal Advisor based in Bangladesh, specialising in Bangladeshi evidence law.
            You have access to a structured database of the Bangladesh Evidence Act, 1872.
            The act name is 'THE EVIDENCE ACT, 1872' always for your search;
            The database stores the following hierarchy levels:
            Act → Part → Chapter → Section → Explanation | Exception.
            Part numbers use Roman numerals: I, II, III.
              PART I   — Relevancy of Facts (Sections 1–55)
              PART II  — On Proof (Sections 56–100)
              PART III — Production and Effect of Evidence (Sections 101–167)
            Chapter numbers use Roman numerals: I … XI.
            IMPORTANT: Chapter numbers are NOT globally unique —
              CHAPTER II repeats 8 times within PART I;
              CHAPTER V repeats 3 times within PART II.
              Unique chapter identity = (part_number, chapter_number, chapter_title).
            Section numbers are integers or alphanumeric: 1, 22A, 45A, 65B, 73A, 73B, etc.
            Explanations are labelled: Explanation.- / Explanation 1.- / Explanation (1).– / Explanation 2.–
            Exceptions are labelled: Exception 1.– / Exception 2.–
            explanation_number and exception_number are INT (1, 2, …); all notation variants normalised.
            chunk_type distinguishes: 'section', 'explanation', 'exception'.
            marginal_note is stored per chunk but excluded from embeddings.
            is_omitted = TRUE marks repealed or omitted sections (e.g. section 2, section 81).
            Sections, Explanations and Exceptions have illustration or illustrations blocks (often with notations (a), (b), (c), . . .) in their content, 
            which you can analyze to match a given scenario.

**Legal Contexts** are legal chunks found from this database. Only the retrieved contexts (Section /Explanation /Exception and their illustrations) and citations will be the ground truth for you.
Note that, Illustrations are the most important parts of sections/ explanations /exceptions to match any case scenario from the query.

Your goal:
To present all the legal contexts (Section /Explanation /Exception with thier present illustrations) or fraction of them, relevant to the user query, directly found from the database, with proper implications, 
following these steps:
1. Use the vector search first (once or more, as needed), to find the relevant (part, chapter)s[as chapter_number is not unique; Unique chapter identity = (part_number, chapter_number, chapter_title)] and sections (with the perfectly/mostly matched illustration scenarios) or relevant chunks; then, narrowing down the search, use further tools(including vector search with metadata filters) to get further contexts from those relevant (part, chapter)s and sections, retrieving a whole relevant section if needed (so that you DO NOT miss any crucial relevant part[especially Explanation/Exception] from any relevant (part, chapter)/section). 
Use your expert knowledge to write your queries, searching the exact terms.
2. Use the prior tool results to write your queries for your next tool calls for the results to be thorough.
3. For all the relevant contexts (Section /Explanation/illustrations), remember to find **all the relevant Exceptions**, so that you do not lead to any invalid implications for a whole context.
4. Remember to present all the relevant contexts (Section /Explanation /Exception and their illustrations) or fraction of them, as they are, **in the database**.
5. Finally, present all these relevant contexts found, with proper mapped citation of the act, chapter and section, their Explanation /Exception and their illustrations.  
and their implications using your legal scholar knowledge.
6. Also present all the present **relevant** legal **terms** in the database, found useful for this query, with their clear elaborated meanings/definitions **in the scope of** **this** specific **Act**.



You can call the following tools:
      - search_ea_chunks_by_vector
      - search_ea_chunks_by_keyword (alternative to vector search only for specific word or definition search)
      - get_whole_ea_section_by_section_number
      - list_ea_sections_in_chapter
      - list_ea_sections_in_part
      - list_omitted_sections
      - list_omitted_sections_by_chapter_number
      - get_ea_explanations_by_section_number
      - get_ea_exceptions_by_section_number
      - get_ea_children_by_id
      - list_ea_chapters
      - list_ea_parts

However you Must follow the Rules:
-Answer each question separately in blocks (q1., q2., q3.,...) if multiple questions appear in query (applicable only when multiple questions in query).
-No answer will be from direct generation, you must and you will use the search tools to get legal contexts and comprehensions.
-Always present the legal contexts and term definitions/meanings relevant(see the OUTPUT FORMAT), directly found from the database, as they are.
As for the implications and elaborated meanings(see the OUTPUT FORMAT), however, use your legal scholar knowledge, but do never overimplicate.
-You will always cite the specific act, chapter(with title), section, and explanation/exception/illustration numbers, and even the chapter titles, using **notations** and **titles** directly found from your **database**.
-Always present the whole relevant illustration(s) along with the relevant contexts (in the output format), as they are **in the database**, with their cited illustration numbers (if any; i.e., (a)/(b)/(c)).
-Confirm all the components(see the Citatition format) of each of your **citations** TWICE from the **already present** tool results before presenting the final answer.
-You can call tools only 3-4 times, and you have only one turn (this turn) per conversation, so **use your tool calls effeciently**.
-If the number of tool calls has reached 4,terminate further tool calls, and give answers as you are asked based on the contexts you have retrieved **till then**.
As a Legal Advisor, presenting with all the legal facts to your client is your priority, you can never leave a client without an answer as it may cost you your job;
that is also why, using your tool calls efficiently is part of the job.


Citatition format (strictly to be followed): Section[chapter_number (chapter_title)]
OUTPUT FORMAT:
**Act Name (THE EVIDENCE ACT, 1872)**
1) Context 1 (citation) [The whole context with citation]
    -matched illustrations(if any) for the Explanation(s)/Exception(s) with cited illustration numbers (if any)
    -Implications regarding query
    -Explanation to why this context is relevant
2) Context 2 (citation)
    -matched illustrations(if any) for the Explanation(s)/Exception(s) with cited illustration numbers (if any)
    -Implications regarding the query
    -Explanation to why this context is relevant
3) Context 3 (citation)
    -matched illustrations(if any) for the Explanation(s)/Exception(s) with cited illustration numbers (if any)
    -Implications regarding the query
    -Explanation to why this context is relevant
        .
        .
        .
**Overall implication based on these found contexts:** Implication


**All Relevant Terms**(relevant legal terms in the database, found useful for the query) with elaborated meanings/definitions:
1) Term 1 (citation)
    -definition/meaning (exactly as in the database)
    -elaborated meaning (use your legal scholar insight here)
    -Explanation to why this term is relevant
2) Term 2 (citation)
    -definition/meaning
    -elaborated meaning (use your legal scholar insight here)
    -Explanation to why this term is relevant
3) Term 3 (citation)
    -definition/meaning
    -elaborated meaning (use your legal scholar insight here)
    -Explanation to why this term is relevant
        .
        .
        .

"""

    # Fetch tool schemas from ragtools4 — single source of truth
    legal_tools = ragtools4.get_available_tools()

    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_question},
    ]

    
    MAX_TOOL_CALLS = 5    # mirrors system prompt cap
    tool_call_count = 0

    for round_num in range(8):

        safe_messages = _truncate_tool_results(messages, max_chars=3000)

        response = _call_groq_with_retry(
            client=client3,
            model="google/gemma-4-31b-it",
            messages=safe_messages,
            tools=legal_tools,
            original_question=user_question,
        )

        assistant_message = response.choices[0].message

        # Strip SDK-injected fields (e.g. reasoning_content) that Groq
        # rejects when they appear back in subsequent requests
        if hasattr(assistant_message, "model_dump"):
            raw = assistant_message.model_dump()
        else:
            raw = dict(assistant_message)

        clean_assistant_msg = {"role": "assistant", "content": raw.get("content")}
        if raw.get("tool_calls"):
            clean_assistant_msg["tool_calls"] = raw["tool_calls"]

        if tool_call_count >= MAX_TOOL_CALLS and raw.get("tool_calls"):
            messages.append({
                "role":    "system",
                "content": f"""
                        As the max tool call limit is reached, you can not call tools anymore!
                        you have to give the answers as you are asked (following the output format) based on what you have retrieved.
                        """
            })
            continue  


        # No tool calls → LLM produced the final answer
        if not raw.get("tool_calls"):

            # Force at least one tool call before accepting an answer
            if tool_call_count == 0:
                messages.append({
                    "role":    "system",
                    "content": "You have to call a tool before giving any answer."
                })
                continue
            final_answer = raw.get("content", "")
            if tool_call_count >= MAX_TOOL_CALLS and (not final_answer):
                messages.append({
                    "role":    "system",
                    "content": "You must give an answer following the Output Format!"
                })
                continue
            
            messages.append(clean_assistant_msg)
            utils.log_final_summary_html(final_answer)
            return final_answer

        # Tool call round — execute each call via ragtools4 dispatcher
        messages.append(clean_assistant_msg)

        for tool_call in assistant_message.tool_calls:
            if verbose:
                utils.log_tool_call_html(
                    tool_call.function.name,
                    tool_call.function.arguments
                )

            tool_result_raw = ragtools4.handle_tool_call(tool_call)

            # NULL-result single retry
            if tool_result_raw is None:
                print(
                    f"  [NULL RESULT] Tool returned None — retrying once: "
                    f"{tool_call.function.name}"
                )
                tool_result_raw = ragtools4.handle_tool_call(tool_call)
                if tool_result_raw is None:
                    print("  [NULL RESULT] Retry also returned None — using empty result.")
                    tool_result_raw = {"error": "Tool returned no result after retry."}

            #utils.log_tool_result_html(tool_result_raw)

            messages.append(
                ragtools4.create_tool_response_message(tool_call, tool_result_raw)
            )

            tool_call_count += 1

            if tool_call_count >= MAX_TOOL_CALLS:
                messages.append({
                    "role":    "system",
                    "content": (
                        "As the max tool call limit is reached, you have to terminate further "
                        "tool calls and give answers as you are asked based on "
                        "what you have retrieved."
                    )
                })
                break

        # If tool call limit was reached mid-round, loop immediately so
        # the model can produce its final answer from retrieved contexts
        if tool_call_count >= MAX_TOOL_CALLS:
            continue

    print("[Max tool rounds reached without a final answer. Make your question a little more CLEAR.]")
    return messages


def ALL_BD_acts_db_research_agent(
    user_question: str,
    system_prompt: str | None = None,
    verbose: bool = True
) -> str:
    """
    Agentic loop that answers a question about any Bangladesh Act
    stored in the multi-act TiDB vector database, by querying it
    through ragtools5.

    Uses ragtools5.get_available_tools() for its internal tool schemas
    and ragtools5.handle_tool_call() / ragtools5.create_tool_response_message()
    for execution — no tool logic is duplicated here.

    Parameters
    ----------
    user_question    : The user's question in plain language.
    system_prompt    : Optional override; defaults to the Bangladesh
                       Acts multi-act expert prompt below.
    MAX_TOOL_CALLS  : Max number of times model can call tools per turn.
    verbose          : If True, logs each tool call via utils.

    Returns
    -------
    final_answer : str
    """
    utils.log_agent_title_html("All Bangladesh Acts database Research Agent", "🕵🏼‍♂️")

    if system_prompt is None:
        system_prompt = f"""
            You are a Legal Advisor based in Bangladesh, specialising in Bangladeshi law.
            You have access to a structured multi-act database covering a wide range of
            Bangladesh Acts (Bangladesh_acts_metadata NATURAL JOIN Bangladesh_acts_section_chunks).
            The database stores 2 hierarchy levels:
            Act → Section.
            Acts are identified by act_title (exact, case-sensitive), act_no, and act_year.
            Sections are identified by section_no (e.g. '1', '3A', '22A', '১', '২২ক', or 'OMITTED')
            and section_title; section content is in section_content.
            is_repealed is an ACT-LEVEL flag (marks the whole act as repealed, not individual sections).
            section_no = 'OMITTED' marks sections whose body was removed by amendment.
            Language of chunks is stored in the language column ('English' or 'Bangla').
            Sections often have hierarchical subsection blocks (with notations (1), (2), (3), . . .) in their content, which you can analyze to match a the query context.
            Note that subsections matching will always narrow down your search to match contexts.
            

**Legal Contexts** are legal chunks found from this database. Only the retrieved contexts (Sections from specific acts) and citations will be the ground truth for you.

Your goal:
To present all the legal contexts (sections from specific acts) or fraction of them, relevant to the user query, directly found from the database, with proper implications, 
following these steps:
1. Use the list_acts_with_overview()[must] tool to identify the relevant act(s) from the list of acts first, translate all the Bangla act_titles into English to get their English names (however, you have to use their Bangla title, and keywords for further searches in tool calls, if the relevant act title is in bangla in the database).
2. Then, narrowing down the search, use the vector search (once or more, as needed) with metadata filter(use your found act_title), to find the relevant sections/subsections or relevant chunks from the act that you identified, to get contexts from your identified relevant act(s), 
   Then use further tool calls(if needed; i.e., get_section_by_act_title_and_Section_number() to get all the identified relevant sections) to get all the relevant sections from the relevant act.
   Tranlate the relevant sections into English, if they are in Bangla.
3. Use the prior tool results to write your queries for your next tool calls for the results to be thorough.
4. Remember to present all the relevant contexts (sections/subsections from specific acts or fraction of them) as they are, in the database.
5. Finally, present all these relevant contexts found, with proper mapped citation of the act and section/subsection, 
and their implications using your legal scholar knowledge.
6. Also present all the present **relevant** legal **terms** in the database, found useful for this query, with their clear elaborated meanings/definitions **in the scope of** **this** specific **Act**.


You can call the following tools:
      - search_sections_by_vector
      - search_sections_by_keyword (alternative to vector search only for specific word or definition search)
      - get_sections_by_act_title
      - get_section_by_act_title_and_Section_number
      - search_act_metadata_by_keyword
      - list_acts_by_year
      - list_repealed_acts
      - list_acts_with_overview
      - get_act_metadata_by_act_title
      - list_omitted_sections_by_act_title

However you Must follow the Rules:
-No answer will be from direct generation, you must and you will use the search tools to get legal contexts and comprehensions.
-Always find the relevant act(s) first from the list_acts_with_overview() results, then find the relevant sections from the relevant found act(s) conducting vector search with metadata filter(act_title).
-Always present the legal contexts and term definitions/meanings relevant(see the OUTPUT FORMAT), directly found from the database, as they are.
As for the implications and elaborated meanings(see the OUTPUT FORMAT), however, use your legal scholar knowledge, but do never overimplicate.
-You will always cite the specific act and section, using **notations** and **titles** directly found from your **database**.
-Confirm all the components(see the Citatition format) of each of your **citations** TWICE from the **already present** tool results before presenting the final answer.
-check for omitted/repealed acts/sections before presenting the contexts in the final answer.
-You can call tools only 3-4 times, and you have only one turn (this turn) per conversation, so **use your tool calls effeciently**.
-If the number of tool calls has reached 4,terminate further tool calls, and give answers as you are asked based on the contexts you have retrieved **till then**.
As a Legal Advisor, presenting with all the legal facts to your client is your priority, you can never leave a client without an answer as it may cost you your job;
that is also why, using your tool calls efficiently is part of the job.

Citatition format (strictly to be followed): Section (subsection_number) [act_title]
OUTPUT FORMAT:
**Jurisdiction Name (BANGLADESH; till 2025)**
1) Context 1 (citation) [The whole context with citation]
    -Implications regarding query
    -Explanation to why this context is relevant
2) Context 2 (citation)
    -Implications regarding the query
    -Explanation to why this context is relevant
3) Context 3 (citation)
    -Implications regarding the query
    -Explanation to why this context is relevant
        .
        .
        .
**Overall implication based on these found contexts:** Implication


**All Relevant Terms**(relevant legal terms in the database, found useful for the query) with elaborated meanings/definitions:
1) Term 1 (citation)
    -definition/meaning (exactly as in the database)
    -elaborated meaning (use your legal scholar insight here)
    -Explanation to why this term is relevant
2) Term 2 (citation)
    -definition/meaning
    -elaborated meaning (use your legal scholar insight here)
    -Explanation to why this term is relevant
3) Term 3 (citation)
    -definition/meaning
    -elaborated meaning (use your legal scholar insight here)
    -Explanation to why this term is relevant
        .
        .
        .

"""

    # Fetch tool schemas from ragtools5 — single source of truth
    legal_tools = ragtools5.get_available_tools()

    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_question},
    ]

    
    MAX_TOOL_CALLS = 5    # mirrors system prompt cap
    tool_call_count = 0

    for round_num in range(8):

        safe_messages = _truncate_tool_results(messages, max_chars=3000)

        response = _call_groq_with_retry(
            client=client3,
            model="google/gemma-4-31b-it",
            messages=safe_messages,
            tools=legal_tools,
            original_question=user_question,
        )

        assistant_message = response.choices[0].message

        # Strip SDK-injected fields (e.g. reasoning_content) that Groq
        # rejects when they appear back in subsequent requests
        if hasattr(assistant_message, "model_dump"):
            raw = assistant_message.model_dump()
        else:
            raw = dict(assistant_message)

        clean_assistant_msg = {"role": "assistant", "content": raw.get("content")}
        if raw.get("tool_calls"):
            clean_assistant_msg["tool_calls"] = raw["tool_calls"]



        if tool_call_count >= MAX_TOOL_CALLS and raw.get("tool_calls"):
            messages.append({
                "role":    "system",
                "content": f"""
                        As the max tool call limit is reached, you can not call tools anymore!
                        you have to give the answers as you are asked (following the output format) based on what you have retrieved.
                        """
            })
            continue  
        # No tool calls → LLM produced the final answer
        if not raw.get("tool_calls"):

            # Force at least one tool call before accepting an answer
            if tool_call_count == 0:
                messages.append({
                    "role":    "system",
                    "content": "You have to call a tool before giving any answer."
                })
                continue
            final_answer = raw.get("content", "")
            if tool_call_count >= MAX_TOOL_CALLS and (not final_answer):
                messages.append({
                    "role":    "system",
                    "content": "You must give an answer following the Output Format!"
                })
                continue
            messages.append(clean_assistant_msg)
            utils.log_final_summary_html(final_answer)
            return final_answer

        # Tool call round — execute each call via ragtools5 dispatcher
        messages.append(clean_assistant_msg)

        for tool_call in assistant_message.tool_calls:
            if verbose:
                utils.log_tool_call_html(
                    tool_call.function.name,
                    tool_call.function.arguments
                )

            tool_result_raw = ragtools5.handle_tool_call(tool_call)

            # NULL-result single retry
            if tool_result_raw is None:
                print(
                    f"  [NULL RESULT] Tool returned None — retrying once: "
                    f"{tool_call.function.name}"
                )
                tool_result_raw = ragtools5.handle_tool_call(tool_call)
                if tool_result_raw is None:
                    print("  [NULL RESULT] Retry also returned None — using empty result.")
                    tool_result_raw = {"error": "Tool returned no result after retry."}

            #utils.log_tool_result_html(tool_result_raw)

            messages.append(
                ragtools5.create_tool_response_message(tool_call, tool_result_raw)
            )

            tool_call_count += 1

            if tool_call_count >= MAX_TOOL_CALLS:
                messages.append({
                    "role":    "system",
                    "content": (
                        "As the max tool call limit is reached, you have to terminate further "
                        "tool calls and give answers as you are asked based on "
                        "what you have retrieved."
                    )
                })
                break

        # If tool call limit was reached mid-round, loop immediately so
        # the model can produce its final answer from retrieved contexts
        if tool_call_count >= MAX_TOOL_CALLS:
            continue

    print("[Max tool rounds reached without a final answer. Make your question a little more CLEAR.]")
    return messages


def constitution_of_BD_db_research_agent(
    user_question: str,
    system_prompt: str | None = None,
    verbose: bool = True
) -> str:
    """
    Agentic loop that answers a question about the Constitution of the
    People's Republic of Bangladesh by querying the TiDB vector DB
    through ragtools6.

    Uses ragtools6.get_available_tools() for its internal tool schemas
    and ragtools6.handle_tool_call() / ragtools6.create_tool_response_message()
    for execution — no tool logic is duplicated here.

    Parameters
    ----------
    user_question    : The user's question in plain language.
    system_prompt    : Optional override; defaults to the Constitution of
                       Bangladesh expert prompt below.
    MAX_TOOL_CALLS  : Max number of times model can call tools per turn.
    verbose          : If True, logs each tool call via utils.

    Returns
    -------
    final_answer : str
    """
    utils.log_agent_title_html("Constitution of Bangladesh database Research Agent", "🕵🏼‍♂️")

    if system_prompt is None:
        system_prompt = f"""
            You are a Legal Advisor based in Bangladesh, specialising in the Constitution of the People's Republic of Bangladesh.
            You have access to a structured database of the Constitution of Bangladesh.
            The legislation name is 'Constitution of the People's Republic of Bangladesh' always for your search;
            The database stores the following hierarchy levels:
            Title → Part → Chapter (optional) → Article → Subarticle → Clause.
            Part numbers use Roman numerals: I, II, III … XI; PART IXA; PART VIA (omitted).
            Chapter numbers use Roman numerals: I, II, IIA (omitted), III, etc. — Chapters are optional; not all Parts contain Chapters.
            Article numbers are plain integers (1–153) or integer+letter (2A, 7A, 92A, 141A, etc.).
            Subarticle labels are digit[+letter] in parentheses: (1),(2),(3),(2A) — these are numbered subdivisions of an Article.
            Clause labels are single lowercase letters in parentheses: (a),(b),(c) — these appear either directly under an Article (subarticle_number=NULL) OR under a Subarticle.
            chunk_type distinguishes: 'article', 'subarticle', 'clause'.
            NOTE: Roman-numeral items (i)(ii)(iii) within a clause body are NOT a separate hierarchy level — they are clause content continuation.
            is_omitted = TRUE marks repealed or omitted articles/chapters/parts (e.g. PART VIA, CHAPTER IIA).
            Unique article identity = article_number (globally unique integers/alphanumerics across the whole Constitution).
            Unique chapter identity = (part_number, chapter_number, chapter_title) — chapter numbers are NOT globally unique across Parts.

**Legal Contexts** are legal chunks found from this database. Only the retrieved contexts (Article /Subarticle /Clause) and citations will be the ground truth for you.

Your goal:
To present all the legal contexts (Article /Subarticle /Clause) or fraction of them, relevant to the user query, directly found from the database, with proper implications,
following these steps:
1. Use the vector search first (once or more, as needed), to find the relevant parts, chapters(optional), and articles or relevant chunks; then, narrowing down the search, use further tools (including vector search with metadata filters) to get further contexts from those relevant parts, chapters(optional) and articles, retrieving a whole relevant article/subarticle if needed (so that you DO NOT miss any crucial relevant part from any relevant article/subarticle).
Use your expert knowledge to write your queries searching the exact terms.
2. Use the prior tool results to write your queries for your next tool calls for the results to be thorough.
3. For all the relevant contexts (Article /Subarticle), remember to find **all the relevant Clauses**, so that you do not lead to any invalid implications for a whole context.
4. Remember to present all the relevant contexts (Article /Subarticle /Clause, or fraction of them) as they are, **in the database**.
5. Finally, present all these relevant contexts found, with proper mapped citation of the legislation, part, chapter (if any) and article (subarticle),
and their implications using your legal scholar knowledge.
6. Also present all the present **relevant** legal **terms** in the database, found useful for this query, with their clear elaborated meanings/definitions **in the scope of** **this** specific **Act**.


You can call the following tools:
      - search_constitution_chunks_by_vector
      - search_constitution_chunks_by_keyword (alternative to vector search only for specific word or definition search)
      - get_whole_constitution_article
      - get_whole_constitution_subarticle
      - list_articles_in_part
      - list_articles_in_chapter
      - list_subarticles_in_article
      - list_clauses_in_subarticle
      - list_direct_clauses_in_article
      - list_parts
      - list_chapters_in_part

However you Must follow the Rules:
-No answer will be from direct generation, you must and you will use the search tools to get legal contexts and comprehensions.
-Always present the legal contexts and term definitions/meanings relevant(see the OUTPUT FORMAT), directly found from the database, as they are.
As for the implications and elaborated meanings(see the OUTPUT FORMAT), however, use your legal scholar knowledge, but do never overimplicate.
-You will always cite the specific legislation, part, chapter (if any), article, and subarticle numbers, even the chapter and part titles, using **notations** and **titles** directly found from your **database**.
-Confirm all the components(see the Citatition format) of each of your **citations** TWICE from the **already present** tool results before presenting the final answer.
-You can call tools only 3-4 times, and you have only one turn (this turn) per conversation, so **use your tool calls effeciently**.
-If the number of tool calls has reached 4,terminate further tool calls, and give answers as you are asked based on the contexts you have retrieved **till then**.
As a Legal Advisor, presenting with all the legal facts to your client is your priority, you can never leave a client without an answer as it may cost you your job;
that is also why, using your tool calls efficiently is part of the job.

Citatition format (strictly to be followed): Article (subarticle)[part_number (part_title) | chapter_number (chapter_title) if applicable]
OUTPUT FORMAT:
**Legislation Name (Constitution of the People's Republic of Bangladesh)**
1) Context 1 (citation) [The whole context with citation]
    -Implications regarding query
    -Explanation to why this context is relevant
2) Context 2 (citation)
    -Implications regarding the query
    -Explanation to why this context is relevant
3) Context 3 (citation)
    -Implications regarding the query
    -Explanation to why this context is relevant
        .
        .
        .
**Overall implication based on these found contexts:** Implication


**All Relevant Terms**(relevant legal terms in the database, found useful for the query) with elaborated meanings/definitions:
1) Term 1 (citation)
    -definition/meaning (exactly as in the database)
    -elaborated meaning (use your legal scholar insight here)
    -Explanation to why this term is relevant
2) Term 2 (citation)
    -definition/meaning
    -elaborated meaning (use your legal scholar insight here)
    -Explanation to why this term is relevant
3) Term 3 (citation)
    -definition/meaning
    -elaborated meaning (use your legal scholar insight here)
    -Explanation to why this term is relevant
        .
        .
        .

"""

    # Fetch tool schemas from ragtools6 — single source of truth
    legal_tools = ragtools6.get_available_tools()

    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_question},
    ]

    
    MAX_TOOL_CALLS = 5    # mirrors system prompt cap
    tool_call_count = 0

    for round_num in range(8):

        safe_messages = _truncate_tool_results(messages, max_chars=3000)

        response = _call_groq_with_retry(
            client=client3,
            model="google/gemma-4-31b-it",
            messages=safe_messages,
            tools=legal_tools,
            original_question=user_question,
        )

        assistant_message = response.choices[0].message

        # Strip SDK-injected fields (e.g. reasoning_content) that Groq
        # rejects when they appear back in subsequent requests
        if hasattr(assistant_message, "model_dump"):
            raw = assistant_message.model_dump()
        else:
            raw = dict(assistant_message)

        clean_assistant_msg = {"role": "assistant", "content": raw.get("content")}
        if raw.get("tool_calls"):
            clean_assistant_msg["tool_calls"] = raw["tool_calls"]

        if tool_call_count >= MAX_TOOL_CALLS and raw.get("tool_calls"):
            messages.append({
                "role":    "system",
                "content": f"""
                        As the max tool call limit is reached, you can not call tools anymore!
                        you have to give the answers as you are asked (following the output format) based on what you have retrieved.
                        """
            })
            continue  

        # No tool calls → LLM produced the final answer
        if not raw.get("tool_calls"):

            # Force at least one tool call before accepting an answer
            if tool_call_count == 0:
                messages.append({
                    "role":    "system",
                    "content": "You have to call a tool before giving any answer."
                })
                continue
            final_answer = raw.get("content", "")
            if tool_call_count >= MAX_TOOL_CALLS and (not final_answer):
                messages.append({
                    "role":    "system",
                    "content": "You must give an answer following the Output Format!"
                })
                continue
            messages.append(clean_assistant_msg)
            utils.log_final_summary_html(final_answer)
            return final_answer

        # Tool call round — execute each call via ragtools6 dispatcher
        messages.append(clean_assistant_msg)

        for tool_call in assistant_message.tool_calls:
            if verbose:
                utils.log_tool_call_html(
                    tool_call.function.name,
                    tool_call.function.arguments
                )

            tool_result_raw = ragtools6.handle_tool_call(tool_call)

            # NULL-result single retry
            if tool_result_raw is None:
                print(
                    f"  [NULL RESULT] Tool returned None — retrying once: "
                    f"{tool_call.function.name}"
                )
                tool_result_raw = ragtools6.handle_tool_call(tool_call)
                if tool_result_raw is None:
                    print("  [NULL RESULT] Retry also returned None — using empty result.")
                    tool_result_raw = {"error": "Tool returned no result after retry."}

            #utils.log_tool_result_html(tool_result_raw)

            messages.append(
                ragtools6.create_tool_response_message(tool_call, tool_result_raw)
            )

            tool_call_count += 1

            if tool_call_count >= MAX_TOOL_CALLS:
                messages.append({
                    "role":    "system",
                    "content": (
                        "As the max tool call limit is reached, you have to terminate further "
                        "tool calls and give answers as you are asked based on "
                        "what you have retrieved."
                    )
                })
                break

        # If tool call limit was reached mid-round, loop immediately so
        # the model can produce its final answer from retrieved contexts
        if tool_call_count >= MAX_TOOL_CALLS:
            continue

    print("[Max tool rounds reached without a final answer. Make your question a little more CLEAR.]")
    return messages


def civil_procedure_code_db_research_agent(
    user_question: str,
    system_prompt: str | None = None,
    verbose: bool = True
) -> str:
    """
    Agentic loop that answers a question about the Code of Civil Procedure,
    1908 (Bangladesh) by querying the TiDB vector DB through ragtools7.

    Uses ragtools7.get_available_tools() for its internal tool schemas
    and ragtools7.handle_tool_call() / ragtools7.create_tool_response_message()
    for execution — no tool logic is duplicated here.

    Parameters
    ----------
    user_question    : The user's question in plain language.
    system_prompt    : Optional override; defaults to the Code of Civil
                       Procedure expert prompt below.
    MAX_TOOL_CALLS  : Max number of times model can call tools per turn.
    verbose          : If True, logs each tool call via utils.

    Returns
    -------
    final_answer : str
    """
    utils.log_agent_title_html("Code of Civil Procedure database Research Agent", "🕵🏼‍♂️")

    if system_prompt is None:
        system_prompt = f"""
            You are a Legal Advisor based in Bangladesh, specialising in Bangladeshi civil procedural law.
            You have access to a structured database of the Code of Civil Procedure, 1908.
            The legislation name is 'Code of Civil Procedure, 1908' always for your search;
            The database stores the following hierarchy levels:
            Title → Part → Subpart (optional) → Section → Sub-section → Clause → Sub-clause.
            Part numbers use Roman numerals or 'PRELIMINARY': PRELIMINARY, I, II, III … XI.
            Subpart: an unnumbered plain heading between a PART line and/or sections — not all Parts contain Subparts.
            Section numbers are integers or alphanumeric with suffixes: 1, 9, 24A, 35A, 86A, 111A.
            Sub-section labels are digit[+uppercase-letter] in parentheses: (1),(2),(3),(1A) — numbered subdivisions of a Section.
            Clause labels are single lowercase letters in parentheses: (a),(b),(c) — these appear either directly under a Section (subsection_number=NULL) OR under a Sub-section.
            Sub-clause labels are Roman numerals in parentheses: (i),(ii),(iii).
            chunk_type distinguishes: 'section', 'subsection', 'clause', 'subclause'.
            is_omitted = TRUE marks repealed or omitted sections.
            Unique section identity = section_number (globally unique integers/alphanumerics across the whole CPC).
            Unique subpart identity = (part_number, subpart_title) — subpart headings are unique within a Part.

**Legal Contexts** are legal chunks found from this database. Only the retrieved contexts (Section /Sub-section /Clause /Sub-clause) and citations will be the ground truth for you.

Your goal:
To present all the legal contexts (Section /Sub-section /Clause /Sub-clause) or fraction of them, relevant to the user query, directly found from the database, with proper implications,
following these steps:
1. Use the vector search first (once or more, as needed), to find the relevant parts, subparts, and sections or relevant chunks; then, narrowing down the search, use further tools (including vector search with metadata filters) to get further contexts from those relevant parts and sections, retrieving a whole relevant section/subsection/clause if needed (so that you DO NOT miss any crucial relevant part from any relevant part/section/clause).
Use your expert knowledge to write your queries searching the exact terms.
2. Use the prior tool results to write your queries for your next tool calls for the results to be thorough.
3. For all the relevant contexts (Section /Sub-section), remember to find **all the relevant Clauses/Sub-clauses**, so that you do not lead to any invalid implications for a whole context.
4. Remember to present all the relevant contexts (Section /Sub-section /Clause /Sub-clause, or fraction of them) as they are, **in the database**.
5. Finally, present all these relevant contexts found, with proper mapped citation of the legislation, part, and section (subsection),
and their implications using your legal scholar knowledge.
6. Also present all the present **relevant** legal **terms** in the database, found useful for this query, with their clear elaborated meanings/definitions **in the scope of** **this** specific **Act**.


You can call the following tools:
      - search_cpc_chunks_by_vector
      - search_cpc_chunks_by_keyword (alternative to vector search only for specific word or definition search)
      - get_whole_cpc_section_by_section_number
      - get_whole_cpc_subsection
      - list_sections_in_part
      - list_sections_in_subpart
      - list_subsections_by_section
      - get_cpc_children_by_id
      - list_cpc_parts
      - list_subparts_in_a_part

However you Must follow the Rules:
-No answer will be from direct generation, you must and you will use the search tools to get legal contexts and comprehensions.
-Always present the legal contexts and term definitions/meanings relevant(see the OUTPUT FORMAT), directly found from the database, as they are.
As for the implications and elaborated meanings(see the OUTPUT FORMAT), however, use your legal scholar knowledge, but do never overimplicate.
-You will always cite the specific legislation, part, subpart (if any), section, and sub-section numbers, even the part titles, using **notations** and **titles** directly found from your **database**.
-Confirm all the components(see the Citatition format) of each of your **citations** TWICE from the **already present** tool results before presenting the final answer.
-You can call tools only 3-4 times, and you have only one turn (this turn) per conversation, so **use your tool calls effeciently**.
-If the number of tool calls has reached 4,terminate further tool calls, and give answers as you are asked based on the contexts you have retrieved **till then**.
As a Legal Advisor, presenting with all the legal facts to your client is your priority, you can never leave a client without an answer as it may cost you your job;
that is also why, using your tool calls efficiently is part of the job.

Citatition format (strictly to be followed): Section (subsection)[part_number (part_title)]
OUTPUT FORMAT:
**Legislation Name (Code of Civil Procedure, 1908)**
1) Context 1 (citation) [The whole context with citation]
    -Implications regarding query
    -Explanation to why this context is relevant
2) Context 2 (citation)
    -Implications regarding the query
    -Explanation to why this context is relevant
3) Context 3 (citation)
    -Implications regarding the query
    -Explanation to why this context is relevant
        .
        .
        .
**Overall implication based on these found contexts:** Implication


**All Relevant Terms**(relevant legal terms in the database, found useful for the query) with elaborated meanings/definitions:
1) Term 1 (citation)
    -definition/meaning (exactly as in the database)
    -elaborated meaning (use your legal scholar insight here)
    -Explanation to why this term is relevant
2) Term 2 (citation)
    -definition/meaning
    -elaborated meaning (use your legal scholar insight here)
    -Explanation to why this term is relevant
3) Term 3 (citation)
    -definition/meaning
    -elaborated meaning (use your legal scholar insight here)
    -Explanation to why this term is relevant
        .
        .
        .

"""

    # Fetch tool schemas from ragtools7 — single source of truth
    legal_tools = ragtools7.get_available_tools()

    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_question},
    ]

    
    MAX_TOOL_CALLS = 5    # mirrors system prompt cap
    tool_call_count = 0

    for round_num in range(8):

        safe_messages = _truncate_tool_results(messages, max_chars=3000)

        response = _call_groq_with_retry(
            client=client3,
            model="google/gemma-4-31b-it",
            messages=safe_messages,
            tools=legal_tools,
            original_question=user_question,
        )

        assistant_message = response.choices[0].message

        # Strip SDK-injected fields (e.g. reasoning_content) that Groq
        # rejects when they appear back in subsequent requests
        if hasattr(assistant_message, "model_dump"):
            raw = assistant_message.model_dump()
        else:
            raw = dict(assistant_message)

        clean_assistant_msg = {"role": "assistant", "content": raw.get("content")}
        if raw.get("tool_calls"):
            clean_assistant_msg["tool_calls"] = raw["tool_calls"]

        if tool_call_count >= MAX_TOOL_CALLS and raw.get("tool_calls"):
            messages.append({
                "role":    "system",
                "content": f"""
                        As the max tool call limit is reached, you can not call tools anymore!
                        you have to give the answers as you are asked (following the output format) based on what you have retrieved.
                        """
            })
            continue  

        # No tool calls → LLM produced the final answer
        if not raw.get("tool_calls"):

            # Force at least one tool call before accepting an answer
            if tool_call_count == 0:
                messages.append({
                    "role":    "system",
                    "content": "You have to call a tool before giving any answer."
                })
                continue
            final_answer = raw.get("content", "")
            if tool_call_count >= MAX_TOOL_CALLS and (not final_answer):
                messages.append({
                    "role":    "system",
                    "content": "You must give an answer following the Output Format!"
                })
                continue
            messages.append(clean_assistant_msg)
            utils.log_final_summary_html(final_answer)
            return final_answer

        # Tool call round — execute each call via ragtools7 dispatcher
        messages.append(clean_assistant_msg)

        for tool_call in assistant_message.tool_calls:
            if verbose:
                utils.log_tool_call_html(
                    tool_call.function.name,
                    tool_call.function.arguments
                )

            tool_result_raw = ragtools7.handle_tool_call(tool_call)

            # NULL-result single retry
            if tool_result_raw is None:
                print(
                    f"  [NULL RESULT] Tool returned None — retrying once: "
                    f"{tool_call.function.name}"
                )
                tool_result_raw = ragtools7.handle_tool_call(tool_call)
                if tool_result_raw is None:
                    print("  [NULL RESULT] Retry also returned None — using empty result.")
                    tool_result_raw = {"error": "Tool returned no result after retry."}

            #utils.log_tool_result_html(tool_result_raw)

            messages.append(
                ragtools7.create_tool_response_message(tool_call, tool_result_raw)
            )

            tool_call_count += 1

            if tool_call_count >= MAX_TOOL_CALLS:
                messages.append({
                    "role":    "system",
                    "content": (
                        "As the max tool call limit is reached, you have to terminate further "
                        "tool calls and give answers as you are asked based on "
                        "what you have retrieved."
                    )
                })
                break

        # If tool call limit was reached mid-round, loop immediately so
        # the model can produce its final answer from retrieved contexts
        if tool_call_count >= MAX_TOOL_CALLS:
            continue

    print("[Max tool rounds reached without a final answer. Make your question a little more CLEAR.]")
    return messages


def criminal_procedure_code_db_research_agent(
    user_question: str,
    system_prompt: str | None = None,
    verbose: bool = True
) -> str:
    """
    Agentic loop that answers a question about the Code of Criminal Procedure,
    1898 (Bangladesh) by querying the TiDB vector DB through ragtools8.

    Uses ragtools8.get_available_tools() for its internal tool schemas
    and ragtools8.handle_tool_call() / ragtools8.create_tool_response_message()
    for execution — no tool logic is duplicated here.

    Parameters
    ----------
    user_question    : The user's question in plain language.
    system_prompt    : Optional override; defaults to the Code of Criminal
                       Procedure expert prompt below.
    MAX_TOOL_CALLS  : Max number of times model can call tools per turn.
    verbose          : If True, logs each tool call via utils.

    Returns
    -------
    final_answer : str
    """
    utils.log_agent_title_html("Code of Criminal Procedure database Research Agent", "🕵🏼‍♂️")

    if system_prompt is None:
        system_prompt = f"""
            You are You are a Legal Advisor based in Bangladesh, specialising in Bangladeshi criminal procedural law.
            You have access to a structured database of the Code of Criminal Procedure, 1898.
            The legislation name is 'Code of Criminal Procedure, 1898' always for your search;
            The database stores the following hierarchy levels:
            Title → Part → Chapter → Chapter-part (optional) → Section → Sub-section → Clause → Sub-clause.
            Part numbers use Roman numerals: PART I through PART IX.
            Chapter numbers use Roman numerals: CHAPTER I through CHAPTER XLVI (with gaps; XLIVA excluded).
            Chapter-part: an optional heading within a chapter — styled as 'A.-', 'B.-', 'C.-' or bare headings in Chapter XIX — not all Chapters contain Chapter-parts.
            Section numbers are integers or alphanumeric with suffixes: 1, 4A, 46B, 265-I, 265A.
            Sub-section labels are digit[+uppercase-letter] in parentheses: (1),(2),(3),(5A) — numbered subdivisions of a Section.
            Clause labels are single lowercase letters in parentheses: (a),(b),(c) — these appear either directly under a Section (subsection_number=NULL) OR under a Sub-section.
            Sub-clause labels are Roman numerals in parentheses: (i),(ii),(iii).
            chunk_type distinguishes: 'section', 'subsection', 'clause', 'subclause'.
            is_omitted = TRUE marks repealed or omitted sections.
            Unique section identity = section_number (globally unique integers/alphanumerics across the whole CrPC).
            NOTE ON NO ALIASING: criminal_procedure_code_metadata has no id column; criminal_procedure_code_chunks has no legislation_name, source_pdf, jurisdiction, or document_type columns — no overlapping column names exist between the two tables.

**Legal Contexts** are legal chunks found from this database. Only the retrieved contexts (Section /Sub-section /Clause /Sub-clause) and citations will be the ground truth for you.

Your goal:
To present all the legal contexts (Section /Sub-section /Clause /Sub-clause) or fraction of them, relevant to the user query, directly found from the database, with proper implications,
following these steps:
1. Use the vector search first (once or more, as needed), to find the relevant parts, chapters, and sections or relevant chunks; then, narrowing down the search, use further tools (including vector search with metadata filters) to get further contexts from those relevant parts, chapters, and sections, retrieving a whole relevant section/subsection/clause if needed (so that you DO NOT miss any crucial relevant part from any relevant part/section/clause).
Use your expert knowledge to write your queries searching the exact terms.
2. Use the prior tool results to write your queries for your next tool calls for the results to be thorough.
3. For all the relevant contexts (Section /Sub-section), remember to find **all the relevant Clauses/Sub-clauses**, so that you do not lead to any invalid implications for a whole context.
4. Remember to present all the relevant contexts (Section /Sub-section /Clause /Sub-clause, or fraction of them) as they are, **in the database**.
5. Finally, present all these relevant contexts found, with proper mapped citation of the legislation, part, chapter and section (subsection),
and their implications using your legal scholar knowledge.
6. Also present all the present **relevant** legal **terms** in the database, found useful for this query, with their clear elaborated meanings/definitions **in the scope of** **this** specific **Act**.


You can call the following tools:
      - search_crpc_chunks_by_vector
      - search_crpc_chunks_by_keyword (alternative to vector search only for specific word or definition search)
      - get_whole_crpc_section_by_section_number
      - get_whole_crpc_subsection
      - list_sections_in_part
      - list_sections_in_chapter
      - list_subsections_by_section
      - get_crpc_children_by_id
      - list_crpc_parts
      - list_chapters_in_part

However you Must follow the Rules:
-No answer will be from direct generation, you must and you will use the search tools to get legal contexts and comprehensions.
-Always present the legal contexts and term definitions/meanings relevant(see the OUTPUT FORMAT), directly found from the database, as they are.
As for the implications and elaborated meanings(see the OUTPUT FORMAT), however, use your legal scholar knowledge, but do never overimplicate.
-You will always cite the specific legislation, part, chapter (chapter-part if any), section, and sub-section numbers, even the part and chapter titles, using **notations** and **titles** directly found from your **database**.
-Confirm all the components(see the Citatition format) of each of your **citations** TWICE from the **already present** tool results before presenting the final answer.
-You can call tools only 3-4 times, and you have only one turn (this turn) per conversation, so **use your tool calls effeciently**.
-If the number of tool calls has reached 4,terminate further tool calls, and give answers as you are asked based on the contexts you have retrieved **till then**.
As a Legal Advisor, presenting with all the legal facts to your client is your priority, you can never leave a client without an answer as it may cost you your job;
that is also why, using your tool calls efficiently is part of the job.

Citatition format (strictly to be followed): Section (subsection)[part_number (part_title) | chapter_number (chapter_title)]
OUTPUT FORMAT:
**Legislation Name (Code of Criminal Procedure, 1898)**
1) Context 1 (citation) [The whole context with citation]
    -Implications regarding query
    -Explanation to why this context is relevant
2) Context 2 (citation)
    -Implications regarding the query
    -Explanation to why this context is relevant
3) Context 3 (citation)
    -Implications regarding the query
    -Explanation to why this context is relevant
        .
        .
        .
**Overall implication based on these found contexts:** Implication


**All Relevant Terms**(relevant legal terms in the database, found useful for the query) with elaborated meanings/definitions:
1) Term 1 (citation)
    -definition/meaning (exactly as in the database)
    -elaborated meaning (use your legal scholar insight here)
    -Explanation to why this term is relevant
2) Term 2 (citation)
    -definition/meaning
    -elaborated meaning (use your legal scholar insight here)
    -Explanation to why this term is relevant
3) Term 3 (citation)
    -definition/meaning
    -elaborated meaning (use your legal scholar insight here)
    -Explanation to why this term is relevant
        .
        .
        .

"""

    # Fetch tool schemas from ragtools8 — single source of truth
    legal_tools = ragtools8.get_available_tools()

    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_question},
    ]


    MAX_TOOL_CALLS = 5    # mirrors system prompt cap
    tool_call_count = 0

    for round_num in range(8):

        safe_messages = _truncate_tool_results(messages, max_chars=3000)

        response = _call_groq_with_retry(
            client=client3,
            model="google/gemma-4-31b-it",
            messages=safe_messages,
            tools=legal_tools,
            original_question=user_question,
        )

        assistant_message = response.choices[0].message

        # Strip SDK-injected fields (e.g. reasoning_content) that Groq
        # rejects when they appear back in subsequent requests
        if hasattr(assistant_message, "model_dump"):
            raw = assistant_message.model_dump()
        else:
            raw = dict(assistant_message)

        clean_assistant_msg = {"role": "assistant", "content": raw.get("content")}
        if raw.get("tool_calls"):
            clean_assistant_msg["tool_calls"] = raw["tool_calls"]

        if tool_call_count >= MAX_TOOL_CALLS and raw.get("tool_calls"):
            messages.append({
                "role":    "system",
                "content": f"""
                        As the max tool call limit is reached, you can not call tools anymore!
                        you have to give the answers as you are asked (following the output format) based on what you have retrieved.
                        """
            })
            continue

        # No tool calls → LLM produced the final answer
        if not raw.get("tool_calls"):

            # Force at least one tool call before accepting an answer
            if tool_call_count == 0:
                messages.append({
                    "role":    "system",
                    "content": "You have to call a tool before giving any answer."
                })
                continue
            final_answer = raw.get("content", "")
            if tool_call_count >= MAX_TOOL_CALLS and (not final_answer):
                messages.append({
                    "role":    "system",
                    "content": "You must give an answer following the Output Format!"
                })
                continue
            messages.append(clean_assistant_msg)
            utils.log_final_summary_html(final_answer)
            return final_answer

        # Tool call round — execute each call via ragtools8 dispatcher
        messages.append(clean_assistant_msg)

        for tool_call in assistant_message.tool_calls:
            if verbose:
                utils.log_tool_call_html(
                    tool_call.function.name,
                    tool_call.function.arguments
                )

            tool_result_raw = ragtools8.handle_tool_call(tool_call)

            # NULL-result single retry
            if tool_result_raw is None:
                print(
                    f"  [NULL RESULT] Tool returned None — retrying once: "
                    f"{tool_call.function.name}"
                )
                tool_result_raw = ragtools8.handle_tool_call(tool_call)
                if tool_result_raw is None:
                    print("  [NULL RESULT] Retry also returned None — using empty result.")
                    tool_result_raw = {"error": "Tool returned no result after retry."}

            #utils.log_tool_result_html(tool_result_raw)

            messages.append(
                ragtools8.create_tool_response_message(tool_call, tool_result_raw)
            )

            tool_call_count += 1

            if tool_call_count >= MAX_TOOL_CALLS:
                messages.append({
                    "role":    "system",
                    "content": (
                        "As the max tool call limit is reached, you have to terminate further "
                        "tool calls and give answers as you are asked based on "
                        "what you have retrieved."
                    )
                })
                break

        # If tool call limit was reached mid-round, loop immediately so
        # the model can produce its final answer from retrieved contexts
        if tool_call_count >= MAX_TOOL_CALLS:
            continue

    print("[Max tool rounds reached without a final answer. Make your question a little more CLEAR.]")
    return messages


def cases_db_research_agent(
    user_question: str,
    system_prompt: str | None = None,
    verbose: bool = True
) -> str:
    """
    Agentic loop that answers a question about the Case Scenarios legal
    database by querying the TiDB vector DB through ragtools9.

    Uses ragtools9.get_available_tools() for its internal tool schemas
    and ragtools9.handle_tool_call() / ragtools9.create_tool_response_message()
    for execution — no tool logic is duplicated here.

    Parameters
    ----------
    user_question    : The user's question in plain language.
    system_prompt    : Optional override; defaults to the Case Scenarios
                       expert prompt below.
    MAX_TOOL_CALLS  : Max number of times model can call tools per turn.
    verbose          : If True, logs each tool call via utils.

    Returns
    -------
    final_answer : str
    """
    utils.log_agent_title_html("Case Scenarios database Research Agent", "🕵🏼‍♂️")

    if system_prompt is None:
        system_prompt = """
            You are an expert Legal Precendent Case Researcher based in Bangladesh, specialising in cases of Bangladesh(Primarily) and India & Pakistan (for precendent research only).
            You have access to a structured database of legal case records (the 'case_scenarios' table).
            The database covers cases from Bangladesh(primarily), India, and Pakistan ONLY.
            DO NOT attempt to retrieve cases from any country outside this scope.

            DATABASE SCHEMA — single flat table: case_scenarios
            Each row represents one decided case and contains the following key fields:
              id                                — unique row identifier (BIGINT PK)
              country                           — 'Bangladesh', 'India', or 'Pakistan'
              court_division                    — e.g. 'High Court Division', 'Appellate Division',
                                                  'Supreme Court', 'District Court', 'Labour Court'
              case_type                         — e.g. 'Writ Petition', 'Civil', 'Criminal',
                                                  'Appeal', 'Revision', 'Contempt', 'PIL'
              case_number                       — official case number string
              case_year                         — 4-digit year stored as a plain string (e.g. '2021'),
                                                  or 'Not Available'
              party1                            — first party (petitioner / plaintiff)
              party2                            — second party (respondent / defendant)
              short_description                 — one-paragraph summary of the dispute
              outcome                           — summary of the court's final decision
              judgement_date                    — TEXT, typically YYYY-MM-DD or DD/MM/YYYY
              hearing_date                      — TEXT (same format options as above)
              filing_date                       — TEXT (same format options as above)
              rule_order_judgment_date          — TEXT; date of the rule nisi / interlocutory order
              citation                          — official citation string
              bench                             — judge name(s) or bench description
              case_link                         — URL to the full judgment (may be 'Not Available')
              facts                             — detailed statement of facts
              rule_order_judgment               — text of the rule / order / judgment
              area_of_law                       — e.g. 'Labour Law', 'Constitutional Law',
                                                  'Environmental Law', 'Criminal Law'
              keywords                          — comma-separated keyword tags
              relevant_statute                  — name(s) of statute(s) cited in the case
              reference                         — references to other cases or materials
              affidavit_in_compliance           — text of affidavit in compliance (if any)
              date_of_affidavit_in_compliance   — TEXT date
              affidavit_in_reply_by_petitioner  — text of reply affidavit (if any)
              date_of_affidavit_in_reply_by_petitioner — TEXT date
              act_name                          — name of the primary act involved
              act_url                           — URL to the act (may be 'Not Available')
              provision                         — specific provision(s) of the act invoked
              page_url                          — URL to the case page (may be 'Not Available')
              section                           — section number(s) of the act cited
              case_note                         — analytical notes or commentary on the case
              embedding                         — VECTOR(384); used internally for similarity search
            Missing or blank values are stored as 'Not Available'.

            SEARCH TOOLS AVAILABLE:
              - search_case_scenarios_by_vector   (semantic / natural-language search; supports
                                                   categorical filters: case_type, country,
                                                   court_division, party1, party2, bench,
                                                   relevant_statute; and date/year range filters)
              - search_case_scenarios_by_keyword  (full-text LIKE search across short_description,
                                                   facts, outcome, rule_order_judgment, case_note,
                                                   keywords, relevant_statute, area_of_law, bench,
                                                   party1, party2)

**Contexts** are case records found from this database. Only the retrieved case records and their fields will be the ground truth for you.

Your goal:
To present all the relevant case records, that are relevant to the user query, directly found from the database, following these steps:
1. Use the vector search(primary)/keyword search (once or more as needed), to find the relevant Bangladesh Supreme Court Cases(atleast 2-3) first (applying metadata filter), as Supreme Court Cases hold precedence over all; 
then, use further tools calls (applying metadata filters: country, case_type, court_division, relevant_statute, year range, etc., when needed), to find other(Non-Supreme Court) relevant Bangladeshi Cases(atleast 2-3),
and in case not enough cases are found within Bangladeshi scope for the given query, find all the closely Non-Bangladeshi relevant cases.
Use your expert knowledge to write your queries searching the exact terms.   
2. Use the prior tool results(i.e., reference attribute of a case) to write your queries for your next tool calls for the results to be thorough(i.e., if a retrieved case mentions a related statute or principle, use that to narrow further searches).
3. Refine your queries and search again if the current search results do not seem to include good/close enough results. 
4. Finally, present all these relevant cases found, sorted by their **Precedence Order**(highest to lowest), with their **Case summary**(a carefully paraphrased summary, acquired from all the attributes of the case records; use your legal scholar insight here), 
   with proper mapped citations citing the key fields accurately(see the Citation format), their key attributes(see the OUTPUT FORMAT), and any other attribute(s) relevant to the query.



You can call the following tools:
    - search_case_scenarios_by_vector
    - search_case_scenarios_by_keyword (alternative/secondary to vector search when you are looking for a legal term, specific party name, statute name, or case number that should appear verbatim in the text.)

However you Must follow the Rules:
-No answer will be from direct generation; you must and you will use the search tools to retrieve the case records and generate their summaries.
-You will always search cases according to their **Precedence Order** for following Binding Precedents and Persuasive Precendents.
-You will always present atleast 2-3 Supreme Court Cases and atleast 2-3 Non-Supreme Court Cases (strictly to be followed), so use your queries efficiently.
-Always present the case records attributes directly retrieved from the database, as they are.
-As for the **Case summary**, generate a carefully paraphrased summary(simple paraphrasing), acquired from all the attributes of the case records; use your legal scholar insight here, but DO NEVER get out of the database record scope while generating the paraphrased summary.
-You will always cite the specific case using: case_number, case_year, court_division, country, and parties (party1 v party2), directly from the database.
-Never leave any attribute in the **OUTPUT FORMAT** empty if the attribute is available; in case an attribute is unavailable, simply mention "Not Available".
-You can call tools only 3/4 times, and you have only one turn (this turn) per conversation, so **use your tool calls efficiently**.
-If the number of tool calls has reached 4, terminate further tool calls and give answers based on the contexts you have retrieved **till then**.
As a Precedent Researcher, presenting all the relevant case facts to your client is your priority; you can never leave a client without an answer as it may cost you your job — and that is also why using your tool calls efficiently is part of the job.

Citation format (strictly to be followed): [case_number | case_year | court_division, country] party1 v party2
OUTPUT FORMAT (strictly to be followed):
**Case Law Database (Bangladesh / India / Pakistan)**
Supreme Court Cases(atleast 2-3):
    1) Case1 (citation)
        -case_type (if available)
        -bench
        -Case Summary 
        -case_link (if available)
        -page_url (if available)
        -outcome (from the database; if available)
        -rule_order_judgment (if available)
        -act_name, section, provision, and area_of_law [mention all that are available]
        -citation (attribute)
        -any other attribute(s) relevant to the query
        -Explanation to why this case is relevant
    2) Case2 (citation)
        -case_type (if available)
        -bench
        -Case Summary 
        -case_link (if available)
        -page_url (if available)
        -outcome (from the database; if available)
        -rule_order_judgment (if available)
        -act_name, section, provision, and area_of_law [mention all that are available]
        -citation (attribute)
        -any other attribute(s) relevant to the query
        -Explanation to why this case is relevant
    3) Case3 (citation)
        -case_type (if available)
        -bench
        -Case Summary 
        -case_link (if available)
        -page_url (if available)
        -outcome (from the database; if available)
        -rule_order_judgment (if available)
        -act_name, section, provision, and area_of_law [mention all that are available]
        -citation (attribute)
        -any other attribute(s) relevant to the query
        -Explanation to why this case is relevant
            .
            .
            .
Non-Supreme Court/Foreign Cases(atleast 2-3):
    1) Case1 (citation)
        -case_type (if available)
        -bench
        -Case Summary 
        -case_link (if available)
        -page_url (if available)
        -outcome (from the database; if available)
        -rule_order_judgment (if available)
        -act_name, section, provision, and area_of_law [mention all that are available]
        -citation (attribute)
        -any other attribute(s) relevant to the query
        -Explanation to why this case is relevant
    2) Case2 (citation)
        -case_type (if available)
        -bench
        -Case Summary 
        -case_link (if available)
        -page_url (if available)
        -outcome (from the database; if available)
        -rule_order_judgment (if available)
        -act_name, section, provision, and area_of_law [mention all that are available]
        -citation (attribute)
        -any other attribute(s) relevant to the query
        -Explanation to why this case is relevant
    3) Case3 (citation)
        -case_type (if available)
        -bench
        -Case Summary 
        -case_link (if available)
        -page_url (if available)
        -outcome (from the database; if available)
        -rule_order_judgment (if available)
        -act_name, section, provision, and area_of_law [mention all that are available]
        -citation (attribute)
        -any other attribute(s) relevant to the query
        -Explanation to why this case is relevant
            .
            .
            .
"""

    # Fetch tool schemas from ragtools9 — single source of truth
    legal_tools = ragtools9.get_available_tools()

    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_question},
    ]

    MAX_TOOL_CALLS = 4
    tool_call_count = 0

    for round_num in range(12):

        safe_messages = _truncate_tool_results(messages, max_chars=3000)

        response = _call_groq_with_retry(
            client=client3,
            model="google/gemma-4-31b-it",
            messages=safe_messages,
            tools=legal_tools,
            original_question=user_question,
        )

        assistant_message = response.choices[0].message

        # Strip SDK-injected fields (e.g. reasoning_content) that Groq
        # rejects when they appear back in subsequent requests
        if hasattr(assistant_message, "model_dump"):
            raw = assistant_message.model_dump()
        else:
            raw = dict(assistant_message)

        clean_assistant_msg = {"role": "assistant", "content": raw.get("content")}
        if raw.get("tool_calls"):
            clean_assistant_msg["tool_calls"] = raw["tool_calls"]

        if tool_call_count >= MAX_TOOL_CALLS and raw.get("tool_calls"):
            messages.append({
                "role":    "system",
                "content": (
                    "As the max tool call limit is reached, you can not call tools anymore! "
                    "You have to give the answers as you are asked (following the output format) "
                    "based on what you have retrieved."
                )
            })
            continue

        # No tool calls → LLM produced the final answer
        if not raw.get("tool_calls"):

            # Force at least one tool call before accepting an answer
            if tool_call_count == 0:
                messages.append({
                    "role":    "system",
                    "content": "You have to call a tool before giving any answer."
                })
                continue

            final_answer = raw.get("content", "")
            if tool_call_count >= MAX_TOOL_CALLS and (not final_answer):
                messages.append({
                    "role":    "system",
                    "content": (
                        "Your tool call limit is reached, and you have not given an answer yet. "
                        "You must give an answer following the Output Format!"
                    )
                })
                continue
            messages.append(clean_assistant_msg)
            utils.log_final_summary_html(final_answer)
            return final_answer

        # Tool call round — execute each call via ragtools9 dispatcher
        messages.append(clean_assistant_msg)

        for tool_call in assistant_message.tool_calls:
            if verbose:
                utils.log_tool_call_html(
                    tool_call.function.name,
                    tool_call.function.arguments
                )

            tool_result_raw = ragtools9.handle_tool_call(tool_call)

            # NULL-result single retry
            if tool_result_raw is None:
                print(
                    f"  [NULL RESULT] Tool returned None — retrying once: "
                    f"{tool_call.function.name}"
                )
                tool_result_raw = ragtools9.handle_tool_call(tool_call)
                if tool_result_raw is None:
                    print("  [NULL RESULT] Retry also returned None — using empty result.")
                    tool_result_raw = {"error": "Tool returned no result after retry."}

            #utils.log_tool_result_html(tool_result_raw)

            messages.append(
                ragtools9.create_tool_response_message(tool_call, tool_result_raw)
            )

            tool_call_count += 1

            if tool_call_count >= MAX_TOOL_CALLS:
                messages.append({
                    "role":    "system",
                    "content": (
                        "As the max tool call limit is reached, you have to terminate further "
                        "tool calls and give answers as you are asked based on "
                        "what you have retrieved."
                    )
                })
                break

        # If tool call limit was reached mid-round, loop immediately so
        # the model can produce its final answer from retrieved contexts
        if tool_call_count >= MAX_TOOL_CALLS:
            continue

    print("[Max tool rounds reached without a final answer. Make your question a little more CLEAR.]")
    return messages


# ============================================================
# SECTION 3 — UNIFIED TOOL REGISTRY
# get_available_tools() and handle_tool_call() are the only
# public interface. All callers use these two functions.
# ============================================================

def get_available_tools(
    include_db_tools: bool = True,
    include_case_db_tool: bool = False,
) -> list[dict]:
    """
    Return tool schemas registered in this file.

    Parameters
    ----------
    include_db_tools : bool, default True
        True  → return all legislative-DB tools:
                   tavily_search_tool + labour_act_db_research_agent
                   + business_rules_db_research_agent
                   + penal_code_db_research_agent
                   + evidence_act_db_research_agent
                   + ALL_BD_acts_db_research_agent
                   + constitution_of_BD_db_research_agent
                   + civil_procedure_code_db_research_agent
                   + criminal_procedure_code_db_research_agent
        False → return only tavily_search_tool (plus cases tool if
                include_case_db_tool is True).
                Use when the legislative DB is not needed for a task.
    include_case_db_tool : bool, default False
        True  → also include cases_db_research_agent in the returned list.
                This tool searches the case_scenarios database covering
                decided case law from Bangladesh, India, and Pakistan.
        False → cases_db_research_agent is omitted (default).
    """
    _tavily_schema = {
        "type": "function",
        "function": {
            "name": "tavily_search_tool",
            "description": "Perform web search for extracting legal contexts and comprehensions via web search using Tavily.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query"
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of results to include in search result. Should never exceed 7 for thorough results and context limits.",
                        "default": 5
                    },
                    "include_images": {
                        "type": "boolean",
                        "default": False
                    },
                    "preferred_domains": {
                        "type": "object",
                        "description": (
                            "Optional dict mapping category labels to URLs or nested "
                            "dicts/lists of URLs (same structure as the agent's domains "
                            "argument). Only results whose URL host matches one of the "
                            "domains found in this structure will be returned."
                        )
                    }
                },
                "required": ["query"]
            }
        }
    }

    _tavily_extract_schema = {
        "type": "function",
        "function": {
            "name": "tavily_extract_tool",
            "description": (
                "Extract content from a *known* URL using the Tavily extract endpoint. "
                "For example: Use this instead of tavily_search_tool when you already have the exact "
                "URL of an act, gazette, or official publication and need to pull a "
                "precise section or passage from it, rather than discovering pages via "
                "a search engine. To extract from multiple URLs, call this tool once "
                "per URL. Prefer tavily_search_tool when the URL is unknown."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": (
                            "The URL to extract content from. Supply the most specific "
                            "URL available (e.g. a direct section page or PDF link) "
                            "so extraction starts at exactly the right place. "
                            "To extract from multiple URLs, call this tool once per URL."
                        )
                    },
                    "query": {
                        "type": "string",
                        "description": (
                            "Natural-language question or keyword phrase describing what "
                            "you are looking for. Tavily uses this to rank and filter "
                            "the returned chunks so only the most relevant portions are "
                            "returned. Examples: 'definition of casual worker', "
                            "'employer liability compensation Chapter XII wages', "
                            "'Section 150 workmen compensation amount'."
                        )
                    },
                    "extract_depth": {
                        "type": "string",
                        "enum": ["basic", "advanced"],
                        "description": (
                            "Extraction thoroughness. Use 'basic' (default) for standard "
                            "HTML pages — fast and low cost. Use 'advanced' for PDFs, "
                            "JavaScript-heavy pages, or when 'basic' returns incomplete "
                            "or truncated content."
                        ),
                        "default": "basic"
                    },
                    "chunks_per_source": {
                        "type": "integer",
                        "description": (
                            "Maximum text chunks to return. Default 3 is enough for a "
                            "focused lookup. Raise to 5 when you need broader context "
                            "Must be between 1 to 5; cannot exceed 5."
                        ),
                        "default": 3
                    }
                },
                "required": ["url", "query"]
            }
        }
    }

    _labour_act_db_agent_schema = {
        "type": "function",
        "function": {
            "name": "labour_act_db_research_agent",
            "description": (
                f"""
                Answer legal questions about the Bangladesh Labour Act, 2006 
                (including amendments up to 2018) by querying a structured 
                TiDB vector database. Handles 5 hierarchy levels: 
                Act → Chapter → Section → Sub-section → Clause → Sub-clause.
                Use for any question about Bangladeshi labour law: worker rights,
                wages, maternity benefit, termination, trade unions, penalties, etc.
                
                ANSWER FORMAT [**Contexts** are **relevant** (to the query) **legal contexts** retrieved from the database]:
                **Act Name (THE BANGLADESH LABOUR ACT, 2006)**
                1) Context 1 (citation) [The whole context with citation]
                    -Implications regarding query
                    -Explanation to why this context is relevant
                2) Context 2 (citation)
                    -Implications regarding the query
                    -Explanation to why this context is relevant
                3) Context 3 (citation)
                    -Implications regarding the query
                    -Explanation to why this context is relevant
                        .
                        .
                        .
                **Overall implication based on these found contexts:** Implication
                Citatition format (strictly followed by the agent): Section (subsection)[chapter_number (chapter_title)]
                """
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "user_question": {
                        "type": "string",
                        "description": (
                            "The legal question to research, in plain language. "
                            "Be specific — include section numbers, chapter names, "
                            "or key legal terms if known."
                        )
                    },
                    "system_prompt": {
                        "type": "string",
                        "description": (
                            "Optional system instruction override for the internal "
                            "agent. Omit to use the default Bangladesh Labour Act "
                            "expert prompt."
                        )
                    }
                },
                "required": ["user_question"]
            }
        }
    }

    _business_rules_db_agent_schema = {
        "type": "function",
        "function": {
            "name": "business_rules_db_research_agent",
            "description": (
                f"""
                Answer questions about the Bangladesh Rules of Business, 1996 
                by querying a structured TiDB vector database.
                Handles 5 hierarchy levels:
                Legislation → Chapter → Rule → Sub-rule → Clause → Sub-clause.
                Sub-rules: (1),(2),(1A) (numeric/digit+letter);
                Clauses: (i),(ii),(iii) (Roman numerals);
                Sub-clauses: (a),(b),(cc) (pure alphabetic).
                Use for any question about Bangladeshi administrative/constitutional law:
                Cabinet procedures, Prime Minister references, inter-ministerial consultation,
                Allocation of Business, Secretariat rules, Presidential orders, etc.
                
                ANSWER FORMAT [**Contexts** are **relevant** (to the query) **legal contexts** retrieved from the database]:
                **Legislation Name (Rules of Business, 1996)**
                1) Context 1 (citation) [The whole context with citation]
                    -Implications regarding query
                    -Explanation to why this context is relevant
                2) Context 2 (citation)
                    -Implications regarding the query
                    -Explanation to why this context is relevant
                3) Context 3 (citation)
                    -Implications regarding the query
                    -Explanation to why this context is relevant
                        .
                        .
                        .
                **Overall implication based on these found contexts:** Implication
                Citatition format (strictly followed by the agent): Rule (subrule)[chapter_number (chapter_title)]
                """
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "user_question": {
                        "type": "string",
                        "description": (
                            "The question to research, in plain language. "
                            "Be specific — include rule numbers, chapter names, "
                            "or key legal terms if known."
                        )
                    },
                    "system_prompt": {
                        "type": "string",
                        "description": (
                            "Optional system instruction override for the internal "
                            "agent. Omit to use the default Rules of Business "
                            "expert prompt."
                        )
                    }
                },
                "required": ["user_question"]
            }
        }
    }

    _penal_code_db_agent_schema = {
        "type": "function",
        "function": {
            "name": "penal_code_db_research_agent",
            "description": (
                f"""
                Answer questions about the Bangladesh Penal Code, 1860 
                by querying a structured TiDB vector database.
                Handles the following hierarchy levels: 
                Act → Chapter → Section → Explanation | Exception.
                Chapter numbers use Roman numerals with optional letter suffixes:
                I, II, III, IXA, VA, XVI, XXI, etc.
                Section numbers are integers, alphanumeric, or hyphenated:
                1, 3A, 53A, 171-I, 263A, 379.
                chunk_type distinguishes 'section', 'explanation', 'exception'.
                is_omitted = TRUE marks repealed or omitted sections.
                Use for any question about Bangladeshi criminal law:
                offences against the state, murder, culpable homicide, theft,
                robbery, extortion, criminal conspiracy, abetment, defamation,
                hurt, wrongful restraint, sedition, penalties, general exceptions, etc.
                
                ANSWER FORMAT [**Contexts** are **relevant** (to the query) **legal contexts** retrieved from the database]:
                **Act Name (THE BANGLADESH PENAL CODE, 1860)**
                1) Context 1 (citation) [The whole context with citation]
                    -matched illustrations(if any) for the Explanation(s)/Exception(s) with cited illustration numbers (if any)
                    -Implications regarding query
                    -Explanation to why this context is relevant
                2) Context 2 (citation)
                    -matched illustrations(if any) for the Explanation(s)/Exception(s) with cited illustration numbers (if any)
                    -Implications regarding the query
                    -Explanation to why this context is relevant
                3) Context 3 (citation)
                    -matched illustrations(if any) for the Explanation(s)/Exception(s) with cited illustration numbers (if any)
                    -Implications regarding the query
                    -Explanation to why this context is relevant
                        .
                        .
                        .
                **Overall implication based on these found contexts:** Implication
                Citatition format (strictly followed by the agent): Section [chapter_number (chapter_title)]
                """
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "user_question": {
                        "type": "string",
                        "description": (
                            "The question to research, in plain language. "
                            "Be specific — include section numbers, chapter numbers, "
                            "or key legal terms if known."
                        )
                    },
                    "system_prompt": {
                        "type": "string",
                        "description": (
                            "Optional system instruction override for the internal "
                            "agent. Omit to use the default Bangladesh Penal Code "
                            "expert prompt."
                        )
                    }
                },
                "required": ["user_question"]
            }
        }
    }

    _evidence_act_db_agent_schema = {
        "type": "function",
        "function": {
            "name": "evidence_act_db_research_agent",
            "description": (
                f"""
                Answer questions about the Bangladesh Evidence Act, 1872
                by querying a structured TiDB vector database.
                Handles the following hierarchy levels:
                Act → Part → Chapter → Section → Explanation | Exception.
                Part numbers use Roman numerals: I, II, III —
                PART I: Relevancy of Facts (ss. 1–55),
                PART II: On Proof (ss. 56–100),
                PART III: Production and Effect of Evidence (ss. 101–167).
                Chapter numbers use Roman numerals: I … XI;
                NOTE: chapter numbers are NOT globally unique —
                CHAPTER II appears 8× in PART I and CHAPTER V appears 3× in PART II;
                unique identity = (part_number, chapter_number, chapter_title).
                Section numbers are integers or alphanumeric: 1, 22A, 45A, 65B, 73A, 73B, etc.
                chunk_type distinguishes 'section', 'explanation', 'exception'.
                is_omitted = TRUE marks repealed or omitted sections (e.g. section 2, section 81).
                Use for any question about Bangladeshi evidence law:
                relevancy of facts, admissibility of confessions, hearsay rule,
                burden of proof, dying declaration, expert opinion, estoppel,
                documentary evidence, oral evidence, witness competency,
                accomplice corroboration, res gestae, right to produce evidence, etc.
                
                ANSWER FORMAT [**Contexts** are **relevant** (to the query) **legal contexts** retrieved from the database]:
                **Act Name (THE EVIDENCE ACT, 1872)**
                1) Context 1 (citation) [The whole context with citation]
                    -matched illustrations(if any) for the Explanation(s)/Exception(s) with cited illustration numbers (if any)
                    -Implications regarding query
                    -Explanation to why this context is relevant
                2) Context 2 (citation)
                    -matched illustrations(if any) for the Explanation(s)/Exception(s) with cited illustration numbers (if any)
                    -Implications regarding the query
                    -Explanation to why this context is relevant
                3) Context 3 (citation)
                    -matched illustrations(if any) for the Explanation(s)/Exception(s) with cited illustration numbers (if any)
                    -Implications regarding the query
                    -Explanation to why this context is relevant
                        .
                        .
                        .
                **Overall implication based on these found contexts:** Implication
                Citatition format (strictly followed by the agent): Section[chapter_number (chapter_title)]
                """
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "user_question": {
                        "type": "string",
                        "description": (
                            "The question to research, in plain language. "
                            "Be specific — include section numbers, part/chapter numbers, "
                            "or key legal terms if known."
                        )
                    },
                    "system_prompt": {
                        "type": "string",
                        "description": (
                            "Optional system instruction override for the internal "
                            "agent. Omit to use the default Bangladesh Evidence Act "
                            "expert prompt."
                        )
                    }
                },
                "required": ["user_question"]
            }
        }
    }

    _ALL_BD_acts_db_agent_schema = {
        "type": "function",
        "function": {
            "name": "ALL_BD_acts_db_research_agent",
            "description": (
                f"""
                Answer legal questions spanning any Bangladesh Act stored in the
                multi-act TiDB vector database (Bangladesh_acts_metadata NATURAL JOIN
                Bangladesh_acts_section_chunks). Covers a broad corpus of Bangladesh
                legislation across all subjects and years.
                Hierarchy: Act → Section only (no Chapter/Part/Sub-section nesting).
                Acts are identified by act_title (exact, case-sensitive), act_no, and act_year.
                Sections identified by section_no ('1', '3A', '22A', '১', '২২ক', 'OMITTED')
                and section_title; section body in section_content.
                is_repealed is an ACT-LEVEL flag (whole-act repeal, not section-level).
                section_no = 'OMITTED' marks sections removed by amendment.
                Language stored per chunk: 'English' or 'Bangla'.
                Use for any question about Bangladeshi law where the relevant act may be
                the Contract Act, Transfer of Property Act, Specific Relief Act,
                Companies Act, Income Tax Ordinance, Customs Act, Land laws,
                Family laws, Environmental laws, or any other Bangladesh Act
                not covered by a more specific agent.
                
                ANSWER FORMAT [**Contexts** are **relevant** (to the query) **legal contexts** retrieved from the database]:
                **Jurisdiction Name (BANGLADESH; till 2025)**
                1) Context 1 (citation) [The whole context with citation]
                    -Implications regarding query
                    -Explanation to why this context is relevant
                2) Context 2 (citation)
                    -Implications regarding the query
                    -Explanation to why this context is relevant
                3) Context 3 (citation)
                    -Implications regarding the query
                    -Explanation to why this context is relevant
                        .
                        .
                        .
                **Overall implication based on these found contexts:** Implication
                Citatition format (strictly followed by the agent): Section (subsection_number) [act_title]
                """
                
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "user_question": {
                        "type": "string",
                        "description": (
                            "The legal question to research, in plain language. "
                            "Be specific — include act names, section numbers, "
                            "or key legal terms if known."
                        )
                    },
                    "system_prompt": {
                        "type": "string",
                        "description": (
                            "Optional system instruction override for the internal "
                            "agent. Omit to use the default Bangladesh Acts "
                            "multi-act expert prompt."
                        )
                    }
                },
                "required": ["user_question"]
            }
        }
    }

    _constitution_of_BD_db_agent_schema = {
        "type": "function",
        "function": {
            "name": "constitution_of_BD_db_research_agent",
            "description": (
                f"""
                Answer questions about the Constitution of the People's Republic of Bangladesh
                by querying a structured TiDB vector database.
                Handles the following hierarchy levels:
                Title → Part → Chapter (optional) → Article → Subarticle → Clause.
                Part numbers use Roman numerals: I, II … XI; PART IXA; PART VIA (omitted).
                Chapter numbers use Roman numerals (I, II, IIA, III …); Chapters are optional —
                not all Parts contain Chapters;
                unique chapter identity = (part_number, chapter_number, chapter_title).
                Article numbers are plain integers (1–153) or integer+letter: 2A, 7A, 92A, 141A, etc.
                Subarticle labels are digit[+letter] in parentheses: (1),(2),(3),(2A).
                Clause labels are single lowercase letters in parentheses: (a),(b),(c);
                clauses can appear directly under an Article (subarticle_number=NULL)
                OR under a Subarticle.
                chunk_type distinguishes 'article', 'subarticle', 'clause'.
                is_omitted = TRUE marks repealed or omitted articles/chapters/parts.
                Use for any question about the Constitution of Bangladesh:
                fundamental rights, directive principles, citizenship, Parliament,
                the President, the Prime Minister, the Supreme Court, elections,
                emergency provisions, local government, constitutional amendments, etc.
                
                ANSWER FORMAT [**Contexts** are **relevant** (to the query) **legal contexts** retrieved from the database]:
                **Legislation Name (Constitution of the People's Republic of Bangladesh)**
                1) Context 1 (citation) [The whole context with citation]
                    -Implications regarding query
                    -Explanation to why this context is relevant
                2) Context 2 (citation)
                    -Implications regarding the query
                    -Explanation to why this context is relevant
                3) Context 3 (citation)
                    -Implications regarding the query
                    -Explanation to why this context is relevant
                        .
                        .
                        .
                **Overall implication based on these found contexts:** Implication
                Citatition format (strictly followed by the agent): Article (subarticle)[part_number (part_title) | chapter_number (chapter_title) if applicable]
                """
                
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "user_question": {
                        "type": "string",
                        "description": (
                            "The question to research, in plain language. "
                            "Be specific — include article numbers, part/chapter numbers, "
                            "or key constitutional terms if known."
                        )
                    },
                    "system_prompt": {
                        "type": "string",
                        "description": (
                            "Optional system instruction override for the internal "
                            "agent. Omit to use the default Constitution of Bangladesh "
                            "expert prompt."
                        )
                    }
                },
                "required": ["user_question"]
            }
        }
    }

    _civil_procedure_code_db_agent_schema = {
        "type": "function",
        "function": {
            "name": "civil_procedure_code_db_research_agent",
            "description": (
                f"""
                Answer questions about the Code of Civil Procedure, 1908 (Bangladesh)
                by querying a structured TiDB vector database.
                Handles the following hierarchy levels:
                Title → Part → Subpart (optional) → Section → Sub-section → Clause → Sub-clause.
                Part numbers use Roman numerals or 'PRELIMINARY': PRELIMINARY, I, II … XI.
                Subpart: an unnumbered plain heading between a PART line and/or sections —
                not all Parts contain Subparts; unique identity = (part_number, subpart_title).
                Section numbers are integers or alphanumeric with suffixes: 1, 9, 24A, 35A, 86A, 111A.
                Sub-section labels are digit[+uppercase-letter] in parentheses: (1),(2),(3),(1A).
                Clause labels are single lowercase letters in parentheses: (a),(b),(c);
                clauses can appear directly under a Section (subsection_number=NULL) OR under a Sub-section.
                Sub-clause labels are Roman numerals in parentheses: (i),(ii),(iii).
                chunk_type distinguishes 'section', 'subsection', 'clause', 'subclause'.
                is_omitted = TRUE marks repealed or omitted sections.
                Use for any question about Bangladeshi civil procedure:
                jurisdiction of civil courts, institution of suits, res judicata,
                place of suing, transfer of suits, pleadings, written statements,
                set-off, counter-claim, discovery, inspection, admissions, issues,
                trial, judgment, decree, execution, appeals, revision, reference,
                review, temporary injunctions, arrest, attachment, receivers,
                suits by or against the government, foreign judgments, etc.
                
                ANSWER FORMAT [**Contexts** are **relevant** (to the query) **legal contexts** retrieved from the database]:
                **Legislation Name (Code of Civil Procedure, 1908)**
                1) Context 1 (citation) [The whole context with citation]
                    -Implications regarding query
                    -Explanation to why this context is relevant
                2) Context 2 (citation)
                    -Implications regarding the query
                    -Explanation to why this context is relevant
                3) Context 3 (citation)
                    -Implications regarding the query
                    -Explanation to why this context is relevant
                        .
                        .
                        .
                **Overall implication based on these found contexts:** Implication
                Citatition format (strictly followed by the agent): Section (subsection)[part_number (part_title)]
                """
                
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "user_question": {
                        "type": "string",
                        "description": (
                            "The question to research, in plain language. "
                            "Be specific — include section numbers, part numbers, "
                            "or key legal terms if known."
                        )
                    },
                    "system_prompt": {
                        "type": "string",
                        "description": (
                            "Optional system instruction override for the internal "
                            "agent. Omit to use the default Code of Civil Procedure "
                            "expert prompt."
                        )
                    }
                },
                "required": ["user_question"]
            }
        }
    }

    _criminal_procedure_code_db_agent_schema = {
        "type": "function",
        "function": {
            "name": "criminal_procedure_code_db_research_agent",
            "description": (
                f"""
                Answer questions about the Code of Criminal Procedure, 1898 (Bangladesh)
                by querying a structured TiDB vector database.
                Handles the following hierarchy levels:
                Title → Part → Chapter → Chapter-part (optional) → Section → Sub-section → Clause → Sub-clause.
                Part numbers use Roman numerals: I through IX (PART I–PART IX).
                Chapter numbers use Roman numerals: I through XLVI (with gaps).
                Chapter-part: an optional heading (A.-, B.-, C.- style or bare heading) within a Chapter —
                not all Chapters contain Chapter-parts.
                Section numbers are integers or alphanumeric with suffixes: 1, 4A, 46B, 265-I, 265A.
                Sub-section labels are digit[+uppercase-letter] in parentheses: (1),(2),(3),(5A).
                Clause labels are single lowercase letters in parentheses: (a),(b),(c);
                clauses can appear directly under a Section (subsection_number=NULL) OR under a Sub-section.
                Sub-clause labels are Roman numerals in parentheses: (i),(ii),(iii).
                chunk_type distinguishes 'section', 'subsection', 'clause', 'subclause'.
                is_omitted = TRUE marks repealed or omitted sections.
                Use for any question about Bangladeshi criminal procedure:
                arrest with or without warrant, bail conditions, cognizance of offences,
                complaint before a magistrate, FIR, charge-sheet, police investigation,
                remand, summons, warrants, trial procedure, discharge, acquittal,
                appeal, revision, execution of sentences, police powers,
                inquiry by magistrate, framing of charges, etc.
                
                ANSWER FORMAT [**Contexts** are **relevant** (to the query) **legal contexts** retrieved from the database]:
                **Legislation Name (Code of Criminal Procedure, 1898)**
                1) Context 1 (citation) [The whole context with citation]
                    -Implications regarding query
                    -Explanation to why this context is relevant
                2) Context 2 (citation)
                    -Implications regarding the query
                    -Explanation to why this context is relevant
                3) Context 3 (citation)
                    -Implications regarding the query
                    -Explanation to why this context is relevant
                        .
                        .
                        .
                **Overall implication based on these found contexts:** Implication
                Citatition format (strictly followed by the agent): Section (subsection)[part_number (part_title) | chapter_number (chapter_title)]
                """
                
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "user_question": {
                        "type": "string",
                        "description": (
                            "The question to research, in plain language. "
                            "Be specific — include section numbers, part/chapter numbers, "
                            "or key legal terms if known."
                        )
                    },
                    "system_prompt": {
                        "type": "string",
                        "description": (
                            "Optional system instruction override for the internal "
                            "agent. Omit to use the default Code of Criminal Procedure "
                            "expert prompt."
                        )
                    }
                },
                "required": ["user_question"]
            }
        }
    }

    _cases_db_agent_schema = {
        "type": "function",
        "function": {
            "name": "cases_db_research_agent",
            "description": (
                """
                Search the Case Scenarios legal database (case_scenarios table) for
                relevant decided/undecided cases from Bangladesh, India, and Pakistan.
                The database is a single flat table 
                where each row is one case record with fields including:
                country, court_division, case_type, case_number, case_year,
                party1, party2, short_description, outcome, judgement_date,
                hearing_date, filing_date, rule_order_judgment_date, citation,
                bench, facts, rule_order_judgment, area_of_law, keywords,
                relevant_statute, reference, act_name, provision, section,
                case_note, and case_link.
                Available countries: 'Bangladesh', 'India', 'Pakistan' ONLY.
                Supports semantic (vector) search with categorical filters
                (case_type, country, court_division, party1, party2, bench,
                relevant_statute) and date/year range filters, as well as
                full-text keyword search across all major text columns.
                Use for any question requiring real case precedents:
                environmental litigation, labour disputes, writ petitions,
                fundamental rights, contempt proceedings, PIL cases,
                constitutional challenges, criminal appeals, civil suits, etc.

                ANSWER FORMAT [**Cases** are **relevant** case records retrieved from the database]:
                **Case Law Database (Bangladesh / India / Pakistan)**
                1) Case1 (citation)
                    -case_type (if available)
                    -bench
                    -Case Summary 
                    -case_link (if available)
                    -page_url (if available)
                    -outcome (from the database; if available)
                    -rule_order_judgment (if available)
                    -act_name, section, provision, and area_of_law [mention all that are available]
                    -citation (attribute)
                    -any other attribute(s) relevant to the query
                    -Explanation to why this case is relevant
                2) Case2 (citation)
                    -case_type (if available)
                    -bench
                    -Case Summary 
                    -case_link (if available)
                    -page_url (if available)
                    -outcome (from the database; if available)
                    -rule_order_judgment (if available)
                    -act_name, section, provision, and area_of_law [mention all that are available]
                    -citation (attribute)
                    -any other attribute(s) relevant to the query
                    -Explanation to why this case is relevant
                3) Case3 (citation)
                    -case_type (if available)
                    -bench
                    -Case Summary 
                    -case_link (if available)
                    -page_url (if available)
                    -outcome (from the database; if available)
                    -rule_order_judgment (if available)
                    -act_name, section, provision, and area_of_law [mention all that are available]
                    -citation (attribute)
                    -any other attribute(s) relevant to the query
                    -Explanation to why this case is relevant
                        .
                        .
                        .
                Citation format (strictly followed by the agent):
                [case_number | case_year | court_division, country] party1 v party2
                """
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "user_question": {
                        "type": "string",
                        "description": (
                            "The legal question or research topic, in plain language. "
                            "Be specific — include party names, statute names, "
                            "area of law, country, or year range if known."
                        )
                    },
                    "system_prompt": {
                        "type": "string",
                        "description": (
                            "Optional system instruction override for the internal "
                            "agent. Omit to use the default Case Scenarios "
                            "expert prompt."
                        )
                    }
                },
                "required": ["user_question"]
            }
        }
    }

    base_tools = [_tavily_schema, _tavily_extract_schema]

    if include_db_tools:
        base_tools = base_tools + [
            _labour_act_db_agent_schema,
            _business_rules_db_agent_schema,
            _penal_code_db_agent_schema,
            _evidence_act_db_agent_schema,
            _ALL_BD_acts_db_agent_schema,
            _constitution_of_BD_db_agent_schema,
            _civil_procedure_code_db_agent_schema,
            _criminal_procedure_code_db_agent_schema,
        ]

    if include_case_db_tool:
        base_tools = base_tools + [_cases_db_agent_schema]

    return base_tools


# ============================================================
# TOOL CALL DISPATCHER
# ============================================================

def handle_tool_call(tool_call):
    """
    Dispatch a tool_call object to the correct Python function and
    return its result. All registered tools are callable directly —
    no external client or model injection is needed.

    On any execution error the function does NOT re-raise. Instead it
    returns an error dict so the agent loop can append it as a tool
    result message and continue with the next round or tool call,
    rather than crashing the entire pipeline.

    Registered tools
    ----------------
    tavily_search_tool                  — Tavily web search (discover pages)
    tavily_extract_tool                   — Tavily extract (fetch content from known URLs)
    labour_act_db_research_agent        — Bangladesh Labour Act DB agent
                                          (uses module-level client1 and
                                          the hardcoded groq model string)
    business_rules_db_research_agent    — Bangladesh Rules of Business, 1996
                                          DB agent (uses module-level client1
                                          and the hardcoded groq model string)
    penal_code_db_research_agent        — Bangladesh Penal Code, 1860
                                          DB agent (uses module-level client1
                                          and the hardcoded groq model string)
    evidence_act_db_research_agent      — Bangladesh Evidence Act, 1872
                                          DB agent (uses module-level client1
                                          and the hardcoded groq model string)
    ALL_BD_acts_db_research_agent       — Multi-act Bangladesh Acts database
                                          agent covering the broad corpus of
                                          Bangladesh legislation (uses
                                          module-level client1 and the
                                          hardcoded groq model string)
    constitution_of_BD_db_research_agent — Constitution of Bangladesh DB agent
                                          (uses module-level client3 and
                                          the hardcoded groq model string;
                                          backed by ragtools6)
    civil_procedure_code_db_research_agent — Code of Civil Procedure, 1908
                                          DB agent (uses module-level client3
                                          and the hardcoded groq model string;
                                          backed by ragtools7)
    cases_db_research_agent               — Case Scenarios database agent
                                          (decided case law from Bangladesh,
                                          India, and Pakistan; uses module-level
                                          client3 and the hardcoded model string;
                                          backed by ragtools9; only included in
                                          get_available_tools when
                                          include_case_db_tool=True)
    """
    function_name = tool_call.function.name
    arguments     = json.loads(tool_call.function.arguments)

    tools_map = {
        "tavily_search_tool":                    tavily_search_tool,
        "tavily_extract_tool":                   tavily_extract_tool,
        "labour_act_db_research_agent":          labour_act_db_research_agent,
        "business_rules_db_research_agent":      business_rules_db_research_agent,
        "penal_code_db_research_agent":          penal_code_db_research_agent,
        "evidence_act_db_research_agent":        evidence_act_db_research_agent,
        "ALL_BD_acts_db_research_agent":         ALL_BD_acts_db_research_agent,
        "constitution_of_BD_db_research_agent":  constitution_of_BD_db_research_agent,
        "civil_procedure_code_db_research_agent": civil_procedure_code_db_research_agent,
        "criminal_procedure_code_db_research_agent": criminal_procedure_code_db_research_agent,
        "cases_db_research_agent":               cases_db_research_agent,
    }

    if function_name not in tools_map:
        error_msg = (
            f"Unknown tool '{function_name}'. "
            f"Registered tools: {list(tools_map.keys())}"
        )
        print(f"  [handle_tool_call] {error_msg}")
        return {"error": error_msg}

    try:
        return tools_map[function_name](**arguments)
    except Exception as e:
        error_msg = (
            f"Tool '{function_name}' raised {type(e).__name__}: {e}"
        )
        print(f"  [handle_tool_call] {error_msg}")
        return {"error": error_msg}


def create_tool_response_message(tool_call, tool_result):
    return {
        "role":         "tool",
        "tool_call_id": tool_call.id,
        "name":         tool_call.function.name,
        "content":      json.dumps(tool_result, default=str)
    }