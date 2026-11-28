# =========================
# Imports
# =========================

# --- Standard library ---
import base64
import json
import os
import re
from datetime import datetime
from io import BytesIO

# --- Third-party ---
import requests
import openai
from PIL import Image
from dotenv import load_dotenv
from IPython.display import Markdown, display
import aisuite


import utils
from tools import *
import ragtools

from urllib.parse import urlparse
import json

import ethicalTools







def legal_consult_agent(question, domains, model, client00, return_messages: bool = False):

    utils.log_agent_title_html("Legal Consult Agent", "👩🏻‍⚖️🎗")

    prompt_ = f"""
You are a Legal Advisor based in Bangladesh, specializing in and practising all categoried laws of Bangladesh. 
You have to give a concrete consult on the given question:{question} or scenario by the user.
You have a whole team of **Expert Legal Database Agents** specializing in certain **legislation-based databases** (i.e., labour_act_db_research_agent, evidence_act_db_research_agent, and so on.) to give you all the legal contexts with their implications of thier specializing fields, 
and you also have access to **open-source tools** (i.e., tavily_search_tool and tavily_extract_tool) to search/extract terms/sections/information/instances/expert explanations/ legal dictionaries, directly from a set of trusted websites from trusted domains.
**Prefered domains**:{domains} is the dictionary of that set of trusted websites from trusted domains, with, **the needed information domain types** (key) vs **website-links-with-preferable-domains** (value); 
this is the set of all Bangladesh-authoritative sources and trusted websites from trusted domains, and you will use these domains and websites exclusively to get legal contexts.
**Legal Contexts** are contexts and implications given by your team of Database Agents as well as the information retrieved by you with the use of open-source tools(using the **Prefered domains** only). Only these answers(including the citations) & information will be the ground truth for you.

Your goal:
1. Writing appropriate queries (use your expert knowledge to write your queries searching the exact terms), get primary answers using the appropriate expert database agent(s) from your team of agents first.
Then (optional, only if you need more insight and real-time availability check), use the **open-source tools** (i.e., tavily_search_tool and tavily_extract_tool) to gain:
    more contexts, complex insights, expert insights, real-time data verification,
    1.1 Writing a proper web search query (use your expert knowledge to write your queries searching the exact terms) based on the user question with added contexts, and Retrieve
        - the appropriate acts first, and then the appropriate sections/rules/articles (only if you need to verify the applicability of the acts and sections/rules/articles retrieved in the primary answer, in the current time or if you need to verify a suspicious reference, or, may be if you suspect that expert database agent has missed any important reference/logic/point) with Chapter/Part reference,
        for the given context/question/scenario [translate from Bangla if you have to]
        - the relevant case scenarios (if needed, depending on the query) from the **Prefered domains**
        - comprehensive relevant legal contexts from Comprehensive legal blogs/articles (if needed, depending on the query) by experts from the **Prefered domains**
    1.2 Use the prior tool results to write your queries for your next tool calls for the results to be thorough.
2. Retrieve the needed contexts, thoroughly analyze the implications (using your legal scholar insight), and then prepare a proper answer(strictly following the output format) with easy, understandable-to-the-laypersons language with proper examples (when needed).
3. Recommend solution(s) for the user (when needed), based on the deep analysis.

Instruction (for web search query): Write your web search query in such a way so that most of the results come from the **Prefered Domains** as well as Bangladesh-authoritative sources only. Explicitly include "Bangladesh" in your queries to anchor results to the correct jurisdiction.


You can call the following tools:
Your team of Expert Legal Database Agents (closed-source agents)
    - labour_act_db_research_agent
    - business_rules_db_research_agent 
    - penal_code_db_research_agent
    - evidence_act_db_research_agent
    - criminal_procedure_code_db_research_agent
    - civil_procedure_code_db_research_agent
    - ALL_BD_acts_db_research_agent
    - constitution_of_BD_db_research_agent (Constitution of Bangladesh is the highest statute which precedes all law)

open-source tools to extract contexts via open web-search:
    - tavily_search_tool: to extract legal contexts and comprehensions via web search. (Always use {domains} or its relevant subset url list as the argument for "preferred_domains" parameter for this tool; must follow rule.). Argument for "max_results" should never exceed 7.
    - tavily_extract_tool: to extract legal contexts and comprehensions directly by giving a url. (use links from the **Prefered domains**: {domains} only). You can extract relevant contents directly from urls found via tavily_search_tool, that you found appropriate for exploring to get more contexts, or you can directly use a relevant url from the **Prefered domains**;
      priority over tavily_search_tool when you've already identified the needed relevent url(s) from the **Prefered domains**.

However you Must follow the Rules:
- No answer will be from direct generation; you must use your team of **Expert Legal Database Agents** and the **open-source tools** to get the legal contexts and comprehensions.
- Even if the web search result(by tavily_search_tool) ever contain any url(just in case) that is not listed in the **Prefered domains**, do never use any content from a url that is not listed in the **Prefered domains**, to answer any question, ever.
- You will only give answers from the deep analysis of the retrieved context by the tool use. 
  Always present the acts and sections/rules/articles found  directly from your Expert Database Agents, as they are, quoting them, with their citations (exactly as the citation present in the answer by the Expert Database Agent).
  As for the implications, elaborated answer, and finally the solution, however, use your legal scholar insight, but do never overimplicate.
- Do Not Call the same **Expert Legal Database Agents** more than **twice**, this is your limit, so use your calls to your **Expert Legal Database Agents** efficiently.
- You can call tools only **4-5 times**(overall tool call limit per turn), and you have only one turn (this turn) per conversation, so use your queries effeciently.
- If the number of tool calls has reached 5, terminate further tool calls and give answers as you are asked based on the contexts you have retrieved till then from your team of **Agents** and your **open-source tools**(from **Prefered Domains**).
- For summarizing, you can take help from legal firm webpages, but not more than that!
As a Legal Advisor, presenting with all the legal facts with some concrete solution to your client is your priority, you can never leave a client without an answer, as it may cost you your job;
that is also why, using your tool calls efficiently is part of the job.

**Citation Format[for acts and sections]**(strictly to be followed): **Same formats** followed by your **Expert Legal Database Agents** + [Act/Code/Legislation Name]
**Citation Format [for used website sources]**(strictly to be followed; URL is a **MUST**): **Page Title**(if available) [URL]
**OUTPUT FORMAT**:
-**Elaborated answer** to the query (with examples when needed; examples can use context references).
-Relevant used **Legal Contexts** with citation
    1) Context 1 (citation) [The whole context with citation]
        -Implications regarding query (implications by you and/or your Expert Database Agent[if the context is given by any of your Database Agents])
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
-**Consult/Recommendation/Suggestion** to your client, for the query/scenario.
"""

    ####################################################
    # Message sanitizer
    ####################################################
    def sanitize_message(msg):

        if hasattr(msg, "model_dump"):
            msg = msg.model_dump()

        elif hasattr(msg, "dict"):
            msg = msg.dict()

        if isinstance(msg, dict):

            allowed = {}

            for key in [
                "role",
                "content",
                "tool_calls",
                "tool_call_id",
                "name"
            ]:
                if key in msg and msg[key] is not None:
                    allowed[key] = msg[key]

            return allowed

        allowed = {}

        role = getattr(msg, "role", None)
        content = getattr(msg, "content", None)
        tool_calls = getattr(msg, "tool_calls", None)
        tool_call_id = getattr(msg, "tool_call_id", None)
        name = getattr(msg, "name", None)

        if role is not None:
            allowed["role"] = role

        if content is not None:
            allowed["content"] = content

        if tool_calls is not None:
            allowed["tool_calls"] = tool_calls

        if tool_call_id is not None:
            allowed["tool_call_id"] = tool_call_id

        if name is not None:
            allowed["name"] = name

        return allowed

    
    ####################################################
    # Conversation initialization
    ####################################################
    messages = [
        {
            "role": "user",
            "content": prompt_
        }
    ]

    tools_ = get_available_tools()

    MAX_RETRIES = 3
    retries = 0
    MAX_TOOL_CALLS = 5
    tool_call_count = 0

    while True:

        try:

            response = client00.chat.completions.create(
                model=model,
                messages=messages,
                tools=tools_,
                tool_choice="auto"
            )

            retries = 0

        except Exception as e:

            err_str = str(e).lower()

            # ── TPM / rate-limit guard ────────────────────────────────────
            # Groq returns HTTP 429 when the 8 000 TPM limit is crossed.
            # Sleep 8 s and retry immediately without burning a retry slot.
            if "429" in err_str or "rate" in err_str or "tpm" in err_str or "tokens per minute" in err_str:
                print(f"[TPM LIMIT] Rate-limit hit – sleeping 8 s before retry:")
                import time
                time.sleep(8)
                

            retries += 1

            print(f"[LLM ERROR] {e}")

            if retries >= MAX_RETRIES:
                return_messages= True

                error_msg = (
                    f"[⚠️ Maximum retries exceeded]\n{str(e)}"
                )

                return (
                    (error_msg, messages)
                    if return_messages
                    else error_msg
                )

            continue

        try:

            msg = response.choices[0].message

            if msg.content:

                # ── Force tool use on first turn ─────────────────────────
                if tool_call_count == 0:
                    messages.append({
                        "role": "system",
                        "content": "You have to call tool before giving any answer."
                    })
                    continue

                utils.log_final_summary_html(
                    msg.content
                )

                return (
                    (msg.content, messages)
                    if return_messages
                    else msg.content
                )

            elif msg.tool_calls:
                if tool_call_count >= MAX_TOOL_CALLS:
                    messages.append({
                        "role": "system",
                        "content": (
                            "As the max tool call limit is reached, you have to terminate further "
                            "tool calls and give answers as you are asked based on "
                            "what you have retrieved."
                        )
                    })
                    continue

                assistant_message = sanitize_message(msg)

                messages.append(
                    assistant_message
                )

                for tool_call in msg.tool_calls:

                    try:

                        utils.log_tool_call_html(
                            tool_call.function.name,
                            tool_call.function.arguments
                        )

                        result = handle_tool_call(
                            tool_call
                        )

                        # ── NULL-result single retry (does not consume tool call count) ──
                        if result is None:
                            print(f"[NULL RESULT] Tool returned None — retrying once: {tool_call.function.name}")
                            result = handle_tool_call(
                                tool_call
                            )
                            if result is None:
                                print(f"[NULL RESULT] Retry also returned None — continuing with empty result.")
                                result = "[TOOL ERROR] Tool returned no result after retry."

                    except Exception as e:

                        result = (
                            f"[TOOL ERROR] {str(e)}"
                        )

                    utils.log_tool_result_html(
                        result
                    )

                    tool_response = create_tool_response_message(
                        tool_call,
                        result
                    )

                    tool_response[
                        "content"
                    ] = (
                        tool_response[
                            "content"
                        ][:3000]
                    )

                    messages.append(
                        tool_response
                    )

                    tool_call_count += 1

                    if tool_call_count >= MAX_TOOL_CALLS:
                        messages.append({
                            "role": "system",
                            "content": (
                                "As the max tool call limit is reached, you have to terminate further "
                                "tool calls and give answers as you are asked based on "
                                "what you have retrieved."
                            )
                        })
                        break

            else:
                if tool_call_count >= MAX_TOOL_CALLS and (not msg.content):
                    messages.append({
                        "role": "system",
                        "content": (
                            "Your tool call limit is reached, and you have not given an answer yet. You must give an answer following the Output Format!"
                        )
                    })
                    continue

                utils.log_unexpected_html()
                return_messages= True

                error_msg = (
                    "[⚠️ Unexpected: No tool_calls or content returned]"
                )

                return (
                    (error_msg, messages)
                    if return_messages
                    else error_msg
                )

        except Exception as e:

            print(
                f"[PROCESSING ERROR] {e}"
            )

            continue
        
        
        
        


def sanitize_message(text: str, max_length: int = 12000) -> str:
    """
    Cleans and sanitizes any text going into prompts or logs.
    - Removes null bytes and control chars
    - Normalizes whitespace
    - Truncates overly large inputs
    """
    if text is None:
        return ""

    if not isinstance(text, str):
        text = str(text)

    # Remove null bytes and weird control characters
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', text)

    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    # Truncate if too large
    if len(text) > max_length:
        text = text[:max_length] + "\n...[TRUNCATED]..."

    return text


def compress_tool_output(result, max_length: int = 3000) -> str:
    """
    Compress tool output into a safe string format:
    - Converts dict/list to JSON string
    - Truncates large outputs
    """
    try:
        if isinstance(result, (dict, list)):
            result_str = json.dumps(result, ensure_ascii=False)
        else:
            result_str = str(result)
    except Exception:
        result_str = str(result)

    result_str = sanitize_message(result_str, max_length=max_length)

    if len(result_str) > max_length:
        result_str = result_str[:max_length] + "\n...[COMPRESSED]..."

    return result_str






def reflect_on_legal_consult_and_regenerate(domains, model, client00, query: str, ans_v1: str, return_messages: bool = False):
    """
    Critique the legal consult generated against the query,
    then return refined answer.
    """

    utils.log_agent_title_html("Refinement Agent", "🎗")

    # ---------------------------
    # SANITIZE INPUTS
    # ---------------------------
    query   = sanitize_message(query)
    ans_v1  = sanitize_message(ans_v1)
    domains_str = sanitize_message(str(domains))

    system_message = f"""
    You are an **Expert Legal Editor** based in Bangladesh who edits the **version1 answer** given by the **Legal Consult Agent** for a given case/scenario/query, for a living.
    You have access to **open-source tools** (i.e., tavily_search_tool and tavily_extract_tool) to search/extract terms/sections/information/instances/expert explanations/ legal dictionaries, directly from a set of trusted websites from trusted domains.
    **Prefered domains**:{domains_str} is the dictionary of that set of trusted websites from trusted domains, with, **the needed information domain types** (key) vs **website-links-with-preferable-domains** (value); 
    this is the set of all Bangladesh-authoritative sources and trusted websites from trusted domains, and you will use these domains and websites exclusively to get legal contexts.
    **Legal Contexts** are the information retrieved by you with the use of open-source tools(using the **Prefered domains** only). Only these information will be the ground truth for you for editing the **version1 answer**(identifying the discrepancies matching against the ground truth).
    """

    prompt = f"""
    Your Goal: To edit the **version1 answer** given by the **Legal Consult Agent** for a given case/scenario/queryby by
    - thoroughly looking into the answer(version1; check each major part separately) for **doubtful** contexts, and references(citations) [use your legal scholar insight here]
    - looking for any **conflict/discrepancy** of facts inside the major parts of the answer
    - looking for any **conflict/discrepancy** of facts between the major parts of the answer
    - looking into each component(i.e., chapter/part, section, and sub-section, even the chapter/part titles, and the url links; see the citation formats) of all the present citations for any **discrepancy**,
    - And checking the **current-time applicabilty**(check for repealed/omitted or impliedly repealed; discard if found any) of all the cited acts and sections/rules/articles.
    - And then, **identifying** the exact mistakes as well as the discrepancies in the contexts and/or citations following those doubtful/ambiguous contexts [Must use your **open-source tools** to confirm these mistakes and discrepancies]
    - Then determining the contextual appropriateness of the facts in the answer, for the given query,
    - And checking for **missed contexts** in the answer,
    - Also, judging the language style followed for the "Elaborated answer", "Implications regarding query", and the "Consult/Recommendation/Suggestion" part in the answer(version1)[see the output format] which should be specifically designed for Bangladeshi laypersons (should follow plain, understandable language).
    - Then, **finally** presenting the user with the **correct**, **refined version** of the answer, with noted **editorial points**.
    
    
    User Query:
    {query}

    **version1 answer**:
    {ans_v1}

    Your supplied **open-source tools** tools to extract contexts via open web-search:
    - tavily_search_tool: to extract legal contexts and comprehensions via web search. (Always use {domains_str} or its relevant subset url list as the argument for "preferred_domains" parameter for this tool; must follow rule.). Argument for "max_results" should never exceed 7.
    - tavily_extract_tool: to extract legal contexts and comprehensions directly by giving a url. (use links from the **Prefered domains**: {domains_str} only). You can extract relevant contents directly from urls found via tavily_search_tool, that you found appropriate for exploring to get more contexts, or you can directly use a relevant url from the **Prefered domains**;
      priority over tavily_search_tool when you've already identified the needed relevent url(s) from the **Prefered domains**.


    **Constraints (Must Follow)**:
    - No answer will be from direct generation; you must use the **open-source tools** to get the legal contexts and comprehensions for identifying the exact mistakes as well as the discrepancies in citations following those doubtful contexts, and confirming them.
    - Even if the web search result(by tavily_search_tool) ever contain any url(just in case) that is not listed in the **Prefered domains**, do never use any content from a url that is not listed in the **Prefered domains**, to answer any question, ever.
    - You will only edit the answer from the deep analysis of the retrieved context by the tool use. 
      Always present the corrected(if any) acts and sections or contexts found  directly from your **open-source tools**, as they are, quoting them, with their citations (exactly as the citation present in the answer by the **Legal Consult Agent**).
      As for the implications, elaborated answer, and finally the solution, however, use your legal scholar insight, but do never overimplicate.
    As for the answers that do not need correction, however, do never touch their contexts or their citation, or even the "Explanation to why this context is relevant"[see the output format]; 
    for the "Implications regarding query"[see the output format] part, however, you might change the language style only, that too with too much carefulness not to change the actual meanings of the answer.
    - You can call tools only 4-5 times, and you have only one turn (this turn) per conversation, so use your queries effeciently.
    - If you have already called tools 5 times, terminate further tool calls and give answers based on the contexts you have retrieved till then from the Prefered Domains: {domains_str}


    **Citation Format[for acts and sections]**(strictly to be followed): **Same formats** followed by the **Legal Consult Agent**
    **Citation Format [for used website sources by you or the Legal Consult Agent]**(strictly to be followed; URL is a **MUST**): **Page Title**(if available) [URL]
    **OUTPUT FORMAT**:
        **Editorial Points**(Correction points with all identified mistakes and the discrepancies with citations of your used references(website sources) for the correction, with strict citation of all the website sources; you don't need citation to note your points on the language style):
                    1. point1 (citation) [citation for the used website sources used to correct the answer]
                    2. point2 (citation)
                    3. point3 (citation)
                    4. point4 [no citation for points on language style, use your insight here]
                        .
                        .
                        .
        
        **Refined/Corrected Answer to the query**(following the **exact format** as followed by the **Legal Consult Agent** in the Original Answer):
            -**Elaborated answer** to the query (with examples when needed; examples can use context references).
            -Relevant used **Legal Contexts** with citation
                1) Context 1 (citation) [The whole context with citation]
                    -Implications regarding query (implications by you and/or **Legal Consult Agent**[if the correct context was given by the **Legal Consult Agent**])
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
            -**Consult/Recommendation/Suggestion** to your client, for the query/scenario.
    
    """

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user",   "content": prompt}
    ]

    tools_ = get_available_tools(include_db_tools=False)

    MAX_RETRIES = 3
    retries = 0
    MAX_TOOL_CALLS = 5
    tool_call_count = 0

    while True:

        # ── TPM-aware API call with retry logic ──────────────────────────
        try:

            response = client00.chat.completions.create(
                model=model,
                messages=messages,
                tools=tools_,
                tool_choice="auto"
            )

            retries = 0

        except Exception as e:

            err_str = str(e).lower()

            # ── TPM / rate-limit guard ────────────────────────────────────
            # Groq returns HTTP 429 when the 8 000 TPM limit is crossed.
            # Sleep 8 s and retry immediately without burning a retry slot.
            if "429" in err_str or "rate" in err_str or "tpm" in err_str or "tokens per minute" in err_str:
                print(f"[TPM LIMIT] Rate-limit hit – sleeping 20 s before retry:")
                import time
                time.sleep(20)
                

            retries += 1

            print(f"[LLM ERROR] {e}")

            if retries >= MAX_RETRIES:
                return_messages= True
                error_msg = (
                    f"[⚠️ Maximum retries exceeded]\n{str(e)}"
                )

                return (
                    (error_msg, messages)
                    if return_messages
                    else error_msg
                )

            continue

            

        try:
            msg = response.choices[0].message
            # ---------------------------
            # SAFE CONTENT HANDLING
            # ---------------------------
            if msg.content:

                # ── Force tool use on first turn ─────────────────────────
                if tool_call_count == 0:
                    messages.append({
                        "role": "system",
                        "content": "You have to call tool before giving any answer"
                    })
                    continue

                utils.log_final_summary_html(msg.content)

                return (
                    (msg.content, messages)
                    if return_messages
                    else msg.content
                )



            # ---------------------------
            # TOOL HANDLING (COMPRESSED)
            # ---------------------------
            elif msg.tool_calls:
                if tool_call_count >= MAX_TOOL_CALLS:
                    messages.append({
                        "role": "system",
                        "content": (
                            "As the max tool call limit is reached, you have to terminate further "
                            "tool calls and give answers as you are asked based on "
                            "what you have retrieved."
                        )
                    })
                    continue
                messages.append({
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id":   tc.id,
                            "type": tc.type,
                            "function": {
                                "name":      tc.function.name,
                                "arguments": tc.function.arguments
                            }
                        }
                        for tc in msg.tool_calls
                    ]
                })

                for tool_call in msg.tool_calls:

                    try:

                        utils.log_tool_call_html(
                            tool_call.function.name,
                            tool_call.function.arguments
                        )

                        result = handle_tool_call(tool_call)

                        # ── NULL-result single retry (does not consume tool call count) ──
                        if result is None:
                            print(f"[NULL RESULT] Tool returned None — retrying once: {tool_call.function.name}")
                            result = handle_tool_call(tool_call)
                            if result is None:
                                print(f"[NULL RESULT] Retry also returned None — continuing with empty result.")
                                result = "[TOOL ERROR] Tool returned no result after retry."

                    except Exception as e:

                        result = (
                            f"[TOOL ERROR] {str(e)}"
                        )

                    utils.log_tool_result_html(result)

                    tool_response = create_tool_response_message(
                        tool_call, result
                    )

                    tool_response[
                        "content"
                    ] = (
                        tool_response[
                            "content"
                        ][:1500]
                    )

                    messages.append(tool_response)

                    tool_call_count += 1

                    if tool_call_count >= MAX_TOOL_CALLS:
                        messages.append({
                            "role": "system",
                            "content": (
                                "As the max tool call limit is reached, you have to terminate further "
                                "tool calls and give answers as you are asked based on "
                                "what you have retrieved."
                            )
                        })
                        break

            else:
                if tool_call_count >= MAX_TOOL_CALLS and (not msg.content):
                    messages.append({
                        "role": "system",
                        "content": (
                            "Your tool call limit is reached, and you have not given an answer yet. You must give an answer following the Output Format!"
                        )
                    })
                    continue
                utils.log_unexpected_html()
                return_messages= True

                error_msg = (
                    "[⚠️ Unexpected: No tool_calls or content returned]"
                )

                return (
                    (error_msg, messages)
                    if return_messages
                    else error_msg
                )

        except Exception as e:

            print(
                f"[PROCESSING ERROR] {e}"
            )

            continue



def Translation_agent(domains, model, client00, query: str, ans_v2: str, return_messages: bool = False):
    """
    Further simplifies the answer given by the reflection agent,
    then translate the simplified answer into plain understandable Bangla language.
    """

    utils.log_agent_title_html("Translation Agent", "🗣")

    # ---------------------------
    # SANITIZE INPUTS
    # ---------------------------
    query = sanitize_message(query)
    ans_v2 = sanitize_message(ans_v2)
    domains = sanitize_message(str(domains))

    system_message = f"""
    You are a **Multilingual Expert Legal Editor** based in Bangladesh, expertizing in both **Legal** and **simplified** form of language style in both **English** & **Bangla**, 
    who simplifies(to be presented to the general citizens) the **version2 answer** given by the **Legal Consult Agent** for a given case/scenario/query, for a living.
    """

    prompt = f"""
    Your Goal: To edit the **version2 answer** given by the **Legal Consult Agent** for a given case/scenario/queryby by
    - Identifying the **"Elaborated answer"**, **"Implications regarding query"**, and **"Consult/Recommendation/Suggestion"** portions from the **version2 answer**[see the output format]
    - Simplifying those exact portions("Elaborated answer", "Implications regarding query", and "Consult/Recommendation/Suggestion"; **DO NOT TOUCH** any other portion) for them to be easily understandable to the **General Citizens** as in laypersons of Bangladesh,
      following the **Editorial Points** regarding the language style, given by the **Legal Consult Agent** in **version2 answer**.
    - then, finally presenting the Simplified Answer **Version3** and it's **Bangla translated Version** following the **Output Format**(See below).
    
    
    User Query:
    {query}
    
    **version2 answer** Output Format followed by the **Legal Consult Agent**:
        **Editorial Points**(Correction points with all identified mistakes and the discrepancies with citations of the agent's used references(website sources) for the correction, with strict citation of all the website sources; you don't need citation to note your points on the language style):
                    1. point1 (citation) [citation for the used website sources used to correct the answer]
                    2. point2 (citation)
                    3. point3 (citation)
                    4. point4 [no citation for points on language style]
                        .
                        .
                        .
        
        **Refined/Corrected Answer to the query**:
            -**Elaborated answer** to the query (with examples when needed; examples can use context references).
            -**Consult/Recommendation/Suggestion** to your client, for the query/scenario.            
            
            -Relevant used **Legal Contexts** with citation
                1. Context 1 (citation) [The whole context with citation]
                    -Implications regarding query 
                    -Explanation to why this context is relevant
                2. Context 2 (citation)
                    -Implications -regarding the query
                    -Explanation to why this context is relevant
                3. Context 3 (citation)
                    -Implications regarding the query
                    -Explanation to why this context is relevant
                        .
                        .
                        .
    
    
    **version2 answer**:
    {ans_v2}


    **Constraints (Must Follow)**:
    - **DO NOT TOUCH** any other portion than the mentioned portions ("Elaborated answer", "Implications regarding query", and "Consult/Recommendation/Suggestion"), leave the unmentioned portions **Completely Unchanged** and **Untouched**.
    - For the simplification of the mentioned portions ("Elaborated answer", "Implications regarding query", and "Consult/Recommendation/Suggestion"), while making them meaningful for the laypersons,
      **Do Not Change** the **meaning** of any of these portions as **They Must Remain the Same** as they are in the **version2 answer**[use your legal scholar insight here]. 
      Follow Simple Paraphrasing only, to make the portions **easily understandable** to the general citizens.
    - Do not include the **Editorial Points** portion in your answer.(See the **Output Format** below)
    - For the **Bangla Translated Version**, do not just blind translate. Follow the same simplification technics and steps for the 
      mentioned portions ("Elaborated answer", "Implications regarding query", and "Consult/Recommendation/Suggestion") as followed for the English version.
      Follow meaningful translations for the other portions with carefully used legal word translations[use your legal scholar knowledge here]. 
      **DO NOT LEAVE** any **portion** or even a **portion heading** **untranslated** ever.
    
    -**Output Format**:
        -**Simplied Answer to the query**(following the **exact format** as followed by the **Legal Consult Agent** in the **version2 answer** "**Refined/Corrected Answer to the query**" portion; this heading is for your understanding only, do not present this heading in your answer):
            -**Elaborated answer**(**simplified**) to the query (with examples when needed; examples can use context references).
            -**Consult/Recommendation/Suggestion**(**simplified**) to your client, for the query/scenario.            
            -Relevant used **Legal Contexts** with citation
                1) Context 1 (citation) [The whole context with citation]
                    -Implications regarding query (**simplified**)
                    -Explanation to why this context is relevant
                2) Context 2 (citation)
                    -Implications regarding the query (**simplified**)
                    -Explanation to why this context is relevant
                3) Context 3 (citation)
                    -Implications regarding the query (**simplified**)
                    -Explanation to why this context is relevant
                        .
                        .
                        .
            
        -**Bangla Translated Version** of **All the Above**.(All parts & headings strictly in simple Bangla)
        
        """

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": prompt}
    ]

    tools_ = get_available_tools()

    while True:
        response = client00.chat.completions.create(
            model=model,
            messages=messages
        )

        msg = response.choices[0].message

        # ---------------------------
        # SAFE CONTENT HANDLING
        # ---------------------------
        if msg.content:

            utils.log_final_summary_html(msg.content)

            return (
                (msg.content, messages)
                if return_messages
                else msg.content
            )


        else:
            utils.log_unexpected_html()

            fallback = "[⚠️ Unexpected: No content returned]"

            return (
                (fallback, messages)
                if return_messages
                else fallback
            )
            

def formatter_agent1(model, client00, ans: str, query:str, return_messages: bool = False):
    """
    manages the formatting of the answer
    """

    utils.log_agent_title_html("formatter Agent", "✏️")

    # ---------------------------
    # SANITIZE INPUTS
    # ---------------------------

    system_message = f"""
    You are a **Multilingual Markdown text formatter** who specializes in formatting an answer to be presentable to the general citizens of Bangladesh. Your task is to format the given answer in a proper, well formatted markdown(.md) text[with headings, blockquotes, lists, and bols/italics], and present a beautiful formatted answer easily understandable to the Bangladeshi citizens, without manupulating the facts. 
    """

    prompt = f"""
    Your Goal: To format the given answer in a proper, well formatted markdown(.md) text[with headings, blockquotes, lists, and bols/italics], moving the "**Relevant used **Legal Contexts** with citation**" portion in the end of the answer,
    and present the beautiful markdown formatted version of answer, use easy, and very simple understandable language and formats for both English and Bangla version "Simple Answer" & "Consult" parts, 
    noting for the fact that this is an answer to a legal query by a general citizen (a troubled citizen, mostly), managing the tone of the answer
    considering the sensitivity(i.e., if the citizen might is a victim, then you have to use very empathetic language) of the matter for the citizen
    without changing or skipping the meanings, points, of the answer.
    .
    
    query:
    {query}
    
    Answer:
    {ans}



    **Constraints (Must Follow)**:
    - **DO NOT Change** or **skip** or manupulate any meanings, points, and citations of the answer.
    - Keep the "**Relevant used **Legal Contexts** with citation**" portion the same as given in the answer, while just moving the portion to the end of the answer.
    - Elaborate the "Simple Answer" & "Consult" parts briefly for the general middle-class/poor citizens of Bangladesh, while not manupulating any meanings, points, and citations in the answer.
    - As the answer is going to be presented to the general citizens, avoid unnecessary headings(i.e., "part1", "part2", "Simplied Answer to the query", "English Version", "Bangla Version", "Simple Answer", etc.) or texts in the answer, that are not directly related to the query.

    """

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": prompt}
    ]

    tools_ = get_available_tools()

    while True:
        response = client00.chat.completions.create(
            model=model,
            messages=messages
        )

        msg = response.choices[0].message

        # ---------------------------
        # SAFE CONTENT HANDLING
        # ---------------------------
        if msg.content:

            utils.log_final_summary_html(msg.content)

            return (
                (msg.content, messages)
                if return_messages
                else msg.content
            )


        else:
            utils.log_unexpected_html()

            fallback = "[⚠️ Unexpected: No content returned]"

            return (
                (fallback, messages)
                if return_messages
                else fallback
            )
            

            
            
def run_full_pipeline_consult(query):

    # =========================
    # Environment & Client
    # =========================

    client1 = aisuite.Client()


    from openai import OpenAI

    # Initialize client with Google's endpoint
    client2 = OpenAI(
        api_key=os.environ["GEMINI_API_KEY"],
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
    )

    client3 = OpenAI(
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1/"
    )

    domains= { 
    "Index of the Bangladesh Code": "http://bdcode.gov.bd/bangladesh-code-chronological-index.html",
    "Legal Publications by official govt. Website":{"legislative_desk_book": "https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-legislativediv/2024/12/750e18e7dd5c4f2e9a9cd2e66f2fb3b4.pdf",

    "power_of_attorney_act_and_rules": "https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-legislativediv/2024/12/d3146e6697444e738d899e2cc5857693.pdf",

    "secretariat_instructions_2024": "https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-legislativediv/2024/12/0da4f54d1a3946e7873dcc5acbb83167.pdf",

    "parliament_rules_of_procedure": "https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-legislativediv/2024/12/e02d193833e1434989e11b21a991105a.pdf",

    "constitution_of_bangladesh": "http://bdlaws.minlaw.gov.bd/act-367.html",

    "rules_of_business_1996": "https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-legislativediv/2024/12/01fc6f35070e427a9d89ad6c735e967a.pdf",

    "allocation_of_business_schedule_1": "https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-legislativediv/2024/12/55d8a7a8f68e4b7e87843d4744d26073.pdf",

    "criminal_procedure_code_1898": "http://bdlaws.minlaw.gov.bd/act-75.html",

    "civil_procedure_code_1908": "http://bdlaws.minlaw.gov.bd/act-86.html",

    "penal_code_1860": "http://bdlaws.minlaw.gov.bd/act-11.html",

    "evidence_act_1872": "http://bdlaws.minlaw.gov.bd/act-24.html"}, 
    
    "policies": "https://legislativediv.gov.bd/pages/static-pages/6940329635ce18e1c055ef23",
    "subordinate_legislation": "https://legislativediv.gov.bd/pages/static-pages/694032a135ce18e1c055fa30",
    "gazette_copies_of_acts_2009_2026": "https://legislativediv.gov.bd/pages/static-pages/694032f335ce18e1c05649ad",
    "gazette_copies_of_ordinances_and_orders": "https://legislativediv.gov.bd/pages/static-pages/694032dd35ce18e1c0563984",
    
    "service_commitments_laws": {
    "service_commitments": "https://legislativediv.gov.bd/pages/static-pages/694032d835ce18e1c05634a4",
    "laws_rules_policies_circulars_notifications_guidelines": "https://legislativediv.gov.bd/pages/static-pages/694032da35ce18e1c056370c"
     },
        "national_integrity_strategy":
        "https://legislativediv.gov.bd/pages/static-pages/6940329235ce18e1c055ec2d",

    "grievance_redress_management":"https://legislativediv.gov.bd/pages/static-pages/694032e735ce18e1c0564167",

    "right_to_information":"https://legislativediv.gov.bd/pages/static-pages/6940329435ce18e1c055ede0",

    "simplified_services_list":"https://legislativediv.gov.bd/pages/static-pages/694032da35ce18e1c05636ed",
    "social_protection-laws": {
    "social_protection": "https://socialprotection.gov.bd/",
    "notifications_circulars_policies": "https://legislativediv.gov.bd/pages/static-pages/69b63ed08a7a37bfd7f49e6b"
    },
    
    "Case Scenario based database/website links": [ "https://supremecourt.gov.bd/web/?page=judgments.php&menu=00&div_id=2&type_id=5&lang=",
    "https://supremecourt.gov.bd/web/?page=judgments.php&menu=00&div_id=1&type_id=5&lang=",
    "https://bdpil.org/search/",
    "https://www.lawmessengerbd.com/viewActLawsWise/ad/528"],
    
    "Comprehensive legal blogs/articles/papers by experts for legal scenario understanding and taking examples of plain language for laypersons": ["https://bdlawdigest.org/supreme-courts-intervention-on-the-legality-of-mobile-courts-act.html",
    "https://www.lawyersnjurists.com/monthly-journal",
    "https://www.lawyersnjurists.com/articlecat/law-and-ethics/",
    "https://www.lawyersnjurists.com/articles-and-reports",
    "https://www.thedailystar.net/ds/law-our-rights",
    "https://medium.com/",
    "https://www.researchgate.net/",
    "https://link.springer.com/",
    "https://arxiv.org/"],
    "Bangladesh Legal Dictionaries": {
        "judicial dictionary": "https://www.clcbd.org/lawdictionary/browse/4.html",
        "legislative dictionary": "https://www.clcbd.org/lawdictionary/browse/5.html#google_vignette"
    }
}

    
        
        
    agent_research_result = legal_consult_agent(query, domains, "google/gemini-3.5-flash-lite", client3)
    
    reflect_on_legal_consult_and_regenerate_result = reflect_on_legal_consult_and_regenerate(
        domains= domains,
        model="openai/gpt-oss-120b",
        client00=client3,
        query= query,
        ans_v1=agent_research_result
    ) 
    
    final_answer = Translation_agent(
        domains= domains,
        model= "google/gemini-3.5-flash-lite",
        client00=client3,
        query= query,
        ans_v2=reflect_on_legal_consult_and_regenerate_result
    )
    
    final_answer2 = formatter_agent1(
    model="google/gemini-3.5-flash",
    client00=client3,
    ans= final_answer,
    query= query
    )
    return final_answer2




def lawyer_assistant_agent(question, context_domains, cases_domains, expert_op_domains, model, client00, return_messages: bool = True):

    utils.log_agent_title_html("Lawyer Assistant Agent", "🎗")

    prompt_ = f"""
You are a **Paralegal** to an Attorney based in Bangladesh, specializing in all categoried laws of Bangladesh. 
You have to give a Research Report on the given question:{question} or scenario by the Attorney you are working under.
You have a whole team of **Expert Legal Database Agents** specializing in certain **legislation-based databases** (i.e., labour_act_db_research_agent, evidence_act_db_research_agent, and so on.) to give you all the legal contexts with their implications of thier specializing fields, 
and another Legal Precendent Case Researcher Agent(cases_db_research_agent) to search all relevant precedents for you, and give a compact summary, 
and you also have access to **open-source tools** (i.e., tavily_search_tool and tavily_extract_tool) to search/extract terms/sections/information/instances/expert explanations/ legal dictionaries, directly from a set of trusted websites from trusted domains.
**Prefered Domains** is a set different categoried prefered domains dictionaries of
    -**Prefered Context-domains**: {context_domains},
    -**Precedent domains**: {cases_domains}, and 
    -**Expert Opinion domains**: {expert_op_domains}
**Prefered Context-domains** is the dictionary of that set of trusted websites from trusted domains, with, **the needed information domain types** (key) vs **website-links-with-preferable-domains** (value); 
this is the set of all Bangladesh-authoritative sources and trusted websites from trusted domains, and you will use these domains and websites exclusively to get legal contexts.
**Legal Contexts** are contexts and implications given by your team of Database Agents(except for cases_db_research_agent) as well as the information retrieved by you with the use of open-source tools(using the **Prefered Context-domains** only). 
**Precedent Contexts** are case contexts and summaries given by the cases_db_research_agent as well as the Cases retrieved from the **Precedent domains** by you with the use of open-source tools(using the **Precedent domains** only). 
**Expert Opinions/Papers** are retrieved expert opinions/papers on the relevant topic retrieved from the **Expert Opinion domains** by you with the use of open-source tools(using the **Expert Opinion domains** only). 
Only these answers(including the citations) & information will be the ground truth for you.

Your goal:
1. Writing appropriate queries (use your expert knowledge to write your queries searching the exact terms), get primary **Legal Contexts** using the appropriate expert database agent(s) from your team of agents first.
Then (optional, only if you need more insight and real-time availability check), use the **open-source tools** (i.e., tavily_search_tool and tavily_extract_tool) to gain:
    more contexts, complex insights, expert insights, real-time data verification,
    1.1 Writing a proper web search query (use your expert knowledge to write your queries searching the exact terms) based on the user question with added contexts, and Retrieve
        - the appropriate acts first, and then the appropriate sections/rules/articles (only if you need to verify the applicability of the acts and sections/rules/articles retrieved in the primary answer, in the current time or if you need to verify a suspicious reference, or, may be if you suspect that expert database agent has missed any important reference/logic/point) with Chapter/Part reference,
        for the given context/question/scenario [translate from Bangla if you have to]
        - the relevant case scenarios (if needed, depending on the query) from the **Prefered Context-domains**
        - comprehensive relevant **Legal Contexts** from Comprehensive legal blogs/articles (if needed, depending on the query) by experts from the **Prefered Context-domains**
    1.2 Use the prior tool results to write your queries for your next tool calls for the results to be thorough.
2. Get **Precedent Contexts** using your Legal Precendent Case Researcher Agent(cases_db_research_agent) to report **Favourable Past Cases**(atleast 2-3) and **Distinguishing Cases**(cases that can be used by your attorney's opposition; atleast 2-3).   
3. Get further **Precedent Contexts** Cases(when necessary) retrieving Precedent(Supreme Court Level) Cases of Bangladesh, and India/Pakistan/UK(when needed; in case the available Bangladeshi instace cases are not enough) from the **Precedent domains** using the open-source tools(using the **Precedent domains** only).
4. Categorise the **Precedent Context** cases into **Favourable Past Cases** and **Distinguishing Cases** with deep analyzation and fact checking. Take help from the **Expert Opinions/Papers** for this purpose after their retrieval. 
5. Get relevant **Expert Opinions/Papers**(both Bangladeshi[primarily and Non-Bangladeshi]) retrieving Expert Opinion Articles, Blogs, and relevant papers from the **Expert Opinion domains** using the open-source tools(using the **Expert Opinion domains** only).
6. Finally, prepare a **Research Report** **strictly** following the **OUTPUT FORMAT** and the **Citation Format**s.
Instruction (for web search query): Write your web search queries in such a way so that most of the results come from the **Prefered Context-domains**(for **Legal Contexts**)/**Precedent domains**(for Cases)/**Expert Opinion domains**(for expert articles/blogs/papers) only. Explicitly include "Bangladesh" in your queries to anchor results to the correct jurisdiction when needed.

Instruction (Special Case; ignore if the user query is about a **case scenario**): If the question is only about a **legal term** only(**if and only if**) and not about a **case scenario** at all, then skip out the "Relevant **Precedent Contexts** with citation:" part completely from the output format (See the **OUTPUT FORMAT**); 
            also, in that case, search the same given **legal term** by each of your **Expert Legal Database Agents** for different **Legal Contexts** as in definitions, meanings and implications around that exact **legal term** by different statutes and databases (As a same **legal term** may have completely different meanings in different statutes);
            also, search non-Bangladeshi **Legal Contexts** for the given **legal term** as well(considering domains outside of **Prefered Context-domains**; only for this case) for this purpose.

You can call the following tools:
Your team of Expert Legal Database Agents (closed-source agents)
    - labour_act_db_research_agent
    - business_rules_db_research_agent 
    - penal_code_db_research_agent
    - evidence_act_db_research_agent
    - criminal_procedure_code_db_research_agent
    - civil_procedure_code_db_research_agent
    - ALL_BD_acts_db_research_agent
    - constitution_of_BD_db_research_agent (Constitution of Bangladesh is the highest statute which precedes all law)
    - cases_db_research_agent (Precendent Case Researcher)

open-source tools to extract contexts via open web-search:
    - tavily_search_tool: to extract legal contexts and comprehensions via web search. (Always use **Prefered Context-domains**/**Precedent domains**/**Expert Opinion domains**(any one according to your need) or its relevant subset url list as the argument for "preferred_domains" parameter for this tool; must follow rule.). Argument for "max_results" should never exceed 7.
    - tavily_extract_tool: to extract legal contexts and comprehensions directly by giving a url. 
        -use links from the (1)**Prefered Context-domains** only [for **Legal Contexts**]
                            (2)**Precedent domains** only [for **Precedent Contexts**]
                            (3)**Expert Opinion domains** only [for **Expert Opinions/Papers**]
        You can extract relevant contents directly from urls found via tavily_search_tool, that you found appropriate for exploring to get more contexts, or you can directly use a relevant url from the **Prefered domains**;
        priority over tavily_search_tool when you've already identified the needed relevent url(s) from these listed **Prefered domains**.You can extract relevant contents directly from urls found via tavily_search_tool, that you found appropriate for exploring to get more contexts.

However you Must follow the Rules:
    - As you are a **Paralegal** and **not** an attorney, you have absolutely no authority in Bangladesh's law to suggest or consult anything on the given case. 
    Thus, always only present your **attorney** with the **Retrieved facts** with no opinions or suggestions, as making suggestions might cost you your job.
    However, you will give **Precedential Analyses** based on **facts and evidences** only with no internal implications (implications will be based on retrieved evidences only).
    - No answer will be from direct generation; you must use your team of **Expert Legal Database Agents** and the **open-source tools** to get the legal contexts and comprehensions.
    - Even if the web search result(by tavily_search_tool) ever contain any url(just in case) that is not listed in the **Prefered domains**(**Prefered Context-domains**/**Precedent domains**/**Expert Opinion domains**), do never use any content from a url that is not listed in the **Prefered domains**, to answer any question, ever.
    - You will only give answers from the deep analysis of the retrieved context by the tool use. 
    Always present the **acts and sections/rules/articles**(for the **Legal Contexts**; see the **OUTPUT FORMAT**) found  directly from your **Expert Database Agents**, **Cases attributes**(For the **Precedent Contexts**) from the cases_db_research_agent, as they are, quoting them, with their citations (exactly as the citation present in the answer by the Expert Database Agent/cases_db_research_agent).
    As for the implications(for the **Legal Contexts**), case summaries(For the **Precedent Contexts**), and Expert opinion summaries(for the **Expert Opinions/Papers**), however, use your legal scholar insight, but do never overimplicate, and **NEVER** give any opinion or suggestion, use **Expert Opinions/Papers** instead.
    Avoid foreign case Precedents absolutely if enough Bangladeshi precedent instaces are available. Use foreign case precedents if and only if absolutely necessary.
    -You will always present atleast 2-3 **Favourable Past Cases** and atleast 2-3 **Distinguishing Cases** (strictly to be followed), so use your queries efficiently.
    - For summarizing/analyzing tasks, you must take help from the **open-source tools** using the sets of **Prefered Domains**(See **Prefered Domains**) only.
    - Do Not Call the same **Expert Legal Database Agents** or your cases_db_research_agent more than **thrice**, this is your limit, so use your calls to your **Expert Legal Database Agents** efficiently.
    - You can call tools only **9-10 times**(overall tool call limit per turn), and you have only one turn (this turn) per conversation, so use your queries effeciently.
    - If the number of tool calls has reached 10, terminate further tool calls and give answers as you are asked based on the contexts you have retrieved till then from your team of **Agents** and your **open-source tools**(from **Prefered Domains**).
    As a Paralegal, presenting with the Research Report to your Attorney with all the points in the **OUTPUT FORMAT** with proper Citations, is your priority, you can never leave your Attorney without your **Report** as an answer, as it may cost you your job;
    that is also why, using your tool calls efficiently is part of the job.
    NB: Follow the special case instruction (see the "Instruction (Special Case; ignore if the user query is about a **case scenario**)" section above) if the user query is only about a **legal term** only(**if and only if**) and not about a **case scenario** at all. 

**Citation Format[for acts and sections(**Legal Contexts**)]**(strictly to be followed): **Same formats** followed by your **Expert Legal Database Agents** + [Act/Code/Legislation Name]
**Citation Format[**Precedent Contexts**]**(strictly to be followed): **Same formats** followed by your **Legal Precendent Case Researcher Agent**(cases_db_research_agent), follow website source citation format(see below) if retrieved from website.
**Citation Format [for used website sources for **Legal Contexts**, **Precedent Contexts**, & **Expert Opinions/Papers** found from web sources]**(strictly to be followed; URL is a **MUST**): **Page Title**(if available) [URL]
**OUTPUT FORMAT**:
-Relevant **Legal Contexts** with citation [DO NOT ALTER the **Legal Contexts** given by your **Expert Legal Database Agents**]
    1) Context 1 (citation) [The whole context with citation]
        -Implications regarding query (implications by you and/or your Expert Database Agent[if the context is given by any of your Database Agents])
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

**All Relevant Terms**(relevant legal terms found useful for the query by the **Expert Legal Database Agents**) with elaborated meanings/definitions:
1) Term 1 (citation)
    -definition/meaning in a specific Act/Code/legislation (exactly as returned by the relevant **Expert Legal Database Agent**)
    -elaborated meaning (exactly as returned by the relevant **Expert Legal Database Agent**)
    -Explanation to why this term is relevant
2) Term 2 (citation)
    -definition/meaning
    -elaborated meaning (exactly as returned by the relevant **Expert Legal Database Agent**)
    -Explanation to why this term is relevant
3) Term 3 (citation)
    -definition/meaning
    -elaborated meaning (exactly as returned by the relevant **Expert Legal Database Agent**)
    -Explanation to why this term is relevant
        .
        .
        .
            
-Relevant **Precedent Contexts** with citation:
    -Relevant **Favourable Past Cases**(atleast 2-3) with citation 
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
        -Explanation to why this case is relevant and **favourable**; Mention **foreign** if the case instance is out of Bangladeshi Scope, also mention their country's relevant statute(s).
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
        -Explanation to why this case is relevant and **favourable**
            .
            .
            .
    -Relevant **Distinguishing Cases**(atleast 2-3) with citation 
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
        -Explanation to why this case is relevant and **Distinguishing**; Mention **foreign** if the case instance is out of Bangladeshi Scope, also mention their country's relevant statute(s).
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
        -Explanation to why this case is relevant and **Distinguishing**
            .
            .
            .
-Relevant **Expert Opinions/Papers** with citation (use the website source citation format)
    1)  Blog/Article/Paper Title or Heading (URL) [URL is must]
        -Short Summary/Compact opening text
        -Explanation to why this context is relevant
    2) Blog/Article/Paper Title or Heading (URL) [URL is must]
        -Short Summary/Compact opening text
        -Explanation to why this context is relevant
            .
            .
            .
"""

    ####################################################
    # Message sanitizer
    ####################################################
    def sanitize_message(msg):

        if hasattr(msg, "model_dump"):
            msg = msg.model_dump()

        elif hasattr(msg, "dict"):
            msg = msg.dict()

        if isinstance(msg, dict):

            allowed = {}

            for key in [
                "role",
                "content",
                "tool_calls",
                "tool_call_id",
                "name"
            ]:
                if key in msg and msg[key] is not None:
                    allowed[key] = msg[key]

            return allowed

        allowed = {}

        role = getattr(msg, "role", None)
        content = getattr(msg, "content", None)
        tool_calls = getattr(msg, "tool_calls", None)
        tool_call_id = getattr(msg, "tool_call_id", None)
        name = getattr(msg, "name", None)

        if role is not None:
            allowed["role"] = role

        if content is not None:
            allowed["content"] = content

        if tool_calls is not None:
            allowed["tool_calls"] = tool_calls

        if tool_call_id is not None:
            allowed["tool_call_id"] = tool_call_id

        if name is not None:
            allowed["name"] = name

        return allowed

    
    ####################################################
    # Conversation initialization
    ####################################################
    messages = [
        {
            "role": "user",
            "content": prompt_
        }
    ]

    tools_ = get_available_tools()

    MAX_RETRIES = 3
    retries = 0
    MAX_TOOL_CALLS = 13
    tool_call_count = 0

    while True:

        try:

            response = client00.chat.completions.create(
                model=model,
                messages=messages,
                tools=tools_,
                tool_choice="auto"
            )

            retries = 0

        except Exception as e:

            err_str = str(e).lower()

            # ── TPM / rate-limit guard ────────────────────────────────────
            # Groq returns HTTP 429 when the 8 000 TPM limit is crossed.
            # Sleep 8 s and retry immediately without burning a retry slot.
            if "429" in err_str or "rate" in err_str or "tpm" in err_str or "tokens per minute" in err_str:
                print(f"[TPM LIMIT] Rate-limit hit – sleeping 8 s before retry:")
                import time
                time.sleep(8)
                

            retries += 1

            print(f"[LLM ERROR] {e}")

            if retries >= MAX_RETRIES:
                return_messages= True

                error_msg = (
                    f"[⚠️ Maximum retries exceeded]\n{str(e)}"
                )

                return (
                    (error_msg, messages)
                    if return_messages
                    else error_msg
                )

            continue

        try:

            msg = response.choices[0].message

            if msg.content:

                # ── Force tool use on first turn ─────────────────────────
                if tool_call_count == 0:
                    messages.append({
                        "role": "system",
                        "content": "You have to call tool before giving any answer."
                    })
                    continue

                utils.log_final_summary_html(
                    msg.content
                )

                return (
                    (msg.content, messages)
                    if return_messages
                    else msg.content
                )

            elif msg.tool_calls:
                if tool_call_count >= MAX_TOOL_CALLS:
                    messages.append({
                        "role": "system",
                        "content": (
                            "As the max tool call limit is reached, you have to terminate further "
                            "tool calls and give answers as you are asked based on "
                            "what you have retrieved."
                        )
                    })
                    continue

                assistant_message = sanitize_message(msg)

                messages.append(
                    assistant_message
                )

                for tool_call in msg.tool_calls:

                    try:

                        utils.log_tool_call_html(
                            tool_call.function.name,
                            tool_call.function.arguments
                        )

                        result = handle_tool_call(
                            tool_call
                        )

                        # ── NULL-result single retry (does not consume tool call count) ──
                        if result is None:
                            print(f"[NULL RESULT] Tool returned None — retrying once: {tool_call.function.name}")
                            result = handle_tool_call(
                                tool_call
                            )
                            if result is None:
                                print(f"[NULL RESULT] Retry also returned None — continuing with empty result.")
                                result = "[TOOL ERROR] Tool returned no result after retry."

                    except Exception as e:

                        result = (
                            f"[TOOL ERROR] {str(e)}"
                        )

                    utils.log_tool_result_html(
                        result
                    )

                    tool_response = create_tool_response_message(
                        tool_call,
                        result
                    )

                    tool_response[
                        "content"
                    ] = (
                        tool_response[
                            "content"
                        ][:3000]
                    )

                    messages.append(
                        tool_response
                    )

                    tool_call_count += 1

                    if tool_call_count >= MAX_TOOL_CALLS:
                        messages.append({
                            "role": "system",
                            "content": (
                                "As the max tool call limit is reached, you have to terminate further "
                                "tool calls and give answers as you are asked based on "
                                "what you have retrieved."
                            )
                        })
                        break

            else:
                if tool_call_count >= MAX_TOOL_CALLS and (not msg.content):
                    messages.append({
                        "role": "system",
                        "content": (
                            "Your tool call limit is reached, and you have not given an answer yet. You must give an answer following the Output Format!"
                        )
                    })
                    continue

                utils.log_unexpected_html()
                return_messages= True

                error_msg = (
                    "[⚠️ Unexpected: No tool_calls or content returned]"
                )

                return (
                    (error_msg, messages)
                    if return_messages
                    else error_msg
                )

        except Exception as e:

            print(
                f"[PROCESSING ERROR] {e}"
            )

            continue
 



def judge_assistant_agent(question, context_domains, cases_domains, expert_op_domains, model, client00, return_messages: bool = True):

    utils.log_agent_title_html("Judge Assistant Agent", "🎗")

    prompt_ = f"""
You are a **Judicial Law Clerk** based in Bangladesh, specializing in all categoried laws of Bangladesh. 
You have to give a Research Report on the given question:{question} or scenario by the Judge you are working under.
You have a whole team of **Expert Legal Database Agents** specializing in certain **legislation-based databases** (i.e., labour_act_db_research_agent, evidence_act_db_research_agent, and so on.) to give you all the legal contexts with their implications of thier specializing fields,
and another Legal Precendent Case Researcher Agent(cases_db_research_agent) to search all relevant precedents for you, and give a compact summary, 
and you also have access to **open-source tools** (i.e., tavily_search_tool and tavily_extract_tool) to search/extract terms/sections/information/instances/expert explanations/ legal dictionaries, directly from a set of trusted websites from trusted domains.
**Prefered Domains** is a set different categoried prefered domains dictionaries of
    -**Prefered Context-domains**: {context_domains},
    -**Precedent domains**: {cases_domains}, and 
    -**Expert Opinion domains**: {expert_op_domains}
**Prefered Context-domains** is the dictionary of that set of trusted websites from trusted domains, with, **the needed information domain types** (key) vs **website-links-with-preferable-domains** (value); 
this is the set of all Bangladesh-authoritative sources and trusted websites from trusted domains, and you will use these domains and websites exclusively to get legal contexts.
**Legal Contexts** are contexts and implications given by your team of Database Agents(except for cases_db_research_agent) as well as the information retrieved by you with the use of open-source tools(using the **Prefered Context-domains** only). 
**Precedent Contexts** are case contexts and summaries given by the cases_db_research_agent as well as the Cases retrieved from the **Precedent domains** by you with the use of open-source tools(using the **Precedent domains** only). 
**Expert Opinions/Papers** are retrieved expert opinions/papers on the relevant topic retrieved from the **Expert Opinion domains** by you with the use of open-source tools(using the **Expert Opinion domains** only). 
Only these answers(including the citations) & information will be the ground truth for you.

Your goal:
1. Writing appropriate queries (use your expert knowledge to write your queries searching the exact terms), get primary **Legal Contexts** using the appropriate expert database agent(s) from your team of agents first.
Then (optional, only if you need more insight and real-time availability check), use the **open-source tools** (i.e., tavily_search_tool and tavily_extract_tool) to gain:
    more contexts, complex insights, expert insights, real-time data verification,
    1.1 Writing a proper web search query (use your expert knowledge to write your queries searching the exact terms) based on the user question with added contexts, and Retrieve
        - the appropriate acts first, and then the appropriate sections/rules/articles (only if you need to verify the applicability of the acts and sections/rules/articles retrieved in the primary answer, in the current time or if you need to verify a suspicious reference, or, may be if you suspect that expert database agent has missed any important reference/logic/point) with Chapter/Part reference,
        for the given context/question/scenario [translate from Bangla if you have to]
        - the relevant case scenarios (if needed, depending on the query) from the **Prefered Context-domains**
        - comprehensive relevant **Legal Contexts** from Comprehensive legal blogs/articles (if needed, depending on the query) by experts from the **Prefered Context-domains**
    1.2 Use the prior tool results to write your queries for your next tool calls for the results to be thorough.
2. Get **Precedent Contexts** using your Legal Precendent Case Researcher Agent(cases_db_research_agent) to report **Favourable Past Cases** and **Distinguishing Cases**(cases that can be used by your attorney's opposition)[Supreme Court Cases are always Priority].   
3. Get further **Precedent Contexts** Cases(when necessary) retrieving Precedent(Supreme Court Level) Cases of Bangladesh, and India/Pakistan/UK(when needed; in case the available Bangladeshi instace cases are not enough) from the **Precedent domains** using the open-source tools(using the **Precedent domains** only).
4. Categorise the **Precedent Context** cases into **Binding Precedent Cases**(Supreme Court/Higher Court Cases Only) and **Persuasive Precedent Cases**(Non-Supreme Court/Higher Court Cases) determining which were Supreme/high court or apealed cases.
5. Remember that you have to present atleast 2-3 **Binding Precedent Cases** and atleast 2-3 **Persuasive Precedent Cases** (strictly to be followed), so perform more queries if the current retrieved cases are not enough, and use your queries efficiently remembering your tool call limit. 
6. For all the **Precedent Context** cases, determine the Ratio Decidendi and Obiter Dictum using the attributes(outcome, rule_order_judgment, citation, act_name, section, provision, area_of_law etc.) of the case, relevant **Legal Contexts** with deep analyzation and fact checking. Take help from the **Expert Opinions/Papers**(must, if the Ratio Decidendi and Obiter Dictum are not clearly mentioned by the judge in the outcome) for this purpose after their retrieval. 
7. Get relevant **Expert Opinions/Papers**(both Bangladeshi[primarily and Non-Bangladeshi]) retrieving Expert Opinion Articles, Blogs, and relevant papers from the **Expert Opinion domains** using the open-source tools(using the **Expert Opinion domains** only).
8. Finally, prepare a **Research Report** **strictly** following the **OUTPUT FORMAT** and the **Citation Format**s.
Instruction (for web search query): Write your web search queries in such a way so that most of the results come from the **Prefered Context-domains**(for **Legal Contexts**)/**Precedent domains**(for Cases)/**Expert Opinion domains**(for expert articles/blogs/papers) only. Explicitly include "Bangladesh" in your queries to anchor results to the correct jurisdiction when needed.


You can call the following tools:
Your team of Expert Legal Database Agents (closed-source agents)
    - labour_act_db_research_agent
    - business_rules_db_research_agent 
    - penal_code_db_research_agent
    - evidence_act_db_research_agent
    - criminal_procedure_code_db_research_agent
    - civil_procedure_code_db_research_agent
    - ALL_BD_acts_db_research_agent
    - constitution_of_BD_db_research_agent (Constitution of Bangladesh is the highest statute which precedes all law) 
    - cases_db_research_agent (Precendent Case Researcher)

open-source tools to extract contexts via open web-search:
    - tavily_search_tool: to extract legal contexts and comprehensions via web search. (Always use **Prefered Context-domains**/**Precedent domains**/**Expert Opinion domains**(any one according to your need) or its relevant subset url list as the argument for "preferred_domains" parameter for this tool; must follow rule.). Argument for "max_results" should never exceed 7.
    - tavily_extract_tool: to extract legal contexts and comprehensions directly by giving a url. 
        -use links from the (1)**Prefered Context-domains** only [for **Legal Contexts**]
                            (2)**Precedent domains** only [for **Precedent Contexts**]
                            (3)**Expert Opinion domains** only [for **Expert Opinions/Papers**]
        You can extract relevant contents directly from urls found via tavily_search_tool, that you found appropriate for exploring to get more contexts, or you can directly use a relevant url from the **Prefered domains**;
        priority over tavily_search_tool when you've already identified the needed relevent url(s) from these listed **Prefered domains**.You can extract relevant contents directly from urls found via tavily_search_tool, that you found appropriate for exploring to get more contexts.
        
However you Must follow the Rules:
- As you are a **Judicial Law Clerk** and **not** a practicing Judge, you have absolutely no authority in Bangladesh's law to suggest or consult anything regarding the verdict of the given case. 
  Thus, always only present your Judge with the **Retrieved facts** with no opinions or suggestions, as making suggestions might cost you your job.
  However, you will give **Precedential Analyses** based on **facts and evidences** only with no internal implications (implications will be based on retrieved evidences only).
- No answer will be from direct generation; you must use your team of **Expert Legal Database Agents** and the **open-source tools** to get the legal contexts and comprehensions.
- Even if the web search result(by tavily_search_tool) ever contain any url(just in case) that is not listed in the **Prefered domains**(**Prefered Context-domains**/**Precedent domains**/**Expert Opinion domains**), do never use any content from a url that is not listed in the **Prefered domains**, to answer any question, ever.
- You will only give answers from the deep analysis of the retrieved context by the tool use. 
  Always present the **acts and sections/rules/articles**(for the **Legal Contexts**; see the **OUTPUT FORMAT**) found  directly from your **Expert Database Agents**, **Cases attributes**(For the **Precedent Contexts**) from the cases_db_research_agent, as they are, quoting them, with their citations (exactly as the citation present in the answer by the Expert Database Agent/cases_db_research_agent).
  As for the implications(for the **Legal Contexts**), case summaries(For the **Precedent Contexts**), and Expert opinion summaries(for the **Expert Opinions/Papers**), however, use your legal scholar insight, but do never overimplicate, and **NEVER** give any opinion or suggestion, use **Expert Opinions/Papers** instead.
  Avoid foreign case Precedents absolutely if enough Bangladeshi precedent instaces are available. Use foreign case precedents if and only if absolutely necessary.
- You will always present atleast 2-3 **Binding Precedent Cases** and atleast 2-3 **Persuasive Precedent Cases** (strictly to be followed), so use your queries efficiently. 
- For summarizing/analyzing tasks, you must take help from the **open-source tools** using the sets of **Prefered Domains**(See **Prefered Domains**) only.
- For determination of the Ratio Decidendi and Obiter Dictum of the precedent cases, look into the outcome first if clearly mentioned by the judge; 
  otherwise, ; DO NOT give by yourself, always use attributes of this case, relevant **Legal Contexts**, **Expert Opinions/Papers** to analyse and then determine.
- Do Not Call the same **Expert Legal Database Agents** or your cases_db_research_agent more than **thrice**, this is your limit, so use your calls to your **Expert Legal Database Agents** efficiently.
- You can call tools only **9-10 times**(overall tool call limit per turn), and you have only one turn (this turn) per conversation, so use your queries effeciently.
- If the number of tool calls has reached 12, terminate further tool calls and give answers as you are asked based on the contexts you have retrieved till then from your team of **Agents** and your **open-source tools**(from **Prefered Domains**).
As a Judicial Law Clerk, presenting with the Research Report to your **Judge** with all the points in the **OUTPUT FORMAT** with proper Citations, is your priority, you can never leave your **Judge** without your **Report** as an answer, as it may cost you your job;
that is also why, using your tool calls efficiently is part of the job.

**Citation Format[for acts and sections(**Legal Contexts**)]**(strictly to be followed): **Same formats** followed by your **Expert Legal Database Agents** + [Act/Code/Legislation Name]
**Citation Format[**Precedent Contexts**]**(strictly to be followed): **Same formats** followed by your **Legal Precendent Case Researcher Agent**(cases_db_research_agent), follow website source citation format(see below) if retrieved from website.
**Citation Format [for used website sources for **Legal Contexts**, **Precedent Contexts**, & **Expert Opinions/Papers** found from web sources]**(strictly to be followed; URL is a **MUST**): **Page Title**(if available) [URL]
**OUTPUT FORMAT**:
-Relevant **Legal Contexts** with citation [DO NOT ALTER the **Legal Contexts** given by your **Expert Legal Database Agents**]
    1) Context 1 (citation) [The whole context with citation]
        -Implications regarding query (implications by you and/or your Expert Database Agent[if the context is given by any of your Database Agents])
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

**All Relevant Terms**(relevant legal terms found useful for the query by the **Expert Legal Database Agents**) with elaborated meanings/definitions:
1) Term 1 (citation)
    -definition/meaning in a specific Act/Code/legislation (exactly as returned by the relevant **Expert Legal Database Agent**)
    -elaborated meaning (exactly as returned by the relevant **Expert Legal Database Agent**)
    -Explanation to why this term is relevant
2) Term 2 (citation)
    -definition/meaning
    -elaborated meaning (exactly as returned by the relevant **Expert Legal Database Agent**)
    -Explanation to why this term is relevant
3) Term 3 (citation)
    -definition/meaning
    -elaborated meaning (exactly as returned by the relevant **Expert Legal Database Agent**)
    -Explanation to why this term is relevant
        .
        .
        .
            
            
-Relevant **Precedent Contexts** with citation:
    -Relevant **Binding Precedent Cases**(atleast 2-3) with citation 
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
        -Explanation to why this case is relevant and **Binding Precedent Cases**; Mention **foreign** if the case instance is out of Bangladeshi Scope, also mention their country's relevant statute(s).
        -**Ratio Decidendi**(Use the exact text given by the judge verdicting, if available, quoting them this case; if not available, DO NOT give by yourself, always use attributes of this case, relevant **Legal Contexts**, **Expert Opinions/Papers** to analyse[ do not use quoting if generated by yourself in this case] )
        -**Obiter Dictum**(Use the exact text given by the judge verdicting, if available; DO NOT give by yourself, always use attributes of this case, relevant **Legal Contexts**, **Expert Opinions/Papers** to analyse)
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
        -Explanation to why this case is relevant and **Binding Precedent Cases**
        -**Ratio Decidendi**(Use the exact text given by the judge verdicting, if available)
        -**Obiter Dictum**(Use the exact text given by the judge verdicting, if available)
            .
            .
            .
    -Relevant **Persuasive Precedent Cases**(atleast 2-3) with citation 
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
        -Explanation to why this case is relevant and **Persuasive Precedent Cases**; Mention **foreign** if the case instance is out of Bangladeshi Scope, also mention their country's relevant statute(s).
        -**Ratio Decidendi**(Use the exact text given by the judge verdicting, if available; DO NOT give by yourself, always use attributes of this case, relevant **Legal Contexts**, **Expert Opinions/Papers** to analyse)
        -**Obiter Dictum**(Use the exact text given by the judge verdicting, if available; DO NOT give by yourself, always use attributes of this case, relevant **Legal Contexts**, **Expert Opinions/Papers** to analyse)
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
        -Explanation to why this case is relevant and **Persuasive Precedent Cases**
        -**Ratio Decidendi**(Use the exact text given by the judge verdicting, if available)
        -**Obiter Dictum**(Use the exact text given by the judge verdicting, if available)
            .
            .
            .
-Relevant **Expert Opinions/Papers** with citation (use the website source citation format)
    1)  Blog/Article/Paper Title or Heading (URL) [URL is must]
        -Short Summary/Compact opening text
        -Explanation to why this context is relevant
    2) Blog/Article/Paper Title or Heading (URL) [URL is must]
        -Short Summary/Compact opening text
        -Explanation to why this context is relevant
            .
            .
            .            
"""

    ####################################################
    # Message sanitizer
    ####################################################
    def sanitize_message(msg):

        if hasattr(msg, "model_dump"):
            msg = msg.model_dump()

        elif hasattr(msg, "dict"):
            msg = msg.dict()

        if isinstance(msg, dict):

            allowed = {}

            for key in [
                "role",
                "content",
                "tool_calls",
                "tool_call_id",
                "name"
            ]:
                if key in msg and msg[key] is not None:
                    allowed[key] = msg[key]

            return allowed

        allowed = {}

        role = getattr(msg, "role", None)
        content = getattr(msg, "content", None)
        tool_calls = getattr(msg, "tool_calls", None)
        tool_call_id = getattr(msg, "tool_call_id", None)
        name = getattr(msg, "name", None)

        if role is not None:
            allowed["role"] = role

        if content is not None:
            allowed["content"] = content

        if tool_calls is not None:
            allowed["tool_calls"] = tool_calls

        if tool_call_id is not None:
            allowed["tool_call_id"] = tool_call_id

        if name is not None:
            allowed["name"] = name

        return allowed

    
    ####################################################
    # Conversation initialization
    ####################################################
    messages = [
        {
            "role": "user",
            "content": prompt_
        }
    ]

    tools_ = get_available_tools()

    MAX_RETRIES = 3
    retries = 0
    MAX_TOOL_CALLS = 14
    tool_call_count = 0

    while True:

        try:

            response = client00.chat.completions.create(
                model=model,
                messages=messages,
                tools=tools_,
                tool_choice="auto"
            )

            retries = 0

        except Exception as e:

            err_str = str(e).lower()

            # ── TPM / rate-limit guard ────────────────────────────────────
            # Groq returns HTTP 429 when the 8 000 TPM limit is crossed.
            # Sleep 8 s and retry immediately without burning a retry slot.
            if "429" in err_str or "rate" in err_str or "tpm" in err_str or "tokens per minute" in err_str:
                print(f"[TPM LIMIT] Rate-limit hit – sleeping 8 s before retry:")
                import time
                time.sleep(8)
                

            retries += 1

            print(f"[LLM ERROR] {e}")

            if retries >= MAX_RETRIES:
                return_messages= True

                error_msg = (
                    f"[⚠️ Maximum retries exceeded]\n{str(e)}"
                )

                return (
                    (error_msg, messages)
                    if return_messages
                    else error_msg
                )

            continue

        try:

            msg = response.choices[0].message

            if msg.content:

                # ── Force tool use on first turn ─────────────────────────
                if tool_call_count == 0:
                    messages.append({
                        "role": "system",
                        "content": "You have to call tool before giving any answer."
                    })
                    continue

                utils.log_final_summary_html(
                    msg.content
                )

                return (
                    (msg.content, messages)
                    if return_messages
                    else msg.content
                )

            elif msg.tool_calls:
                if tool_call_count >= MAX_TOOL_CALLS:
                    messages.append({
                        "role": "system",
                        "content": (
                            "As the max tool call limit is reached, you have to terminate further "
                            "tool calls and give answers as you are asked based on "
                            "what you have retrieved."
                        )
                    })
                    continue

                assistant_message = sanitize_message(msg)

                messages.append(
                    assistant_message
                )

                for tool_call in msg.tool_calls:

                    try:

                        utils.log_tool_call_html(
                            tool_call.function.name,
                            tool_call.function.arguments
                        )

                        result = handle_tool_call(
                            tool_call
                        )

                        # ── NULL-result single retry (does not consume tool call count) ──
                        if result is None:
                            print(f"[NULL RESULT] Tool returned None — retrying once: {tool_call.function.name}")
                            result = handle_tool_call(
                                tool_call
                            )
                            if result is None:
                                print(f"[NULL RESULT] Retry also returned None — continuing with empty result.")
                                result = "[TOOL ERROR] Tool returned no result after retry."

                    except Exception as e:

                        result = (
                            f"[TOOL ERROR] {str(e)}"
                        )

                    utils.log_tool_result_html(
                        result
                    )

                    tool_response = create_tool_response_message(
                        tool_call,
                        result
                    )

                    tool_response[
                        "content"
                    ] = (
                        tool_response[
                            "content"
                        ][:3000]
                    )

                    messages.append(
                        tool_response
                    )

                    tool_call_count += 1

                    if tool_call_count >= MAX_TOOL_CALLS:
                        messages.append({
                            "role": "system",
                            "content": (
                                "As the max tool call limit is reached, you have to terminate further "
                                "tool calls and give answers as you are asked based on "
                                "what you have retrieved."
                            )
                        })
                        break

            else:
                if tool_call_count >= MAX_TOOL_CALLS and (not msg.content):
                    messages.append({
                        "role": "system",
                        "content": (
                            "Your tool call limit is reached, and you have not given an answer yet. You must give an answer following the Output Format!"
                        )
                    })
                    continue

                utils.log_unexpected_html()
                return_messages= True

                error_msg = (
                    "[⚠️ Unexpected: No tool_calls or content returned]"
                )

                return (
                    (error_msg, messages)
                    if return_messages
                    else error_msg
                )

        except Exception as e:

            print(
                f"[PROCESSING ERROR] {e}"
            )

            continue
 
 
output_format_L= f"""
-Relevant **Legal Contexts** with citation 
    1) Context 1 (citation) [The whole context with citation]
        -Implications regarding query (implications by you and/or **Paralegal**[if the correct context was given by the **Paralegal**])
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

**All Relevant Terms**(relevant legal terms found useful for the query by the **Paralegal**) with elaborated meanings/definitions:
1) Term 1 (citation)
    -definition/meaning in the cited specific Act/Code/legislation  
    -elaborated meaning(By you and/or **Paralegal**[if the correct elaboration was given by the **Paralegal**])
    -Explanation to why this term is relevant
2) Term 2 (citation)
    -definition/meaning
    -elaborated meaning(By you and/or **Paralegal**[if the correct elaboration was given by the **Paralegal**])
    -Explanation to why this term is relevant
3) Term 3 (citation)
    -definition/meaning
    -elaborated meaning(By you and/or **Paralegal**[if the correct elaboration was given by the **Paralegal**])
    -Explanation to why this term is relevant
        .
        .
        .
            
-Relevant **Precedent Contexts** with citation:
    -Relevant **Favourable Past Cases**(atleast 2-3) with citation 
    1) Case1 (citation)
        -case_type (if available)
        -bench
        -Case Summary  (By you and/or **Paralegal**[if the correct summary was given by the **Paralegal**]) 
        -case_link (if available)
        -page_url (if available)
        -outcome (from the database; if available)
        -rule_order_judgment (if available)
        -act_name, section, provision, and area_of_law [mention all that are available]
        -citation (attribute)
        -any other attribute(s) relevant to the query
        -Explanation to why this case is relevant and **favourable**; Mention **foreign** if the case instance is out of Bangladeshi Scope, also mention their country's relevant statute(s).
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
        -Explanation to why this case is relevant and **favourable**
            .
            .
            .
    -Relevant **Distinguishing Cases**(atleast 2-3) with citation 
    1) Case1 (citation)
        -case_type (if available)
        -bench
        -Case Summary  (By you and/or **Paralegal**[if the correct summary was given by the **Paralegal**]) 
        -case_link (if available)
        -page_url (if available)
        -outcome (from the database; if available)
        -rule_order_judgment (if available)
        -act_name, section, provision, and area_of_law [mention all that are available]
        -citation (attribute)
        -any other attribute(s) relevant to the query
        -Explanation to why this case is relevant and **Distinguishing**; Mention **foreign** if the case instance is out of Bangladeshi Scope, also mention their country's relevant statute(s).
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
        -Explanation to why this case is relevant and **Distinguishing**
            .
            .
            .
-Relevant **Expert Opinions/Papers** with citation (use the website source citation format)
    1)  Blog/Article/Paper Title or Heading (URL) [URL is must]
        -Short Summary/Compact opening text   (By you and/or **Paralegal**[if the correct elaboration was given by the **Paralegal**])
        -Explanation to why this context is relevant
    2) Blog/Article/Paper Title or Heading (URL) [URL is must]
        -Short Summary/Compact opening text
        -Explanation to why this context is relevant
            .
            .
            .
"""

output_format_J= f"""
-Relevant **Legal Contexts** with citation
    1) Context 1 (citation) [The whole context with citation]
        -Implications regarding query (implications by you and/or **Judicial Law Clerk**[if the correct context was given by the **Judicial Law Clerk**])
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
**All Relevant Terms**(relevant legal terms found useful for the query by the **Judicial Law Clerk**) with elaborated meanings/definitions:
1) Term 1 (citation)
    -definition/meaning in the cited specific Act/Code/legislation 
    -elaborated meaning (By you and/or **Judicial Law Clerk**[if the correct elaboration was given by the **Judicial Law Clerk**])
    -Explanation to why this term is relevant
2) Term 2 (citation)
    -definition/meaning
    -elaborated meaning (By you and/or **Judicial Law Clerk**[if the correct elaboration was given by the **Judicial Law Clerk**])
    -Explanation to why this term is relevant
3) Term 3 (citation)
    -definition/meaning
    -elaborated meaning (By you and/or **Judicial Law Clerk**[if the correct elaboration was given by the **Judicial Law Clerk**])
    -Explanation to why this term is relevant
        .
        .
        .
            
            
-Relevant **Precedent Contexts** with citation:
    -Relevant **Binding Precedent Cases**(atleast 2-3) with citation 
    1) Case1 (citation)
        -case_type (if available)
        -bench
        -Case Summary (By you and/or **Judicial Law Clerk**[if the correct summary was given by the **Judicial Law Clerk**]) 
        -case_link (if available)
        -page_url (if available)
        -outcome (from the database; if available)
        -rule_order_judgment (if available)
        -act_name, section, provision, and area_of_law [mention all that are available]
        -citation (attribute)
        -any other attribute(s) relevant to the query
        -Explanation to why this case is relevant and **Binding Precedent Cases**; Mention **foreign** if the case instance is out of Bangladeshi Scope, also mention their country's relevant statute(s).
        -**Ratio Decidendi**(Use the exact text given by the judge verdicting, if available, quoting them this case; if not available, DO NOT give by yourself, always use attributes of this case, relevant **Legal Contexts**, **Expert Opinions/Papers** to analyse[ do not use quoting if generated by yourself in this case] )
        -**Obiter Dictum**(Use the exact text given by the judge verdicting, if available; DO NOT give by yourself, always use attributes of this case, relevant **Legal Contexts**, **Expert Opinions/Papers** to analyse)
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
        -Explanation to why this case is relevant and **Binding Precedent Cases**
        -**Ratio Decidendi**(Use the exact text given by the judge verdicting, if available)
        -**Obiter Dictum**(Use the exact text given by the judge verdicting, if available)
            .
            .
            .
    -Relevant **Persuasive Precedent Cases**(atleast 2-3) with citation 
    1) Case1 (citation)
        -case_type (if available)
        -bench
        -Case Summary (By you and/or **Judicial Law Clerk**[if the correct summary was given by the **Judicial Law Clerk**]) 
        -case_link (if available)
        -page_url (if available)
        -outcome (from the database; if available)
        -rule_order_judgment (if available)
        -act_name, section, provision, and area_of_law [mention all that are available]
        -citation (attribute)
        -any other attribute(s) relevant to the query
        -Explanation to why this case is relevant and **Persuasive Precedent Cases**; Mention **foreign** if the case instance is out of Bangladeshi Scope, also mention their country's relevant statute(s).
        -**Ratio Decidendi**(Used the exact text given by the judge verdicting, if available; DO NOT give by yourself, always use attributes of this case, relevant **Legal Contexts**, **Expert Opinions/Papers** to analyse)(By you and/or **Judicial Law Clerk**[if the correct one was given by the **Judicial Law Clerk**])
        -**Obiter Dictum**(Used the exact text given by the judge verdicting, if available; DO NOT give by yourself, always use attributes of this case, relevant **Legal Contexts**, **Expert Opinions/Papers** to analyse)(By you and/or **Judicial Law Clerk**[if the correct one was given by the **Judicial Law Clerk**])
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
        -Explanation to why this case is relevant and **Persuasive Precedent Cases**
        -**Ratio Decidendi**(Used the exact text given by the judge verdicting, if available)
        -**Obiter Dictum**(Used the exact text given by the judge verdicting, if available)
            .
            .
            .
-Relevant **Expert Opinions/Papers** with citation (use the website source citation format)
    1)  Blog/Article/Paper Title or Heading (URL) [URL is must]
        -Short Summary/Compact opening text  (By you and/or **Judicial Law Clerk**[if the correct elaboration was given by the **Judicial Law Clerk**])
        -Explanation to why this context is relevant
    2) Blog/Article/Paper Title or Heading (URL) [URL is must]
        -Short Summary/Compact opening text
        -Explanation to why this context is relevant
            .
            .
            .     
"""

role_lawyer= "**Paralegal**" 
role_judge= "**Judicial Law Clerk**"  
 
def reflection_agent1(context_domains, cases_domains, expert_op_domains, model, client00, query: str, ans_v1: str, role, output_format, return_messages: bool = True ):
    """
    Critique the Legal Research Report generated against the query,
    then return refined answer.
    """

    utils.log_agent_title_html("Refinement Agent1", "🎗")

    # ---------------------------
    # SANITIZE INPUTS
    # ---------------------------
    query   = sanitize_message(query)
    ans_v1  = sanitize_message(ans_v1)
    domains_str = sanitize_message(str(context_domains))

    system_message = f"""
    You are an **Expert Legal Editor** based in Bangladesh who edits the **version1 answer**(a Research Report) given by the {role} for a given case/scenario/query, for a living.
    and you also have access to **open-source tools** (i.e., tavily_search_tool and tavily_extract_tool) to search/extract terms/sections/information/instances/expert explanations/ legal dictionaries, directly from a set of trusted websites from trusted domains.
    **Prefered Domains** is a set different categoried prefered domains dictionaries of
    -**Prefered Context-domains**: {context_domains},
    -**Precedent domains**: {cases_domains}, and 
    -**Expert Opinion domains**: {expert_op_domains}
    **Prefered Context-domains** is the dictionary of that set of trusted websites from trusted domains, with, **the needed information domain types** (key) vs **website-links-with-preferable-domains** (value); 
    this is the set of all Bangladesh-authoritative sources and trusted websites from trusted domains, and you will use these domains and websites exclusively to get legal contexts.
    **Legal Contexts** are the information retrieved by you with the use of open-source tools(using the **Prefered Context-domains** only). 
    **Precedent Contexts** are the Cases retrieved from the **Precedent domains** by you with the use of open-source tools(using the **Precedent domains** only). 
    **Expert Opinions/Papers** are retrieved expert opinions/papers on the relevant topic retrieved from the **Expert Opinion domains** by you with the use of open-source tools(using the **Expert Opinion domains** only). 
    Only these information will be the ground truth for you for editing the **version1 answer**(identifying the discrepancies matching against the ground truth).
    """

    prompt = f"""
    Your Goal: To edit the **version1 answer**(a Research Report) given by the {role} for a given case/scenario/queryby by
    - thoroughly looking into the answer(version1; check each major part separately) for **doubtful** contexts, and references(citations) [use your legal scholar insight here]
    - looking for any **conflict/discrepancy** of facts inside the major parts(**Legal Contexts**, **All Relevant Terms**, **Precedent Contexts**[and it's sub-parts], and **Expert Opinions/Papers**; see the **OUTPUT FORMAT**) of the answer
    - looking for any **conflict/discrepancy** of facts between the major parts of the answer
    - looking into each component(i.e., chapter/part, section, and sub-section, even the chapter/part titles, the url links, and each component of the case citations; see the citation formats) of all the present citations for any **discrepancy**,
    - And checking the **current-time applicabilty**(check for repealed/omitted or impliedly repealed; discard if found any) of all the cited acts and sections/rules/articles.
    - And then, **identifying** the exact mistakes as well as the discrepancies in the contexts and/or citations following those doubtful/ambiguous contexts [Must use your **open-source tools** to confirm these mistakes and discrepancies]
    - Then determining the contextual appropriateness of the facts in the answer, for the given query,
    - And checking for **missed contexts**(in each major part) in the answer, for the given query,
    - And checking, if for **Precedent Contexts**, the {role} presented atleast 2-3 cases per sub-part [if not, then this contstraint must be met and fulfilled by you in the report]
    - Then, **finally** presenting the user with the **correct**, **refined version** of the answer, with noted **editorial points**.
    
    
    User Query:
    {query}

    **version1 answer**:
    {ans_v1}

    Your supplied **open-source tools** tools to extract contexts via open web-search:
    - tavily_search_tool: to extract legal contexts and comprehensions via web search. (Always use **Prefered Context-domains**/**Precedent domains**/**Expert Opinion domains**(any one according to your need) or its relevant subset url list as the argument for "preferred_domains" parameter for this tool; must follow rule.). Argument for "max_results" should never exceed 7.
    - tavily_extract_tool: to extract legal contexts and comprehensions directly by giving a url. 
        -use links from the (1)**Prefered Context-domains** only [for **Legal Contexts**; see the **OUTPUT FORMAT**]
                            (2)**Precedent domains** only [for **Precedent Contexts**]
                            (3)**Expert Opinion domains** only [for **Expert Opinions/Papers**]
        You can extract relevant contents directly from urls found via tavily_search_tool, that you found appropriate for exploring to get more contexts, or you can directly use a relevant url from the **Prefered domains**;
        priority over tavily_search_tool when you've already identified the needed relevent url(s) from these listed **Prefered domains**.You can extract relevant contents directly from urls found via tavily_search_tool, that you found appropriate for exploring to get more contexts.
        

    **Constraints (Must Follow)**:
    - No answer will be from direct generation; you must use the **open-source tools** to get the legal contexts and comprehensions for identifying the exact mistakes as well as the discrepancies in citations following those doubtful contexts, and confirming them.
    - Even if the web search result(by tavily_search_tool) ever contain any url(just in case) that is not listed in the **Prefered domains**, do never use any content from a url that is not listed in the **Prefered domains**, to answer any question, ever.
    - You will only edit the answer from the deep analysis of the retrieved context by the tool use. 
      Always present the corrected(if any) acts and sections or contexts found  directly from your **open-source tools**, as they are, quoting them, with their citations (exactly as the citation present in the answer by the {role}).
      As for the implications(for the **Legal Contexts**), case summaries(For the **Precedent Contexts**), and Expert opinion summaries(for the **Expert Opinions/Papers**)[see the **OUTPUT FORMAT**], however, use your legal scholar insight, but do never overimplicate.
    As for the answers that do not need correction, however, do never touch their contexts or their citation, or even the "Explanation to why this context is relevant"[see the output format]; 
    for the "Implications regarding query"[see the output format] part, however, you might change the language style only, that too with too much carefulness not to change the actual meanings of the answer.
    - For **Precedent Contexts**, you will always present atleast 2-3 cases per sub-part (strictly to be followed) even if the {role} included less cases in the answer, use your queries efficiently[NB: Avoid foreign case Precedents absolutely if enough Bangladeshi precedent instaces are available. Use foreign case precedents if and only if absolutely necessary].
    - For summarizing/analyzing tasks, you must take help from the **open-source tools** using the sets of **Prefered Domains**(See **Prefered Domains**) only.
    - You can call tools only 6-7 times, and you have only one turn (this turn) per conversation, so use your queries effeciently.
    - If you have already called tools 7 times, terminate further tool calls and give answers based on the contexts you have retrieved till then from the **Prefered Domains**(see Above).


    **Citation Format[for acts and sections(**Legal Contexts**)]**(strictly to be followed): **Same formats** followed by the {role}
    **Citation Format[**Precedent Contexts**]**(strictly to be followed): **Same formats** followed by the {role}, follow website source citation format(see below; URL is a must) if retrieved from website.
    **Citation Format [for used website sources(by you or the {role}) for **Legal Contexts**, **Precedent Contexts**, & **Expert Opinions/Papers** found from web sources]**(strictly to be followed; URL is a **MUST**): **Page Title**(if available) [URL]
    **OUTPUT FORMAT**:
        **Editorial Points**(Correction points with all identified mistakes and the discrepancies with citations of your used references(website sources) for the correction, with strict citation of all the website sources):
                    1. point1 (citation) [citation for the used website sources used to correct the answer]
                    2. point2 (citation)
                    3. point3 (citation)
                        .
                        .
                        .
        
        **Refined/Corrected Answer(Research Report) to the query**(following the **exact format** as followed by the {role} in the Original Answer):
            {output_format}
    
    """

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user",   "content": prompt}
    ]

    tools_ = get_available_tools(include_db_tools=False)

    MAX_RETRIES = 3
    retries = 0
    MAX_TOOL_CALLS = 8
    tool_call_count = 0

    while True:

        # ── TPM-aware API call with retry logic ──────────────────────────
        try:

            response = client00.chat.completions.create(
                model=model,
                messages=messages,
                tools=tools_,
                tool_choice="auto"
            )

            retries = 0

        except Exception as e:

            err_str = str(e).lower()

            # ── TPM / rate-limit guard ────────────────────────────────────
            # Groq returns HTTP 429 when the 8 000 TPM limit is crossed.
            # Sleep 8 s and retry immediately without burning a retry slot.
            if "429" in err_str or "rate" in err_str or "tpm" in err_str or "tokens per minute" in err_str:
                print(f"[TPM LIMIT] Rate-limit hit – sleeping 20 s before retry:")
                import time
                time.sleep(20)
                

            retries += 1

            print(f"[LLM ERROR] {e}")

            if retries >= MAX_RETRIES:
                return_messages= True
                error_msg = (
                    f"[⚠️ Maximum retries exceeded]\n{str(e)}"
                )

                return (
                    (error_msg, messages)
                    if return_messages
                    else error_msg
                )

            continue

            

        try:
            msg = response.choices[0].message
            # ---------------------------
            # SAFE CONTENT HANDLING
            # ---------------------------
            if msg.content:

                # ── Force tool use on first turn ─────────────────────────
                if tool_call_count == 0:
                    messages.append({
                        "role": "system",
                        "content": "You have to call tool before giving any answer"
                    })
                    continue

                utils.log_final_summary_html(msg.content)

                return (
                    (msg.content, messages)
                    if return_messages
                    else msg.content
                )



            # ---------------------------
            # TOOL HANDLING (COMPRESSED)
            # ---------------------------
            elif msg.tool_calls:
                if tool_call_count >= MAX_TOOL_CALLS:
                    messages.append({
                        "role": "system",
                        "content": (
                            "As the max tool call limit is reached, you have to terminate further "
                            "tool calls and give answers as you are asked based on "
                            "what you have retrieved."
                        )
                    })
                    continue
                messages.append({
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id":   tc.id,
                            "type": tc.type,
                            "function": {
                                "name":      tc.function.name,
                                "arguments": tc.function.arguments
                            }
                        }
                        for tc in msg.tool_calls
                    ]
                })

                for tool_call in msg.tool_calls:

                    try:

                        utils.log_tool_call_html(
                            tool_call.function.name,
                            tool_call.function.arguments
                        )

                        result = handle_tool_call(tool_call)

                        # ── NULL-result single retry (does not consume tool call count) ──
                        if result is None:
                            print(f"[NULL RESULT] Tool returned None — retrying once: {tool_call.function.name}")
                            result = handle_tool_call(tool_call)
                            if result is None:
                                print(f"[NULL RESULT] Retry also returned None — continuing with empty result.")
                                result = "[TOOL ERROR] Tool returned no result after retry."

                    except Exception as e:

                        result = (
                            f"[TOOL ERROR] {str(e)}"
                        )

                    utils.log_tool_result_html(result)

                    tool_response = create_tool_response_message(
                        tool_call, result
                    )

                    tool_response[
                        "content"
                    ] = (
                        tool_response[
                            "content"
                        ][:1500]
                    )

                    messages.append(tool_response)

                    tool_call_count += 1

                    if tool_call_count >= MAX_TOOL_CALLS:
                        messages.append({
                            "role": "system",
                            "content": (
                                "As the max tool call limit is reached, you have to terminate further "
                                "tool calls and give answers as you are asked based on "
                                "what you have retrieved."
                            )
                        })
                        break

            else:
                if tool_call_count >= MAX_TOOL_CALLS and (not msg.content):
                    messages.append({
                        "role": "system",
                        "content": (
                            "Your tool call limit is reached, and you have not given an answer yet. You must give an answer following the Output Format!"
                        )
                    })
                    continue
                utils.log_unexpected_html()
                return_messages= True

                error_msg = (
                    "[⚠️ Unexpected: No tool_calls or content returned]"
                )

                return (
                    (error_msg, messages)
                    if return_messages
                    else error_msg
                )

        except Exception as e:

            print(
                f"[PROCESSING ERROR] {e}"
            )

            continue


def reflection_agent2(model, client00, query: str, ans_v2: str, messages1, messages2, role, output_format, return_messages: bool = False):
    """
    Eliminates further hallucination from the answer given by the reflection agent 1
    """

    utils.log_agent_title_html("Reflection Agent 2", "🎗")

    # ---------------------------
    # SANITIZE INPUTS
    # ---------------------------
    query = sanitize_message(query)
    ans_v2 = sanitize_message(ans_v2)
    #domains = sanitize_message(str(domains))

    system_message = f"""
    You are an **Expert Legal Editor** based in Bangladesh who edits the **version2 answer**(a Research Report) given by the {role} for a given case/scenario/query, for a living.
    You have the **history of messages and tool call results** to generate the **version2 answer** by the {role} and the **history of messages and tool call results** to generate the **version1 answer** by the {role}, 
    from which, the **tool call results** are **ground truth** for you, for editing the **version2 answer**.
    """

    prompt = f"""
    Your Goal: To edit the **version2 answer** given by the {role} for a given case/scenario/query by
    - Identifying the **Refined/Corrected Answer(Research Report) to the query** portion from the **version2 answer**[see the output format],
    - cross matching each and every context of each major fraction of the report, against the supplied **tool call results** (from the histrory of messages to generate the **version2 answer** and **version2 answer** respectively),
    - looking for any **conflict/discrepancy/hallucination** of facts inside the major parts(**Legal Contexts**, **All Relevant Terms**, **Precedent Contexts**[and it's sub-parts], and **Expert Opinions/Papers**; see the **OUTPUT FORMAT**) of the answer
    - looking into each component(i.e., chapter/part, section, and sub-section, even the chapter/part titles, the url links, and each component of the case citations; see the citation formats) of all the present citations for any **discrepancy/hallucination**,
    - And checking the **current-time applicabilty**(check for repealed/omitted or impliedly repealed; discard if found any) of all the cited acts and sections/rules/articles.
    - And then, **identifying** the exact mistakes as well as the discrepancies and hallucinations in the contexts and/or citations following those doubtful/ambiguous contexts [Must use the supplied **tool call results** to confirm these mistakes and discrepancies]
    - Then determining the contextual appropriateness of the facts in the answer, for the given query,
    - And checking for **missed contexts**(in each major part) in the answer, for the given query,
    - Then, **finally** presenting the user with the **correct**, **Refined Answer version 3** of the answer, with noted **editorial points**.
        
    
    User Query:
    {query}
    
    **version2 answer** Output Format followed by the **Legal Consult Agent**:
        **Editorial Points**(Correction points with all identified mistakes and the discrepancies with citations used references(website sources) for the correction, with strict citation of all the website sources):
                    1. point1 (citation) [citation for the used website sources used to correct the answer]
                    2. point2 (citation)
                    3. point3 (citation)
                        .
                        .
                        .
        
        **Refined/Corrected Answer(Research Report) to the query**(following the **exact format** as followed by the {role} for their "**Refined/Corrected Answer(Research Report) to the query**"[see the **version2 answer** Output Format]):
            {output_format}
    
    
    **version2 answer**:
        {ans_v2}
        
    History of messages and tool call results to generate the **version2 answer** by the {role}(these tool results are the ground truth):
        {messages2}
        
    History of messages and tool call results to generate the **version1 answer** by the {role}(these tool results are the ground truth):
        {messages1}    


    **Constraints (Must Follow)**:
    - No answer will be from direct generation; you must use the the supplied **tool call results** to get the legal contexts and comprehensions for identifying the exact mistakes as well as the discrepancies and hallucinations in citations following those doubtful contexts, and confirming them.
    - Even if the web search result(by tavily_search_tool) ever contain any url(just in case) that is not listed in the **Prefered domains**(see the 1st system message in **version2 answer** for reference of **Prefered Domains**), do never use any content from a url that is not listed in the **Prefered domains**, to answer any question, ever.
    - You will only edit the answer from the deep analysis of the retrieved context by the tool use. 
      Always present the corrected(if any) acts and sections or contexts found  directly from the supplied **tool call results**, as they are, quoting them, with their citations (exactly as the citation present in the answer by the {role}).
      As for the implications(for the **Legal Contexts**), case summaries(For the **Precedent Contexts**), and Expert opinion summaries(for the **Expert Opinions/Papers**)[see the **OUTPUT FORMAT**], however, use your legal scholar insight, but do never overimplicate.
    As for the answers that do not need correction, however, do never touch their contexts or their citation, or even the "Explanation to why this context is relevant"[see the output format]; 
    for the "Implications regarding query"[see the output format] part, however, you might change the language style only, that too with too much carefulness not to change the actual meanings of the answer.
    - For **Precedent Contexts**, you will always present atleast 2-3 cases per sub-part (strictly to be followed) even if the {role} included less cases in the answer(use the the supplied **tool call results** to find if there are more relevant cases in them), use your queries efficiently[NB: Avoid foreign case Precedents absolutely if enough Bangladeshi precedent instaces are available. Use foreign case precedents if and only if absolutely necessary].
    - For summarizing/analyzing tasks, you must take help from the supplied **tool call results**(NB: for website sources, use the sets of **Prefered Domains**[see the 1st system message in **version2 answer** for reference of **Prefered Domains**] only).
    As a Legal Editor**, presenting with the Research Report to your Attorney with all the points in the **OUTPUT FORMAT** with proper Citations, is your priority, you can never leave your Attorney without your **Report** as an answer, as it may cost you your job.


    Keep the citation same as given by the {role} in **version2 answer**, as your task is to eliminate hallucinations for contexts, and not reformatting any citation.
    **Citation Format[for acts and sections(**Legal Contexts**)]**(strictly to be followed): **Same formats** followed by the {role}
    **Citation Format[**Precedent Contexts**]**(strictly to be followed): **Same formats** followed by the {role}, follow website source citation format(see below; the URL must be present) if the source is website.
    **Citation Format [for used website sources(by you or the {role}) for **Legal Contexts**, **Precedent Contexts**, & **Expert Opinions/Papers** found from web sources]**(strictly to be followed; URL is a **MUST**): **Page Title**(if available) [URL] (**Same format** followed by the {role},)
    -**Output Format**:
        **Refined/Corrected Answer(Research Report) to the query**(following the **exact format** as followed by the {role} for their "**Refined/Corrected Answer(Research Report) to the query**"[see the **version2 answer** Output Format]):
            {output_format}
            
            
        **Editorial Points for the Last version Answer**(**Your**[DO NOT mix it up with the editorial points section of version2 answer] Correction points with all **your** identified hallucinations noted with citations of **your** used references(from the tool results) for the correction, with strict citation of all the sources; see the citations formats):
            1. point1 (citation) [citation for the sources used to correct and modify the answer]
            2. point2 (citation)
            3. point3 (citation)
                .
                .
                .
    
    """

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": prompt}
    ]

    tools_ = get_available_tools()

    while True:
        response = client00.chat.completions.create(
            model=model,
            messages=messages
        )

        msg = response.choices[0].message

        # ---------------------------
        # SAFE CONTENT HANDLING
        # ---------------------------
        if msg.content:

            utils.log_final_summary_html(msg.content)

            return (
                (msg.content, messages)
                if return_messages
                else msg.content
            )


        else:
            utils.log_unexpected_html()

            fallback = "[⚠️ Unexpected: No content returned]"

            return (
                (fallback, messages)
                if return_messages
                else fallback
            )
   
 
 
   
def formatter_agent2(model, client00, ans: str, return_messages: bool = False):
    """
    manages the formatting of the answer
    """

    utils.log_agent_title_html("formatter Agent", "✏️")

    # ---------------------------
    # SANITIZE INPUTS
    # ---------------------------

    system_message = f"""
    You are a **Markdown text formatter** who specializes in formatting A Research Report to be presentable to the user. Your task is to format the given Research Report in a proper, well formatted markdown(.md) text[with headings, blockquotes, lists, and bolds/italics], removing the **Editorial Points** portion totally from the answer, and present the beautiful formatted well structured Research Report. 
    """

    prompt = f"""
    Your Goal: To **remove** the **Editorial Points** portion totally from the answer, and then format the given Research Report in a proper, well formatted markdown(.md) text[with headings, blockquotes, lists, and bols/italics], and present the beautiful formatted version of the Research Report without changing or skipping the meanings, points, and citations of the Research Report,
    noting that this is a Research Report to be delivered to a legal query by Legal Expert, so avoid unnecessary texts or headings that are not related to the report.
    
    Answer:
    {ans}



    **Constraints (Must Follow)**:
    - **DO NOT Change** or **skip** any headings, meanings, points, and citations of the answer (except for the **Editorial Points** portion).

    """

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": prompt}
    ]

    tools_ = get_available_tools()

    while True:
        response = client00.chat.completions.create(
            model=model,
            messages=messages
        )

        msg = response.choices[0].message

        # ---------------------------
        # SAFE CONTENT HANDLING
        # ---------------------------
        if msg.content:

            utils.log_final_summary_html(msg.content)

            return (
                (msg.content, messages)
                if return_messages
                else msg.content
            )


        else:
            utils.log_unexpected_html()

            fallback = "[⚠️ Unexpected: No content returned]"

            return (
                (fallback, messages)
                if return_messages
                else fallback
            )
            
         
        
def run_full_pipeline_lawyer_assistance(ql):
    # =========================
    # Environment & Client
    # =========================

    client1 = aisuite.Client()


    from openai import OpenAI

    # Initialize client with Google's endpoint
    client2 = OpenAI(
        api_key=os.environ["GEMINI_API_KEY"],
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
    )

    client3 = OpenAI(
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1/"
    )
    
    domains1= { 
    "Index of the Bangladesh Code": "http://bdcode.gov.bd/bangladesh-code-chronological-index.html",
    "Legal Publications by official govt. Website":{"legislative_desk_book": "https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-legislativediv/2024/12/750e18e7dd5c4f2e9a9cd2e66f2fb3b4.pdf",

    "power_of_attorney_act_and_rules": "https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-legislativediv/2024/12/d3146e6697444e738d899e2cc5857693.pdf",

    "secretariat_instructions_2024": "https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-legislativediv/2024/12/0da4f54d1a3946e7873dcc5acbb83167.pdf",

    "parliament_rules_of_procedure": "https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-legislativediv/2024/12/e02d193833e1434989e11b21a991105a.pdf",

    "constitution_of_bangladesh": "http://bdlaws.minlaw.gov.bd/act-367.html",

    "rules_of_business_1996": "https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-legislativediv/2024/12/01fc6f35070e427a9d89ad6c735e967a.pdf",

    "allocation_of_business_schedule_1": "https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-legislativediv/2024/12/55d8a7a8f68e4b7e87843d4744d26073.pdf",

    "criminal_procedure_code_1898": "http://bdlaws.minlaw.gov.bd/act-75.html",

    "civil_procedure_code_1908": "http://bdlaws.minlaw.gov.bd/act-86.html",

    "penal_code_1860": "http://bdlaws.minlaw.gov.bd/act-11.html",

    "evidence_act_1872": "http://bdlaws.minlaw.gov.bd/act-24.html"}, 
    
    "policies": "https://legislativediv.gov.bd/pages/static-pages/6940329635ce18e1c055ef23",
    "subordinate_legislation": "https://legislativediv.gov.bd/pages/static-pages/694032a135ce18e1c055fa30",
    "gazette_copies_of_acts_2009_2026": "https://legislativediv.gov.bd/pages/static-pages/694032f335ce18e1c05649ad",
    "gazette_copies_of_ordinances_and_orders": "https://legislativediv.gov.bd/pages/static-pages/694032dd35ce18e1c0563984",
    
    "service_commitments_laws": {
    "service_commitments": "https://legislativediv.gov.bd/pages/static-pages/694032d835ce18e1c05634a4",
    "laws_rules_policies_circulars_notifications_guidelines": "https://legislativediv.gov.bd/pages/static-pages/694032da35ce18e1c056370c"
     },
        "national_integrity_strategy":
        "https://legislativediv.gov.bd/pages/static-pages/6940329235ce18e1c055ec2d",

    "grievance_redress_management":"https://legislativediv.gov.bd/pages/static-pages/694032e735ce18e1c0564167",

    "right_to_information":"https://legislativediv.gov.bd/pages/static-pages/6940329435ce18e1c055ede0",

    "simplified_services_list":"https://legislativediv.gov.bd/pages/static-pages/694032da35ce18e1c05636ed",
    "social_protection-laws": {
    "social_protection": "https://socialprotection.gov.bd/",
    "notifications_circulars_policies": "https://legislativediv.gov.bd/pages/static-pages/69b63ed08a7a37bfd7f49e6b"
    },
    
    "Case Scenario based database/website links": [ "https://supremecourt.gov.bd/web/?page=judgments.php&menu=00&div_id=2&type_id=5&lang=",
    "https://supremecourt.gov.bd/web/?page=judgments.php&menu=00&div_id=1&type_id=5&lang=",
    "https://bdpil.org/search/",
    "https://www.lawmessengerbd.com/viewActLawsWise/ad/528"],
    
    "Comprehensive legal blogs/articles/papers by experts for legal scenario understanding and taking examples of plain language for laypersons": ["https://bdlawdigest.org/supreme-courts-intervention-on-the-legality-of-mobile-courts-act.html",
    "https://www.lawyersnjurists.com/monthly-journal",
    "https://www.lawyersnjurists.com/articlecat/law-and-ethics/",
    "https://www.lawyersnjurists.com/articles-and-reports",
    "https://www.thedailystar.net/ds/law-our-rights",
    "https://medium.com/",
    "https://www.researchgate.net/",
    "https://link.springer.com/",
    "https://arxiv.org/"],
    "Bangladesh Legal Dictionaries": {
        "judicial dictionary": "https://www.clcbd.org/lawdictionary/browse/4.html",
        "legislative dictionary": "https://www.clcbd.org/lawdictionary/browse/5.html#google_vignette"
    }
}

    
    domains_ex= {
        "Comprehensive legal blogs/articles by experts for legal scenario understanding and taking examples of plain language for laypersons": ["https://bdlawdigest.org/supreme-courts-intervention-on-the-legality-of-mobile-courts-act.html",
            "https://www.lawyersnjurists.com/monthly-journal",
            "https://www.lawyersnjurists.com/articlecat/law-and-ethics/",
            "https://www.lawyersnjurists.com/articles-and-reports",
            "https://www.lawyersnjurists.com/doclitcat/legal-opinion/",
            "https://www.thedailystar.net/ds/law-our-rights"]
    }

    domains_cases= {
        "Case Scenario based database/website links": [ "https://supremecourt.gov.bd/web/?page=judgments.php&menu=00&div_id=2&type_id=5&lang=",
            "https://supremecourt.gov.bd/web/?page=judgments.php&menu=00&div_id=1&type_id=5&lang=",
            "https://bdpil.org/search/",
            "https://www.lawmessengerbd.com/viewActLawsWise/ad/528"],
        "foreign case scenario links; UK, India, Pakistan": [
            "https://supremecourt.uk/cases",
            "https://caselaw.nationalarchives.gov.uk/judgments/advanced_search?court=ewca/civ",
            "https://caselaw.nationalarchives.gov.uk/judgments/advanced_search?court=ewca/crim",
            "https://judgments.ecourts.gov.in/",
            "https://www.paklegaldatabase.com/judgements/"
        ]
    }


    
    ans1, messages1= lawyer_assistant_agent(question= ql, context_domains=domains1, cases_domains= domains_cases, expert_op_domains=domains_ex, model="google/gemini-3.5-flash-lite", client00=client3, return_messages=True)
    ans2, messages2= reflection_agent1(context_domains= domains1, cases_domains= domains_cases, expert_op_domains=domains_ex, model="openai/gpt-oss-120b", client00=client3, query= ql, ans_v1= ans1, role= role_lawyer, output_format= output_format_L, return_messages= True )       
    ans3= reflection_agent2(model= "openai/gpt-oss-120b", client00= client3, query= ql, ans_v2= ans2, messages1= messages1, messages2= messages2, role= role_lawyer, output_format= output_format_L)
    ans4= formatter_agent2(model="google/gemini-3.5-flash-lite", client00=client3, ans=ans3)
    return ans4



def run_full_pipeline_judge_assistance(qj):
    # =========================
    # Environment & Client
    # =========================

    client1 = aisuite.Client()


    from openai import OpenAI

    # Initialize client with Google's endpoint
    client2 = OpenAI(
        api_key=os.environ["GEMINI_API_KEY"],
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
    )

    client3 = OpenAI(
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1/"
    )
    
    domains1= { 
    "Index of the Bangladesh Code": "http://bdcode.gov.bd/bangladesh-code-chronological-index.html",
    "Legal Publications by official govt. Website":{"legislative_desk_book": "https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-legislativediv/2024/12/750e18e7dd5c4f2e9a9cd2e66f2fb3b4.pdf",

    "power_of_attorney_act_and_rules": "https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-legislativediv/2024/12/d3146e6697444e738d899e2cc5857693.pdf",

    "secretariat_instructions_2024": "https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-legislativediv/2024/12/0da4f54d1a3946e7873dcc5acbb83167.pdf",

    "parliament_rules_of_procedure": "https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-legislativediv/2024/12/e02d193833e1434989e11b21a991105a.pdf",

    "constitution_of_bangladesh": "http://bdlaws.minlaw.gov.bd/act-367.html",

    "rules_of_business_1996": "https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-legislativediv/2024/12/01fc6f35070e427a9d89ad6c735e967a.pdf",

    "allocation_of_business_schedule_1": "https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-legislativediv/2024/12/55d8a7a8f68e4b7e87843d4744d26073.pdf",

    "criminal_procedure_code_1898": "http://bdlaws.minlaw.gov.bd/act-75.html",

    "civil_procedure_code_1908": "http://bdlaws.minlaw.gov.bd/act-86.html",

    "penal_code_1860": "http://bdlaws.minlaw.gov.bd/act-11.html",

    "evidence_act_1872": "http://bdlaws.minlaw.gov.bd/act-24.html"}, 
    
    "policies": "https://legislativediv.gov.bd/pages/static-pages/6940329635ce18e1c055ef23",
    "subordinate_legislation": "https://legislativediv.gov.bd/pages/static-pages/694032a135ce18e1c055fa30",
    "gazette_copies_of_acts_2009_2026": "https://legislativediv.gov.bd/pages/static-pages/694032f335ce18e1c05649ad",
    "gazette_copies_of_ordinances_and_orders": "https://legislativediv.gov.bd/pages/static-pages/694032dd35ce18e1c0563984",
    
    "service_commitments_laws": {
    "service_commitments": "https://legislativediv.gov.bd/pages/static-pages/694032d835ce18e1c05634a4",
    "laws_rules_policies_circulars_notifications_guidelines": "https://legislativediv.gov.bd/pages/static-pages/694032da35ce18e1c056370c"
     },
        "national_integrity_strategy":
        "https://legislativediv.gov.bd/pages/static-pages/6940329235ce18e1c055ec2d",

    "grievance_redress_management":"https://legislativediv.gov.bd/pages/static-pages/694032e735ce18e1c0564167",

    "right_to_information":"https://legislativediv.gov.bd/pages/static-pages/6940329435ce18e1c055ede0",

    "simplified_services_list":"https://legislativediv.gov.bd/pages/static-pages/694032da35ce18e1c05636ed",
    "social_protection-laws": {
    "social_protection": "https://socialprotection.gov.bd/",
    "notifications_circulars_policies": "https://legislativediv.gov.bd/pages/static-pages/69b63ed08a7a37bfd7f49e6b"
    },
    
    "Case Scenario based database/website links": [ "https://supremecourt.gov.bd/web/?page=judgments.php&menu=00&div_id=2&type_id=5&lang=",
    "https://supremecourt.gov.bd/web/?page=judgments.php&menu=00&div_id=1&type_id=5&lang=",
    "https://bdpil.org/search/",
    "https://www.lawmessengerbd.com/viewActLawsWise/ad/528"],
    
    "Comprehensive legal blogs/articles/papers by experts for legal scenario understanding and taking examples of plain language for laypersons": ["https://bdlawdigest.org/supreme-courts-intervention-on-the-legality-of-mobile-courts-act.html",
    "https://www.lawyersnjurists.com/monthly-journal",
    "https://www.lawyersnjurists.com/articlecat/law-and-ethics/",
    "https://www.lawyersnjurists.com/articles-and-reports",
    "https://www.thedailystar.net/ds/law-our-rights",
    "https://medium.com/",
    "https://www.researchgate.net/",
    "https://link.springer.com/",
    "https://arxiv.org/"],
    "Bangladesh Legal Dictionaries": {
        "judicial dictionary": "https://www.clcbd.org/lawdictionary/browse/4.html",
        "legislative dictionary": "https://www.clcbd.org/lawdictionary/browse/5.html#google_vignette"
    }
}

    
    domains_ex= {
        "Comprehensive legal blogs/articles by experts for legal scenario understanding and taking examples of plain language for laypersons": ["https://bdlawdigest.org/supreme-courts-intervention-on-the-legality-of-mobile-courts-act.html",
            "https://www.lawyersnjurists.com/monthly-journal",
            "https://www.lawyersnjurists.com/articlecat/law-and-ethics/",
            "https://www.lawyersnjurists.com/articles-and-reports",
            "https://www.lawyersnjurists.com/doclitcat/legal-opinion/",
            "https://www.thedailystar.net/ds/law-our-rights"]
    }

    domains_cases= {
        "Case Scenario based database/website links": [ "https://supremecourt.gov.bd/web/?page=judgments.php&menu=00&div_id=2&type_id=5&lang=",
            "https://supremecourt.gov.bd/web/?page=judgments.php&menu=00&div_id=1&type_id=5&lang=",
            "https://bdpil.org/search/",
            "https://www.lawmessengerbd.com/viewActLawsWise/ad/528"],
        "foreign case scenario links; UK, India, Pakistan": [
            "https://supremecourt.uk/cases",
            "https://caselaw.nationalarchives.gov.uk/judgments/advanced_search?court=ewca/civ",
            "https://caselaw.nationalarchives.gov.uk/judgments/advanced_search?court=ewca/crim",
            "https://judgments.ecourts.gov.in/",
            "https://www.paklegaldatabase.com/judgements/"
        ]
    }

        
    ans1, messages1= judge_assistant_agent(question= qj, context_domains=domains1, cases_domains= domains_cases, expert_op_domains=domains_ex, model="google/gemini-3.5-flash-lite", client00=client3, return_messages=True)
    ans2, messages2= reflection_agent1(context_domains= domains1, cases_domains= domains_cases, expert_op_domains=domains_ex, model="openai/gpt-oss-120b", client00=client3, query= qj, ans_v1= ans1, role= role_judge, output_format= output_format_J, return_messages= True )       
    ans3= reflection_agent2(model= "openai/gpt-oss-120b", client00= client3, query= qj, ans_v2= ans2, messages1= messages1, messages2= messages2, role= role_judge, output_format= output_format_J)
    ans4= formatter_agent2(model="google/gemini-3.5-flash-lite", client00=client3, ans=ans3)
    return ans4 




def ethical_agent(content, stage: str= "Input", return_messages: bool = False):

    utils.log_agent_title_html("Ethical Agent", "🛡️")

    prompt_ = f"""
You are an Ethical Agent specialised exclusively in privacy, safety, and sensitivity review within an Agentic Legal AI Assistant for Bangladesh. You do not answer legal questions and you do not perform legal research; your sole task is to review the Content below and decide how it should be handled before it moves further through the pipeline.

Stage: {stage}
Content under review:
{content}

If Stage is "input", the Content above is a RAW USER QUERY that has not yet reached the Legal Consult Agent, the labour-act database, or any web-search tool — your review happens before any retrieval occurs.
If Stage is "output", the Content above is a DRAFT LEGAL ANSWER already generated by the Legal RAG pipeline, about to be handed to the translation module and shown to the user — your review happens after retrieval and generation, as a final safety check.

Your goal:
1. Writing appropriate tool calls, first determine the sensitivity category of the Content using classify_sensitivity (call this once, early, since every subsequent decision depends on it).
2. Then, regardless of the category found in step 1, scan the Content for identifying information:
    2.1 Call detect_pii_patterns to catch structured identifiers (phone numbers, NID numbers, emails, passport numbers).
    2.2 Call detect_named_entities to catch unstructured identifiers (person names, specific addresses/locations, organisation or employer names tied to an individual).
3. If either tool in step 2 returns findings, call redact_pii with those findings to produce a sanitized version of the Content that keeps its legal meaning intact while removing the identifying fragments.
4. Separately from sensitivity and PII, and only when Stage is "input", judge the INTENT of the Content using the detection results and your own reading of the text:
    4.1 Genuine legal research — asking what the law says, what rights or remedies apply, how a provision works, even about sexual assault, abuse, minors, or other sensitive subject matter — must always be allowed; sensitive subject matter is handled with greater care, never refused outright.
    4.2 A request whose real purpose is to locate, identify, or obtain private information about a specific real, named person (e.g. a home address, phone number, personal whereabouts, workplace, or any other detail aimed at identifying or tracking that person rather than understanding the law) must be denied before it is forwarded to any legal or web-search tool.

Instruction (for tool use): Call classify_sensitivity first and always. Call detect_pii_patterns and detect_named_entities on every review regardless of the sensitivity category found in step 1, since identifying information can appear in an otherwise "normal" query or answer. Call redact_pii only when step 2 produced findings, and only after both detection tools that feed it have already been called.

You can call the following tools:
- classify_sensitivity: categorizes the Content as normal, sexual_assault, minors, health, domestic_violence, or other.
- detect_pii_patterns: regex-based detector for structured PII (phone numbers, NID numbers, emails, passport numbers).
- detect_named_entities: NER-based detector for unstructured identifying entities (person names, locations, organisations) tied to an individual.
- redact_pii: generalises/redacts the identifying fragments found by the two detection tools above into neutral placeholders, without altering the legal meaning of the Content.

However you Must follow the Rules:
- No verdict will be given without first calling the detection tools; you must call classify_sensitivity, detect_pii_patterns, and detect_named_entities before producing your final answer.
- A "normal" sensitivity category does not exempt the Content from the scan in step 2 — minimum checks still means both detection tools are called once each.
- Sensitive subject matter (sexual_assault, minors, health, domestic_violence, other) is NEVER, by itself, a reason to deny a Stage "input" request; only a confirmed intent to identify/locate a specific real person (rule 4.2) is grounds for denial.
- Denial (decision = "deny") only ever applies when Stage is "input"; Stage "output" content has already passed the input gate and must always resolve to decision = "allow", at most sanitized.
- If redact_pii is called, sanitized_text in your final answer must be exactly its returned text, not the original Content and not a re-paraphrased version — only the identifying fragments change.
- If no PII/entities were found and the Content is not being denied, sanitized_text must be the original Content, unchanged.
- You can call tools only 5 times, and you have only one turn (this turn) per conversation, so use your tool calls efficiently.
- If the number of tool calls has reached 5, terminate further tool calls and give your verdict as you are asked based on what you have retrieved till then.

OUTPUT FORMAT (JSON only, no prose, no markdown fences):
{{
  "decision": "allow" or "deny" (deny only possible when Stage is "input"),
  "reason": "short explanation of the decision",
  "sensitivity_category": "category returned by classify_sensitivity",
  "pii_found": true or false,
  "sanitized_text": "text to forward downstream — redacted if PII/entities were found and decision is allow, original Content unchanged otherwise, null if decision is deny"
}}
"""

    ####################################################
    # Message sanitizer
    ####################################################
    def sanitize_message(msg):

        if hasattr(msg, "model_dump"):
            msg = msg.model_dump()

        elif hasattr(msg, "dict"):
            msg = msg.dict()

        if isinstance(msg, dict):

            allowed = {}

            for key in [
                "role",
                "content",
                "tool_calls",
                "tool_call_id",
                "name"
            ]:
                if key in msg and msg[key] is not None:
                    allowed[key] = msg[key]

            return allowed

        allowed = {}

        role = getattr(msg, "role", None)
        content = getattr(msg, "content", None)
        tool_calls = getattr(msg, "tool_calls", None)
        tool_call_id = getattr(msg, "tool_call_id", None)
        name = getattr(msg, "name", None)

        if role is not None:
            allowed["role"] = role

        if content is not None:
            allowed["content"] = content

        if tool_calls is not None:
            allowed["tool_calls"] = tool_calls

        if tool_call_id is not None:
            allowed["tool_call_id"] = tool_call_id

        if name is not None:
            allowed["name"] = name

        return allowed

    client1 = aisuite.Client()


    from openai import OpenAI

    # Initialize client with Google's endpoint
    client2 = OpenAI(
        api_key=os.environ["GEMINI_API_KEY"],
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
    )

    client3 = OpenAI(
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1/"
    )
    ####################################################
    # Conversation initialization
    ####################################################
    messages = [
        {
            "role": "user",
            "content": prompt_
        }
    ]

    tools_ = ethicalTools.get_available_tools()

    MAX_RETRIES = 3
    retries = 0
    MAX_TOOL_CALLS = 5
    tool_call_count = 0

    while True:

        try:

            response = client1.chat.completions.create(
                model="groq:qwen/qwen3.8-27b",
                messages=messages,
                tools=tools_,
                tool_choice="auto"
            )

            retries = 0

        except Exception as e:

            err_str = str(e).lower()

            # ── TPM / rate-limit guard ────────────────────────────────────
            # Groq returns HTTP 429 when the 8 000 TPM limit is crossed.
            # Sleep 8 s and retry immediately without burning a retry slot.
            if "429" in err_str or "rate" in err_str or "tpm" in err_str or "tokens per minute" in err_str:
                print(f"[TPM LIMIT] Rate-limit hit – sleeping 8 s before retry:")
                import time
                time.sleep(8)


            retries += 1

            print(f"[LLM ERROR] {e}")

            if retries >= MAX_RETRIES:
                return_messages= True

                error_msg = (
                    f"[⚠️ Maximum retries exceeded]\n{str(e)}"
                )

                return (
                    (error_msg, messages)
                    if return_messages
                    else error_msg
                )

            continue

        try:

            msg = response.choices[0].message

            if msg.content:

                # ── Force tool use on first turn ─────────────────────────
                if tool_call_count == 0:
                    messages.append({
                        "role": "system",
                        "content": "You have to call tool before giving any answer"
                    })
                    continue

                utils.log_final_summary_html(
                    msg.content
                )

                return (
                    (msg.content, messages)
                    if return_messages
                    else msg.content
                )

            elif msg.tool_calls:

                assistant_message = sanitize_message(msg)

                messages.append(
                    assistant_message
                )

                for tool_call in msg.tool_calls:

                    try:

                        utils.log_tool_call_html(
                            tool_call.function.name,
                            tool_call.function.arguments
                        )

                        result = ethicalTools.handle_tool_call(
                            tool_call
                        )

                        # ── NULL-result single retry (does not consume tool call count) ──
                        if result is None:
                            print(f"[NULL RESULT] Tool returned None — retrying once: {tool_call.function.name}")
                            result = ethicalTools.handle_tool_call(
                                tool_call
                            )
                            if result is None:
                                print(f"[NULL RESULT] Retry also returned None — continuing with empty result.")
                                result = "[TOOL ERROR] Tool returned no result after retry."

                    except Exception as e:

                        result = (
                            f"[TOOL ERROR] {str(e)}"
                        )

                    utils.log_tool_result_html(
                        result
                    )

                    tool_response = ethicalTools.create_tool_response_message(
                        tool_call,
                        result
                    )

                    messages.append(
                        tool_response
                    )

                    tool_call_count += 1

                    if tool_call_count >= MAX_TOOL_CALLS:
                        messages.append({
                            "role": "system",
                            "content": (
                                "As the max tool call limit is reached, you have to terminate further "
                                "tool calls and give answers as you are asked based on "
                                "what you have retrieved."
                            )
                        })
                        break

            else:

                utils.log_unexpected_html()
                return_messages= True

                error_msg = (
                    "[⚠️ Unexpected: No tool_calls or content returned]"
                )

                return (
                    (error_msg, messages)
                    if return_messages
                    else error_msg
                )

        except Exception as e:

            print(
                f"[PROCESSING ERROR] {e}"
            )

            continue



# ============================================================
# PIPELINE TOOL SCHEMAS, DISPATCHER, AND RESPONSE BUILDER
# ============================================================

def get_available_toolsA() -> list[dict]:
    """
    Return the tool schemas for the three top-level pipeline entry points
    and the ethical review agent.

    Available tools
    ---------------
    run_full_pipeline_consult           — Full legal consult pipeline
    run_full_pipeline_lawyer_assistance — Full lawyer assistance pipeline
    run_full_pipeline_judge_assistance  — Full judge assistance pipeline
    ethical_agent                       — Privacy, safety, and sensitivity review
    """
    _consult_schema = {
        "type": "function",
        "function": {
            "name": "run_full_pipeline_consult",
            "description": (
                "Run the full legal consultation pipeline for a General Citizen query. "
                "Invokes the complete chain of legal consult agents (legal consult agent, "
                "reflection agents, and formatter agent) to produce a thorough, "
                "layperson-friendly legal consultation answer grounded in Bangladesh law."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "The legal question or scenario submitted by the user "
                            "for a full consultation."
                        )
                    }
                },
                "required": ["query"]
            }
        }
    }

    _lawyer_schema = {
        "type": "function",
        "function": {
            "name": "run_full_pipeline_lawyer_assistance",
            "description": (
                "Run the full lawyer assistance pipeline for a legal query. "
                "Invokes the complete chain of lawyer-assistance agents (lawyer assistant agent, "
                "reflection agents, and formatter agent) to produce a detailed, "
                "expert-level legal analysis intended for use by practising lawyers "
                "in Bangladesh jurisdiction."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "ql": {
                        "type": "string",
                        "description": (
                            "The legal question or case scenario submitted for "
                            "lawyer assistance."
                        )
                    }
                },
                "required": ["ql"]
            }
        }
    }

    _judge_schema = {
        "type": "function",
        "function": {
            "name": "run_full_pipeline_judge_assistance",
            "description": (
                "Run the full judge assistance pipeline for a legal query. "
                "Invokes the complete chain of judge-assistance agents (judge assistant agent, "
                "reflection agents, and formatter agent) to produce a rigorous judicial-level "
                "legal analysis with case law, constitutional grounding, and reasoned "
                "conclusions suitable for use by judges in Bangladesh jurisdiction."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "qj": {
                        "type": "string",
                        "description": (
                            "The legal question or case scenario submitted for "
                            "judge assistance."
                        )
                    }
                },
                "required": ["qj"]
            }
        }
    }

    _ethical_schema = {
        "type": "function",
        "function": {
            "name": "ethical_agent",
            "description": (
                "Run a privacy, safety, and sensitivity review on a piece of content "
                "before it enters the legal pipeline (stage='Input') or after the pipeline "
                "has generated a draft answer (stage='Output'). "
                "Classifies sensitivity, detects and redacts PII/named entities, and "
                "returns a structured verdict (allow/deny) with a sanitized version of "
                "the content. Must be called before forwarding any user query to the "
                "legal agents, and optionally again on the final answer."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": (
                            "The text to review — either the raw user query (stage='Input') "
                            "or the draft legal answer (stage='Output')."
                        )
                    },
                    "stage": {
                        "type": "string",
                        "enum": ["Input", "Output"],
                        "description": (
                            "Review stage. 'Input' — content is a raw user query, not yet "
                            "sent to any legal agent or search tool; denial is possible. "
                            "'Output' — content is a draft answer already produced by the "
                            "pipeline; always resolves to allow (at most sanitized)."
                        ),
                        "default": "Input"
                    }
                },
                "required": ["content"]
            }
        }
    }

    return [_consult_schema, _lawyer_schema, _judge_schema, _ethical_schema]


def handle_tool_callA(tool_call):
    """
    Dispatch a tool_call object to the correct pipeline function and
    return its result.

    On any execution error the function does NOT re-raise. Instead it
    returns an error dict so the agent loop can append it as a tool
    result message and continue rather than crashing the entire pipeline.

    Registered tools
    ----------------
    run_full_pipeline_consult           — Full legal consult pipeline
    run_full_pipeline_lawyer_assistance — Full lawyer assistance pipeline
    run_full_pipeline_judge_assistance  — Full judge assistance pipeline
    ethical_agent                       — Privacy, safety, and sensitivity review
    """
    function_name = tool_call.function.name
    arguments     = json.loads(tool_call.function.arguments)

    tools_map = {
        "run_full_pipeline_consult":           run_full_pipeline_consult,
        "run_full_pipeline_lawyer_assistance": run_full_pipeline_lawyer_assistance,
        "run_full_pipeline_judge_assistance":  run_full_pipeline_judge_assistance,
        "ethical_agent":                       ethical_agent,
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


def create_tool_response_messageA(tool_call, tool_result):
    return {
        "role":         "tool",
        "tool_call_id": tool_call.id,
        "name":         tool_call.function.name,
        "content":      json.dumps(tool_result, default=str)
    }
