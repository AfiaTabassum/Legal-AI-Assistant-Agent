# tools.py
# ============================================================
# Unified tool registry combining:
#   1. Tavily web-search tool (original)
#   2. Bangladesh Labour Act legal DB tools (from
#      legal_query_toolcalls_TiDB_and_LLaMaIndex_based [2].ipynb)
#
# Public interface (unchanged — callers use these two):
#   get_available_tools() → list[dict]   (all tool schemas)
#   handle_tool_call(tool_call) → any    (dispatcher)
#
# Internal setup:
#   _init_legal_db()  — called once at import time to create
#                        the SQLAlchemy engine and embed model.
#                        Safe to import in environments that
#                        lack TiDB credentials (prints a warning
#                        and disables legal tools gracefully).
# ============================================================

import os
import json
import time
import requests
from embeddingModelLoader import EMBED_MODEL

from dotenv import load_dotenv
load_dotenv()




# ============================================================
# LEGAL DB SETUP
# Initialised once at import time via _init_legal_db().
# All legal query functions use module-level `_engine` and
# `_embed_model` so callers never have to manage connections.
# ============================================================

from sqlalchemy import create_engine, text
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# --- Config (reads from .env / environment) -----------------
_TIDB_HOST     = "gateway01.ap-southeast-1.prod.alicloud.tidbcloud.com"
_TIDB_PORT     = 4000
_TIDB_USER     = "2ZX15WxTVw3hCwc.root"
_TIDB_PASSWORD = os.environ[TIDB_PASSWORD]
_TIDB_DATABASE = "legal_db"
_SSL_CA_PATH   = r"C:\Users\HP\Downloads\Capstone\Capstone notebook project file\path_to_ca\isrgrootx1.pem"

_EMBED_MODEL_NAME     = "BAAI/bge-small-en-v1.5"
_DEFAULT_JURISDICTION = "Bangladesh"

# Module-level singletons — populated by _init_legal_db()
_engine      = None
_embed_model = None
_legal_db_ok = False   # False if init failed; legal tools return error dicts


def _init_legal_db() -> None:
    """
    Create the SQLAlchemy engine and load the embedding model.
    Called automatically at module import time.
    Sets _legal_db_ok = True on success so all legal functions
    can guard themselves without duplicating error handling.
    """
    global _engine, _embed_model, _legal_db_ok
    try:
        ssl_path = _SSL_CA_PATH.replace("\\", "/")
        db_url = (
            f"mysql+pymysql://{_TIDB_USER}:{_TIDB_PASSWORD}"
            f"@{_TIDB_HOST}:{_TIDB_PORT}/{_TIDB_DATABASE}"
            f"?ssl_ca={ssl_path}"
            "&ssl_verify_cert=true&ssl_verify_identity=true"
        )
        _engine = create_engine(db_url, pool_pre_ping=True, pool_recycle=3600)

        # Verify connectivity against both tables
        with _engine.connect() as conn:
            total = conn.execute(text("SELECT COUNT(*) FROM labor_acts_chunks")).scalar()
            meta  = conn.execute(text("SELECT act_name, jurisdiction FROM labor_acts_metadata LIMIT 1")).mappings().fetchone()
        print(f"[ragTools.py] TiDB OK — labor_acts_chunks has {total:,} rows.")
        print(f"[ragTools.py] Metadata: act='{meta['act_name']}', jurisdiction='{meta['jurisdiction']}'.")

        _embed_model = EMBED_MODEL
        print(f"[ragTools.py] Embedding model loaded: {_EMBED_MODEL_NAME}")

        _legal_db_ok = True

    except Exception as e:
        print(f"[ragTools.py] WARNING: Legal DB init failed — legal tools disabled. Error: {e}")
        _legal_db_ok = False


_init_legal_db()


# ============================================================
# SECTION 3 — LEGAL QUERY FUNCTIONS
# Each function guards itself with `if not _legal_db_ok` and
# returns an error dict so the LLM gets a useful message
# instead of an unhandled exception.
# ============================================================

def search_legal_chunks_by_keyword(
    keyword: str,
    jurisdiction: str = _DEFAULT_JURISDICTION,
    limit: int = 10
) -> list[dict]:
    """
    Full-text LIKE search across all text columns of labor_acts_chunks
    and labor_acts_metadata (case-insensitive via LOWER()).
    Best for known legal terms: 'gratuity', 'retrenchment',
    'maternity benefit', 'trade union', 'probation period'.
    Returns rows in document insertion order.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    sql = text("""
        SELECT
            id,
            act_name, chapter_number, chapter_title,
            section_number, section_title,
            subsection_number, clause_number, sub_clause_number,
            content
        FROM labor_acts_metadata
        CROSS JOIN labor_acts_chunks
        WHERE jurisdiction = :jurisdiction
          AND (
              LOWER(content)            LIKE :kw
           OR LOWER(section_title)      LIKE :kw
           OR LOWER(act_name)           LIKE :kw
           OR LOWER(chapter_number)     LIKE :kw
           OR LOWER(chapter_title)      LIKE :kw
           OR LOWER(section_number)     LIKE :kw
           OR LOWER(subsection_number)  LIKE :kw
           OR LOWER(clause_number)      LIKE :kw
           OR LOWER(sub_clause_number)  LIKE :kw
          )
        ORDER BY id ASC
        LIMIT :limit
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {
            "jurisdiction": jurisdiction,
            "kw":           f"%{keyword.lower()}%",
            "limit":        limit,
        }).mappings().all()
    return [dict(r) for r in rows]


def search_legal_chunks_by_vector(
    query: str,
    jurisdiction: str = _DEFAULT_JURISDICTION,
    limit: int = 5,
    chapter_number: str | None = None,
    section_number: str | None = None,
    subsection_number: str | None = None,
) -> list[dict]:
    """
    Semantic ANN search using TiDB VEC_COSINE_DISTANCE.
    Best for natural-language questions where the exact legal
    term is unknown. Results ordered closest-first.

    Optional metadata filters narrow the search scope:
      chapter_number    — Roman numeral e.g. 'II', 'XIV'
      section_number    — e.g. '14', '3A'
      subsection_number — with parentheses e.g. '(1)', '(2A)'
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    query_vec = _embed_model.get_text_embedding(query)

    # Build optional WHERE clauses beyond the base jurisdiction filter
    extra_filters = ""
    params: dict = {
        "vec":          json.dumps(query_vec),
        "jurisdiction": jurisdiction,
        "limit":        limit,
    }
    if chapter_number is not None:
        extra_filters += " AND chapter_number = :chapter_number"
        params["chapter_number"] = chapter_number
    if section_number is not None:
        extra_filters += " AND section_number = :section_number"
        params["section_number"] = section_number
    if subsection_number is not None:
        extra_filters += " AND subsection_number = :subsection_number"
        params["subsection_number"] = subsection_number

    sql = text(f"""
        SELECT
            id,
            act_name, chapter_number, chapter_title,
            section_number, section_title,
            subsection_number, clause_number, sub_clause_number,
            content,
            VEC_COSINE_DISTANCE(embedding, :vec) AS similarity_distance
        FROM labor_acts_metadata
        CROSS JOIN labor_acts_chunks
        WHERE jurisdiction = :jurisdiction
        {extra_filters}
        ORDER BY similarity_distance ASC
        LIMIT :limit
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, params).mappings().all()
    return [dict(r) for r in rows]


def get_whole_section_by_section_number(
    section_number: str,
    act_name: str | None = None,
    jurisdiction: str = _DEFAULT_JURISDICTION
) -> list[dict]:
    """
    Fetch a section and ALL its descendants (subsections, clauses,
    sub-clauses) in correct 4-level reading order.
    Handles plain ('3') and alphanumeric suffixed ('3A', '263A') numbers.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    where  = "WHERE jurisdiction = :jurisdiction AND section_number = :section_number"
    params: dict = {
        "jurisdiction":   jurisdiction,
        "section_number": section_number,
    }
    if act_name:
        where += " AND act_name LIKE :act_name"
        params["act_name"] = f"%{act_name}%"

    sql = text(f"""
        SELECT
            id,
            act_name, chapter_number, chapter_title,
            section_number, section_title,
            subsection_number, clause_number, sub_clause_number,
            parent_section_id, parent_subsection_id, parent_clause_id,
            content
        FROM labor_acts_metadata
        CROSS JOIN labor_acts_chunks
        {where}
        ORDER BY
            subsection_number IS NULL DESC,
            subsection_number ASC,
            clause_number IS NULL DESC,
            clause_number ASC,
            sub_clause_number IS NULL DESC,
            sub_clause_number ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, params).mappings().all()
    return [dict(r) for r in rows]


def list_sections_in_chapter(
    chapter_number: str,
    act_name: str | None = None,
    jurisdiction: str = _DEFAULT_JURISDICTION
) -> list[dict]:
    """
    List all top-level section rows in a chapter (table-of-contents).
    Returns only true section rows — no subsections, clauses or
    sub-clauses. chapter_number must be a Roman numeral: 'II', 'XIV'.
    Ordered numerically by section number.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    where = (
        "WHERE jurisdiction    = :jurisdiction"
        "  AND chapter_number  = :chapter_number"
        "  AND subsection_number IS NULL"
        "  AND clause_number   IS NULL"
        "  AND sub_clause_number IS NULL"
    )
    params: dict = {
        "jurisdiction":   jurisdiction,
        "chapter_number": chapter_number,
    }
    if act_name:
        where += " AND act_name LIKE :act_name"
        params["act_name"] = f"%{act_name}%"

    sql = text(f"""
        SELECT
            id,
            act_name, chapter_number, chapter_title,
            section_number, section_title
        FROM labor_acts_metadata
        CROSS JOIN labor_acts_chunks
        {where}
        ORDER BY CAST(section_number AS UNSIGNED) ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, params).mappings().all()
    return [dict(r) for r in rows]


def list_all_subsections_by_section(
    section_number: str,
    act_name: str | None = None,
    jurisdiction: str = _DEFAULT_JURISDICTION
) -> list[dict]:
    """
    List all subsections of a given section. Returns subsection-level
    rows only (subsection_number IS NOT NULL, clause_number IS NULL).
    Use this to browse subdivisions before drilling into one subsection.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    where = (
        "WHERE jurisdiction      = :jurisdiction"
        "  AND section_number    = :section_number"
        "  AND subsection_number IS NOT NULL"
        "  AND clause_number     IS NULL"
    )
    params: dict = {
        "jurisdiction":   jurisdiction,
        "section_number": section_number,
    }
    if act_name:
        where += " AND act_name LIKE :act_name"
        params["act_name"] = f"%{act_name}%"

    sql = text(f"""
        SELECT
            id, section_number, section_title,
            subsection_number, parent_section_id, content
        FROM labor_acts_metadata
        CROSS JOIN labor_acts_chunks
        {where}
        ORDER BY subsection_number ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, params).mappings().all()
    return [dict(r) for r in rows]


def get_whole_subsection(
    section_number: str,
    subsection_number: str,
    act_name: str | None = None,
    jurisdiction: str = _DEFAULT_JURISDICTION
) -> list[dict]:
    """
    Fetch one specific subsection and all its child clauses and
    sub-clauses in reading order.
    subsection_number must include parentheses: '(1)', '(1A)', '(2A)'.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    where = (
        "WHERE jurisdiction      = :jurisdiction"
        "  AND section_number    = :section_number"
        "  AND subsection_number = :subsection_number"
    )
    params: dict = {
        "jurisdiction":      jurisdiction,
        "section_number":    section_number,
        "subsection_number": subsection_number,
    }
    if act_name:
        where += " AND act_name LIKE :act_name"
        params["act_name"] = f"%{act_name}%"

    sql = text(f"""
        SELECT
            id, section_number, section_title,
            subsection_number, clause_number, sub_clause_number,
            parent_section_id, parent_subsection_id, parent_clause_id,
            content
        FROM labor_acts_metadata
        CROSS JOIN labor_acts_chunks
        {where}
        ORDER BY
            clause_number IS NULL DESC,
            clause_number ASC,
            sub_clause_number IS NULL DESC,
            sub_clause_number ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, params).mappings().all()
    return [dict(r) for r in rows]


def get_children_by_id(
    parent_id: int,
    jurisdiction: str = _DEFAULT_JURISDICTION
) -> list[dict]:
    """
    Fetch direct children of any row by its database id.
    Works at every level automatically:
      section id    → returns its subsections
      subsection id → returns its clauses
      clause id     → returns its sub-clauses
    Use as a fast drill-down after any query that returns an id field.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    sql = text("""
        SELECT
            id, section_number, section_title,
            subsection_number, clause_number, sub_clause_number,
            parent_section_id, parent_subsection_id, parent_clause_id,
            content
        FROM labor_acts_metadata
        CROSS JOIN labor_acts_chunks
        WHERE jurisdiction = :jurisdiction
          AND (
              parent_section_id    = :pid
           OR parent_subsection_id = :pid
           OR parent_clause_id     = :pid
          )
        ORDER BY
            subsection_number ASC,
            clause_number ASC,
            sub_clause_number ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {
            "jurisdiction": jurisdiction,
            "pid":          parent_id,
        }).mappings().all()
    return [dict(r) for r in rows]


# ============================================================
# SECTION 4 — UNIFIED TOOL REGISTRY
# get_available_tools() and handle_tool_call() are the only
# public interface. All callers (notebooks, agents, etc.)
# use these two functions exclusively.
# ============================================================

def get_available_tools() -> list[dict]:
    """
    Return the complete list of tool schemas for all registered tools:
      - search_legal_chunks_by_keyword
      - search_legal_chunks_by_vector
      - get_whole_section_by_section_number
      - list_sections_in_chapter
      - list_all_subsections_by_section
      - get_whole_subsection
      - get_children_by_id
    """
    return [
        
        # ---- Legal DB: keyword search ------------------------
        {
            "type": "function",
            "function": {
                "name": "search_legal_chunks_by_keyword",
                "description": (
                    "Search Bangladeshi legal act chunks by an exact keyword or phrase "
                    "using SQL LIKE matching across all 5 hierarchy levels "
                    "(section, subsection, clause, sub-clause). "
                    "Best for known legal terms: 'gratuity', 'retrenchment', "
                    "'maternity benefit', 'trade union'."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "keyword": {
                            "type": "string",
                            "description": ("The exact legal term or phrase to search for."
                                            "In case of searching for phrases, keep the phrase short limited to four words phrase at most."
                                            "Break the searching phrase into substrings, and then search for a specific substring of that phrasec, choosing the most important substring of that phrase,"
                                            "if the phrase you want to search for is too long or if you can not find a specific substring."
                                            )
                        },
                        "jurisdiction": {
                            "type": "string",
                            "description": "Jurisdiction filter. Default: 'Bangladesh'.",
                            "default": "Bangladesh"
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Maximum rows to return. Default: 10.",
                            "default": 10
                        }
                    },
                    "required": ["keyword"]
                }
            }
        },

        # ---- Legal DB: vector search -------------------------
        {
            "type": "function",
            "function": {
                "name": "search_legal_chunks_by_vector",
                "description": (
                    "Semantic similarity search over the Bangladesh Labour Act using "
                    "vector embeddings (TiDB VEC_COSINE_DISTANCE). "
                    "Best for natural-language questions where the exact legal term "
                    "is unknown: 'penalty for employing a child', "
                    "'how many days of maternity leave'. "
                    "Optionally scope the search to a specific chapter, section, or "
                    "subsection using the metadata filter parameters; this is useful "
                    "when the user asks about a topic within a known part of the act, "
                    "e.g. 'maternity benefits in Chapter VI' or "
                    "'leave rules under Section 117'."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Natural language legal question or topic."
                        },
                        "jurisdiction": {
                            "type": "string",
                            "description": "Jurisdiction filter. Default: 'Bangladesh'.",
                            "default": "Bangladesh"
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Maximum results to return. Default: 5.",
                            "default": 5
                        },
                        "chapter_number": {
                            "type": "string",
                            "description": (
                                "Optional. Restrict search to a specific chapter. Use only when you know the relevant chapter from a previous vector search."
                                "Must be a Roman numeral: 'I', 'II', 'XIV', 'XVIA'. "
                                "Do NOT include the word 'Chapter'."
                            )
                        },
                        "section_number": {
                            "type": "string",
                            "description": (
                                "Optional. Restrict search to a specific section. Use only when you know the relevant section_number from a previous vector search."
                                "Examples: '14', '3A', '263A'. "
                                "Do NOT include the word 'Section'."
                            )
                        },
                        "subsection_number": {
                            "type": "string",
                            "description": (
                                "Optional. Restrict search to a specific subsection from a specific section. Use only when you know the relevant sub-section belonging to a specific section, from a previous vector search."
                                "Must include parentheses: '(1)', '(2)', '(1A)'. "
                                "Requires section_number to be meaningful."
                            )
                        }
                    },
                    "required": ["query"]
                }
            }
        },

        # ---- Legal DB: full section with all descendants -----
        {
            "type": "function",
            "function": {
                "name": "get_whole_section_by_section_number",
                "description": (
                    "Fetch the full text of a specific section AND all its descendants "
                    "(subsections, clauses, sub-clauses) in correct reading order. "
                    "Use when the user cites a specific section number: "
                    "'Section 3A', 'Section 54', 'Section 263A'."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "section_number": {
                            "type": "string",
                            "description": (
                                "Section number as in the act: '3', '3A', '54', '263A'. "
                                "Do NOT include the word 'Section'."
                            )
                        },
                        "act_name": {
                            "type": "string",
                            "description": "Optional partial act name to disambiguate."
                        },
                        "jurisdiction": {
                            "type": "string",
                            "description": "Jurisdiction filter. Default: 'Bangladesh'.",
                            "default": "Bangladesh"
                        }
                    },
                    "required": ["section_number"]
                }
            }
        },

        # ---- Legal DB: chapter table of contents -------------
        {
            "type": "function",
            "function": {
                "name": "list_sections_in_chapter",
                "description": (
                    "List all top-level sections (not subsections or clauses) in a "
                    "chapter as a table of contents. Use when the user asks what a "
                    "chapter covers or wants to browse before reading a specific section. "
                    "chapter_number must be a Roman numeral: 'I', 'II', 'XIV', 'XVIA'."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "chapter_number": {
                            "type": "string",
                            "description": (
                                "Roman numeral chapter number: 'I', 'II', 'XIV', 'XVIA'. "
                                "Do NOT include the word 'Chapter'."
                            )
                        },
                        "act_name": {
                            "type": "string",
                            "description": "Optional partial act name to disambiguate."
                        },
                        "jurisdiction": {
                            "type": "string",
                            "description": "Jurisdiction filter. Default: 'Bangladesh'.",
                            "default": "Bangladesh"
                        }
                    },
                    "required": ["chapter_number"]
                }
            }
        },

        # ---- Legal DB: list subsections of a section ---------
        {
            "type": "function",
            "function": {
                "name": "list_all_subsections_by_section",
                "description": (
                    "List all subsections of a specific section number, e.g. "
                    "subsections (1),(2),(3),(1A) of Section 14. "
                    "Returns subsection-level rows only, not their child clauses. "
                    "Use to browse subdivisions before reading one subsection."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "section_number": {
                            "type": "string",
                            "description": "Section number e.g. '14', '3A'."
                        },
                        "act_name": {
                            "type": "string",
                            "description": "Optional partial act name to disambiguate."
                        },
                        "jurisdiction": {
                            "type": "string",
                            "description": "Jurisdiction filter. Default: 'Bangladesh'.",
                            "default": "Bangladesh"
                        }
                    },
                    "required": ["section_number"]
                }
            }
        },

        # ---- Legal DB: one subsection + its clauses ----------
        {
            "type": "function",
            "function": {
                "name": "get_whole_subsection",
                "description": (
                    "Fetch one specific subsection and all its child clauses and "
                    "sub-clauses in reading order. "
                    "Use when the user asks about a specific subsection: "
                    "'Section 14(2)' → section_number='14', subsection_number='(2)'. "
                    "subsection_number must include parentheses: '(1)', '(1A)', '(2A)'."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "section_number": {
                            "type": "string",
                            "description": "Section number e.g. '14', '3A'."
                        },
                        "subsection_number": {
                            "type": "string",
                            "description": (
                                "Subsection label with parentheses: '(1)', '(2)', '(1A)'. "
                                "Do NOT omit the parentheses."
                            )
                        },
                        "act_name": {
                            "type": "string",
                            "description": "Optional partial act name to disambiguate."
                        },
                        "jurisdiction": {
                            "type": "string",
                            "description": "Jurisdiction filter. Default: 'Bangladesh'.",
                            "default": "Bangladesh"
                        }
                    },
                    "required": ["section_number", "subsection_number"]
                }
            }
        },

        # ---- Legal DB: children of any row by id -------------
        {
            "type": "function",
            "function": {
                "name": "get_children_by_id",
                "description": (
                    "Fetch the direct children of any row using its database id. "
                    "Works at every level: "
                    "section id → subsections; "
                    "subsection id → clauses (a),(b),(c); "
                    "clause id → sub-clauses (i),(ii),(iii). "
                    "Use as a fast drill-down after any query that returns an id or parent id;"
                    "i.e., to get get all clauses under a specific section/subsection(parent) by its id, or to get get all sub-clauses under a specific clause(parent) by its id. You can also get the id of clause indirectly from the parent_clause_id of a specific subclause if you want to see all the subclauses under that specific clause."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "parent_id": {
                            "type": "integer",
                            "description": "The 'id' field or parent_id field from a previous query result."
                        },
                        "jurisdiction": {
                            "type": "string",
                            "description": "Jurisdiction filter. Default: 'Bangladesh'.",
                            "default": "Bangladesh"
                        }
                    },
                    "required": ["parent_id"]
                }
            }
        },

    ]


# ---- Master dispatch map ------------------------------------
_TOOLS_MAP = {
    "search_legal_chunks_by_keyword":   search_legal_chunks_by_keyword,
    "search_legal_chunks_by_vector":    search_legal_chunks_by_vector,
    "get_whole_section_by_section_number":            get_whole_section_by_section_number,
    "list_sections_in_chapter":         list_sections_in_chapter,
    "list_all_subsections_by_section":       list_all_subsections_by_section,
    "get_whole_subsection":                   get_whole_subsection,
    "get_children_by_id":               get_children_by_id,
}


def handle_tool_call(tool_call) -> any:
    """
    Dispatch a tool_call object (as returned by Groq / aisuite) to the
    correct Python function and return the raw result.

    Raises KeyError if tool_call.function.name is not registered.
    Raises any exception the underlying function raises (callers should
    wrap in try/except and serialise the error for the LLM).
    """
    function_name = tool_call.function.name
    arguments     = json.loads(tool_call.function.arguments)

    if function_name not in _TOOLS_MAP:
        raise KeyError(
            f"Unknown tool '{function_name}'. "
            f"Available: {list(_TOOLS_MAP.keys())}"
        )

    return _TOOLS_MAP[function_name](**arguments)


def create_tool_response_message(tool_call, tool_result) -> dict:
    """
    Build the 'tool' role message dict required by the Groq/OpenAI API
    to pass a tool result back into the conversation.
    """
    return {
        "role":         "tool",
        "tool_call_id": tool_call.id,
        "name":         tool_call.function.name,
        "content":      json.dumps(tool_result, default=str),
    }