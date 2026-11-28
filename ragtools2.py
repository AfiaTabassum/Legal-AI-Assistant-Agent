# ragtool2.py
# ============================================================
# Tool registry for the Rules of Business, 1996 legal database.
#
# Mirrors the structure of ragtools.py (Bangladesh Labour Act)
# but targets the split-schema tables:
#   rules_of_business_metadata  CROSS JOIN  rules_of_business_chunks
#
# Schema summary (from parser notebook):
#
#   rules_of_business_metadata  (1 row — document-level constants)
#     legislation_name TEXT
#     source_pdf       TEXT
#     jurisdiction     VARCHAR(100)              ← filter column lives HERE
#     document_type    VARCHAR(100)
#
#   rules_of_business_chunks    (N rows — one per parsed chunk)
#     id                   BIGINT PK AUTO_INCREMENT
#     chapter_number       VARCHAR(20)
#     chapter_title        TEXT
#     rule_number          VARCHAR(20)
#     rule_title           TEXT
#     subrule_number       VARCHAR(20)   ← (1),(2),(1A)  numeric/digit+letter
#     clause_number        VARCHAR(20)   ← (i),(ii),(iii) Roman numerals
#     sub_clause_number    VARCHAR(20)   ← (a),(b),(cc)   pure alphabetic
#     parent_rule_id       BIGINT
#     parent_subrule_id    BIGINT
#     parent_clause_id     BIGINT
#     content              LONGTEXT
#     effective_date       DATE
#     amendment_number     VARCHAR(100)
#     embedding            VECTOR(384)
#
# HIERARCHY (Rules of Business — DIFFERENT from Labour Act):
#   Act → Chapter → Rule → Sub-rule → Clause → Sub-clause
#   Sub-rule : (1),(2),(1A)   — numeric / digit+letter
#   Clause   : (i),(ii),(iii) — Roman numerals
#   Sub-clause: (a),(b),(cc)  — pure alphabetic, non-Roman
#
#   NOTE: In the Labour Act the Roman-numeral level is sub_clause
#   and the alpha level is clause.  Here it is the OPPOSITE.
#
# KEY DIFFERENCES vs ragtools.py:
#   1. Tables: rules_of_business_metadata / rules_of_business_chunks
#   2. jurisdiction, legislation_name, source_pdf, document_type are in
#      metadata only — no column-name conflicts with chunks exist.
#   3. rules_of_business_metadata has NO id column — id belongs to
#      rules_of_business_chunks only; no aliasing needed.
#   4. chunks has effective_date and amendment_number columns.
#   5. chapter_number is a Roman numeral (I, II, III … V) not Arabic.
#   6. Column renames vs original schema:
#        metadata : act_name          → legislation_name
#        chunks   : section_number    → rule_number
#                   section_title     → rule_title
#                   subsection_number → subrule_number
#                   parent_section_id → parent_rule_id
#                   parent_subsection_id → parent_subrule_id
#   7. Tool descriptions updated for Rules of Business subject matter.
#
# Public interface (identical shape to ragtools.py):
#   get_available_tools() → list[dict]
#   handle_tool_call(tool_call) → any
#   create_tool_response_message(tool_call, tool_result) → dict
# ============================================================

import os
import json
import requests
from embeddingModelLoader import EMBED_MODEL

from dotenv import load_dotenv
load_dotenv()


# ============================================================
# LEGAL DB SETUP
# ============================================================

from sqlalchemy import create_engine, text
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# --- Connection config --------------------------------------
_TIDB_HOST     = "gateway01.ap-southeast-1.prod.alicloud.tidbcloud.com"
_TIDB_PORT     = 4000
_TIDB_USER     = "2ZX15WxTVw3hCwc.root"
_TIDB_PASSWORD = os.environ[TIDB_PASSWORD]
_TIDB_DATABASE = "legal_db"
_SSL_CA_PATH   = r"C:\Users\HP\Downloads\Capstone\Capstone notebook project file\path_to_ca\isrgrootx1.pem"

_EMBED_MODEL_NAME     = "BAAI/bge-small-en-v1.5"
_DEFAULT_JURISDICTION = "Bangladesh"

# Module-level singletons
_engine      = None
_embed_model = None
_legal_db_ok = False


def _init_legal_db() -> None:
    """
    Create the SQLAlchemy engine and load the embedding model.
    Called automatically at module import time.
    Sets _legal_db_ok = True on success; all query functions
    guard themselves so callers get a clean error dict instead
    of an unhandled exception when the DB is unavailable.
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
            total = conn.execute(
                text("SELECT COUNT(*) FROM rules_of_business_chunks")
            ).scalar()
            meta = conn.execute(
                text("SELECT legislation_name, jurisdiction FROM rules_of_business_metadata LIMIT 1")
            ).mappings().fetchone()

        print(f"[ragtool2.py] TiDB OK — rules_of_business_chunks has {total:,} rows.")
        print(f"[ragtool2.py] Metadata: legislation='{meta['legislation_name']}', jurisdiction='{meta['jurisdiction']}'.")

        _embed_model = EMBED_MODEL
        print(f"[ragtool2.py] Embedding model loaded: {_EMBED_MODEL_NAME}")

        _legal_db_ok = True

    except Exception as e:
        print(f"[ragtool2.py] WARNING: Legal DB init failed — legal tools disabled. Error: {e}")
        _legal_db_ok = False


_init_legal_db()


# ============================================================
# QUERY FUNCTIONS
# ============================================================
#
# No column-name conflicts exist between the two tables:
#   rules_of_business_metadata has no id column.
# Table aliases (m/c) and column aliases (metadata_id/chunk_id)
# are therefore not needed — plain unqualified or table-name-
# qualified column names work without ambiguity.
#
# Common SELECT columns across all queries:
#   legislation_name, source_pdf, jurisdiction, document_type   ← from metadata
#   id, chapter_number, chapter_title,                          ← from chunks
#   rule_number, rule_title,
#   subrule_number, clause_number, sub_clause_number,
#   parent_rule_id, parent_subrule_id, parent_clause_id,
#   content, effective_date, amendment_number
# ============================================================


def search_rob_chunks_by_keyword(
    keyword: str,
    jurisdiction: str = _DEFAULT_JURISDICTION,
    limit: int = 10
) -> list[dict]:
    """
    Full-text LIKE search across all text columns of rules_of_business_chunks
    and rules_of_business_metadata (case-insensitive via LOWER()).
    Best for known terms or phrases from the Rules of Business:
    'Cabinet', 'Prime Minister', 'Finance Division', 'Secretariat',
    'Attached Department', 'inter-ministerial', 'Allocation of Business'.
    Returns rows in document insertion order (id ASC).
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    sql = text("""
        SELECT
            legislation_name, source_pdf, jurisdiction, document_type,
            id,
            chapter_number, chapter_title,
            rule_number, rule_title,
            subrule_number, clause_number, sub_clause_number,
            content, effective_date, amendment_number
        FROM rules_of_business_metadata
        CROSS JOIN rules_of_business_chunks
        WHERE jurisdiction = :jurisdiction
          AND (
              LOWER(content)            LIKE :kw
           OR LOWER(chapter_number)     LIKE :kw
           OR LOWER(chapter_title)      LIKE :kw
           OR LOWER(rule_number)        LIKE :kw
           OR LOWER(subrule_number)     LIKE :kw
           OR LOWER(clause_number)      LIKE :kw
           OR LOWER(sub_clause_number)  LIKE :kw
           OR LOWER(amendment_number)   LIKE :kw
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


def search_rob_chunks_by_vector(
    query: str,
    jurisdiction: str = _DEFAULT_JURISDICTION,
    limit: int = 5,
    chapter_number: str | None = None,
    rule_number: str | None = None,
    subrule_number: str | None = None,
) -> list[dict]:
    """
    Semantic ANN search using TiDB VEC_COSINE_DISTANCE over the
    Rules of Business chunks. Results ordered closest-first.
    Best for natural-language questions where the exact rule number
    is unknown:
    'how are Cabinet decisions recorded',
    'who can authenticate orders in the name of the President',
    'what happens when ministers disagree'.

    Optional metadata filters narrow the search scope:
      chapter_number — Roman numeral e.g. 'I', 'III', 'V'
      rule_number    — e.g. '10', '3A', '31A'
      subrule_number — with parentheses e.g. '(1)', '(2A)'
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
    if rule_number is not None:
        extra_filters += " AND rule_number = :rule_number"
        params["rule_number"] = rule_number
    if subrule_number is not None:
        extra_filters += " AND subrule_number = :subrule_number"
        params["subrule_number"] = subrule_number

    sql = text(f"""
        SELECT
            legislation_name, source_pdf, jurisdiction, document_type,
            id,
            chapter_number, chapter_title,
            rule_number, rule_title,
            subrule_number, clause_number, sub_clause_number,
            content, effective_date, amendment_number,
            VEC_COSINE_DISTANCE(embedding, :vec) AS similarity_distance
        FROM rules_of_business_metadata
        CROSS JOIN rules_of_business_chunks
        WHERE jurisdiction = :jurisdiction
        {extra_filters}
        ORDER BY similarity_distance ASC
        LIMIT :limit
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, params).mappings().all()
    return [dict(r) for r in rows]


def get_whole_rob_rule_by_rule_number(
    rule_number: str,
    jurisdiction: str = _DEFAULT_JURISDICTION
) -> list[dict]:
    """
    Fetch a rule and ALL its descendants (sub-rules, clauses,
    sub-clauses) in correct reading order.
    Handles plain ('3') and alphanumeric suffixed ('3A', '14A', '31A').
    Use when the user cites a specific rule: 'Rule 4', 'Rule 13',
    'Rule 21', '31A'.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    sql = text("""
        SELECT
            legislation_name, source_pdf, jurisdiction, document_type,
            id,
            chapter_number, chapter_title,
            rule_number, rule_title,
            subrule_number, clause_number, sub_clause_number,
            parent_rule_id, parent_subrule_id, parent_clause_id,
            content, effective_date, amendment_number
        FROM rules_of_business_metadata
        CROSS JOIN rules_of_business_chunks
        WHERE jurisdiction = :jurisdiction
          AND rule_number = :rule_number
        ORDER BY
            subrule_number IS NULL DESC,
            subrule_number ASC,
            clause_number IS NULL DESC,
            clause_number ASC,
            sub_clause_number IS NULL DESC,
            sub_clause_number ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {
            "jurisdiction": jurisdiction,
            "rule_number":  rule_number,
        }).mappings().all()
    return [dict(r) for r in rows]


def list_rob_rules_in_chapter(
    chapter_number: str,
    jurisdiction: str = _DEFAULT_JURISDICTION
) -> list[dict]:
    """
    List all top-level rule rows in a chapter (table of contents view).
    Returns only true rule rows — no sub-rules, clauses or
    sub-clauses. chapter_number must be a Roman numeral: 'I', 'II', 'III',
    'IV', 'V' (the Rules of Business has 5 chapters).
    Use when the user asks what a chapter covers or wants to browse
    before reading a specific rule.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    sql = text("""
        SELECT
            legislation_name, source_pdf, jurisdiction, document_type,
            id,
            chapter_number, chapter_title,
            rule_number, rule_title,
            effective_date, amendment_number
        FROM rules_of_business_metadata
        CROSS JOIN rules_of_business_chunks
        WHERE jurisdiction = :jurisdiction
          AND chapter_number  = :chapter_number
          AND subrule_number  IS NULL
          AND clause_number   IS NULL
          AND sub_clause_number IS NULL
          AND rule_number     IS NOT NULL
        ORDER BY CAST(rule_number AS UNSIGNED) ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {
            "jurisdiction":   jurisdiction,
            "chapter_number": chapter_number,
        }).mappings().all()
    return [dict(r) for r in rows]


def list_rob_subrules_by_rule(
    rule_number: str,
    jurisdiction: str = _DEFAULT_JURISDICTION
) -> list[dict]:
    """
    List all sub-rules of a given rule.
    Returns sub-rule-level rows only
    (subrule_number IS NOT NULL, clause_number IS NULL).
    In the Rules of Business, sub-rules carry numeric or
    digit+letter labels: (1), (2), (1A).
    Use to browse subdivisions of a rule before reading one
    specific sub-rule.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    sql = text("""
        SELECT
            legislation_name, source_pdf, jurisdiction, document_type,
            id,
            rule_number, rule_title,
            subrule_number, parent_rule_id,
            content, effective_date, amendment_number
        FROM rules_of_business_metadata
        CROSS JOIN rules_of_business_chunks
        WHERE jurisdiction = :jurisdiction
          AND rule_number    = :rule_number
          AND subrule_number IS NOT NULL
          AND clause_number  IS NULL
        ORDER BY subrule_number ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {
            "jurisdiction": jurisdiction,
            "rule_number":  rule_number,
        }).mappings().all()
    return [dict(r) for r in rows]


def get_whole_rob_subrule(
    rule_number: str,
    subrule_number: str,
    jurisdiction: str = _DEFAULT_JURISDICTION
) -> list[dict]:
    """
    Fetch one specific sub-rule and all its child clauses and
    sub-clauses in reading order.
    In the Rules of Business:
      Sub-rule labels  : (1), (2), (1A)  — numeric / digit+letter
      Clause labels    : (i), (ii), (iii) — Roman numerals
      Sub-clause labels: (a), (b), (cc)  — pure alphabetic
    subrule_number must include parentheses: '(1)', '(2)', '(1A)'.
    Example: 'Rule 4(i)' is actually Rule 4, Clause (i) under
    the un-numbered body — use get_whole_rob_rule_by_rule_number('4') instead.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    sql = text("""
        SELECT
            legislation_name, source_pdf, jurisdiction, document_type,
            id,
            rule_number, rule_title,
            subrule_number, clause_number, sub_clause_number,
            parent_rule_id, parent_subrule_id, parent_clause_id,
            content, effective_date, amendment_number
        FROM rules_of_business_metadata
        CROSS JOIN rules_of_business_chunks
        WHERE jurisdiction = :jurisdiction
          AND rule_number    = :rule_number
          AND subrule_number = :subrule_number
        ORDER BY
            clause_number IS NULL DESC,
            clause_number ASC,
            sub_clause_number IS NULL DESC,
            sub_clause_number ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {
            "jurisdiction":  jurisdiction,
            "rule_number":   rule_number,
            "subrule_number": subrule_number,
        }).mappings().all()
    return [dict(r) for r in rows]


def get_rob_children_by_id(
    parent_id: int,
    jurisdiction: str = _DEFAULT_JURISDICTION
) -> list[dict]:
    """
    Fetch direct children of any chunk row by its id.
    Works at every level automatically:
      rule id    → returns its sub-rules
      subrule id → returns its clauses  (Roman: (i),(ii))
      clause id  → returns its sub-clauses  (alpha: (a),(b))
    Use as a fast drill-down after any query that returns an id field.
    parent_id must be the value from the 'id' field of a previous result.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    sql = text("""
        SELECT
            legislation_name, source_pdf, jurisdiction, document_type,
            id,
            rule_number, rule_title,
            subrule_number, clause_number, sub_clause_number,
            parent_rule_id, parent_subrule_id, parent_clause_id,
            content, effective_date, amendment_number
        FROM rules_of_business_metadata
        CROSS JOIN rules_of_business_chunks
        WHERE jurisdiction = :jurisdiction
          AND (
              parent_rule_id    = :pid
           OR parent_subrule_id = :pid
           OR parent_clause_id  = :pid
          )
        ORDER BY
            subrule_number ASC,
            clause_number ASC,
            sub_clause_number ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {
            "jurisdiction": jurisdiction,
            "pid":          parent_id,
        }).mappings().all()
    return [dict(r) for r in rows]


def list_rob_chapters(
    jurisdiction: str = _DEFAULT_JURISDICTION
) -> list[dict]:
    """
    List all chapters in the Rules of Business with their titles and
    the count of top-level rules each chapter contains.
    Use as the first step when the user asks a broad question about
    the structure of the Rules of Business, or to determine which
    chapter to explore before calling list_rob_rules_in_chapter.
    The Rules of Business, 1996 has 5 chapters:
      I   — General
      II  — Reference to the President and the Prime Minister
      III — Inter-Ministerial Consultation
      IV  — Procedure for the Meeting of the Cabinet
      V   — Miscellaneous Provisions
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    sql = text("""
        SELECT
            chapter_number,
            chapter_title,
            COUNT(DISTINCT rule_number) AS rule_count
        FROM rules_of_business_metadata
        CROSS JOIN rules_of_business_chunks
        WHERE jurisdiction = :jurisdiction
          AND chapter_number  IS NOT NULL
          AND rule_number     IS NOT NULL
          AND subrule_number  IS NULL
          AND clause_number   IS NULL
          AND sub_clause_number IS NULL
        GROUP BY chapter_number, chapter_title
        ORDER BY chapter_number ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {"jurisdiction": jurisdiction}).mappings().all()
    return [dict(r) for r in rows]


# ============================================================
# UNIFIED TOOL REGISTRY
# ============================================================

def get_available_tools() -> list[dict]:
    """
    Return the complete list of tool schemas for all registered tools:
      - search_rob_chunks_by_keyword
      - search_rob_chunks_by_vector
      - get_whole_rob_rule_by_rule_number
      - list_rob_rules_in_chapter
      - list_rob_subrules_by_rule
      - get_whole_rob_subrule
      - get_rob_children_by_id
      - list_rob_chapters
    """
    return [

        # ---- Keyword search ----------------------------------
        {
            "type": "function",
            "function": {
                "name": "search_rob_chunks_by_keyword",
                "description": (
                    "Search Bangladeshi Rules of Business chunks by an exact keyword or phrase "
                    "using SQL LIKE matching across all hierarchy levels "
                    "(rule, sub-rule, clause, sub-clause). "
                    "Best for known legal terms: 'Cabinet', 'Prime Minister', "
                    "'Finance Division', 'Secretariat', 'Attached Department', "
                    "'Allocation of Business', 'inter-ministerial consultation'."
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

        # ---- Vector / semantic search ------------------------
        {
            "type": "function",
            "function": {
                "name": "search_rob_chunks_by_vector",
                "description": (
                    "Semantic similarity search over the Rules of Business, 1996 using "
                    "vector embeddings (TiDB VEC_COSINE_DISTANCE). "
                    "Best for natural-language questions where the exact rule number "
                    "is unknown: 'how are Cabinet decisions recorded', "
                    "'who can authenticate orders in the name of the President', "
                    "'what happens when ministers cannot agree', "
                    "'procedure for submitting cases to the Prime Minister'. "
                    "Optionally scope the search to a specific chapter, rule, or "
                    "sub-rule using the metadata filter parameters; this is useful "
                    "when the user asks about a topic within a known part of the rules, "
                    "e.g. 'Cabinet procedures in Chapter IV' or "
                    "'authentication requirements under Rule 4'."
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
                                "Must be a Roman numeral: 'I', 'II', 'III', 'IV', 'V'. "
                                "Do NOT include the word 'Chapter'."
                            )
                        },
                        "rule_number": {
                            "type": "string",
                            "description": (
                                "Optional. Restrict search to a specific rule. Use only when you know the relevant rule_number from a previous vector search."
                                "Examples: '4', '13', '14A', '31A'. "
                                "Do NOT include the word 'Rule'."
                            )
                        },
                        "subrule_number": {
                            "type": "string",
                            "description": (
                                "Optional. Restrict search to a specific sub-rule. Use only when you know the relevant sub-rule belonging to a specific section, from a previous vector search."
                                "Must include parentheses: '(1)', '(2)', '(1A)'. "
                                "Requires rule_number to be meaningful."
                            )
                        }
                    },
                    "required": ["query"]
                }
            }
        },

        # ---- Full rule + all descendants ---------------------
        {
            "type": "function",
            "function": {
                "name": "get_whole_rob_rule_by_rule_number",
                "description": (
                    "Fetch the full text of a specific rule AND all its descendants "
                    "(sub-rules, clauses, sub-clauses) in correct reading order. "
                    "Use when the user cites a specific rule number: "
                    "'Rule 4', 'Rule 13', 'Rule 21', 'Rule 31A', '14A'."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "rule_number": {
                            "type": "string",
                            "description": (
                                "Rule number as in the rules: '4', '13', '14A', '31A'. "
                                "Do NOT include the word 'Rule'."
                            )
                        },
                        "jurisdiction": {
                            "type": "string",
                            "description": "Jurisdiction filter. Default: 'Bangladesh'.",
                            "default": "Bangladesh"
                        }
                    },
                    "required": ["rule_number"]
                }
            }
        },

        # ---- Chapter table of contents -----------------------
        {
            "type": "function",
            "function": {
                "name": "list_rob_rules_in_chapter",
                "description": (
                    "List all top-level rules (not sub-rules or clauses) in a "
                    "chapter as a table of contents. Use when the user asks what a "
                    "chapter covers or if a chapter covers a specific thing, or wants to browse before reading a specific rule. "
                    "chapter_number must be a Roman numeral: 'I', 'II', 'III', 'IV', 'V'."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "chapter_number": {
                            "type": "string",
                            "description": (
                                "Roman numeral chapter number: 'I', 'II', 'III', 'IV', 'V'. "
                                "Do NOT include the word 'Chapter'."
                            )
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

        # ---- List sub-rules of a rule ------------------------
        {
            "type": "function",
            "function": {
                "name": "list_rob_subrules_by_rule",
                "description": (
                    "List all sub-rules of a specific rule number, e.g. "
                    "sub-rules (1),(2),(3),(1A) of Rule 10. "
                    "Returns sub-rule-level rows only, not their child clauses. "
                    "Use to browse subdivisions before reading one sub-rule."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "rule_number": {
                            "type": "string",
                            "description": "Rule number e.g. '10', '13', '3A'."
                        },
                        "jurisdiction": {
                            "type": "string",
                            "description": "Jurisdiction filter. Default: 'Bangladesh'.",
                            "default": "Bangladesh"
                        }
                    },
                    "required": ["rule_number"]
                }
            }
        },

        # ---- One sub-rule + its clauses ----------------------
        {
            "type": "function",
            "function": {
                "name": "get_whole_rob_subrule",
                "description": (
                    "Fetch one specific sub-rule and all its child clauses and "
                    "sub-clauses in reading order. "
                    "Use when the user asks about a specific sub-rule: "
                    "'Rule 10(2)' → rule_number='10', subrule_number='(2)'. "
                    "subrule_number must include parentheses: '(1)', '(2)', '(1A)'."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "rule_number": {
                            "type": "string",
                            "description": "Rule number e.g. '10', '13', '3A'."
                        },
                        "subrule_number": {
                            "type": "string",
                            "description": (
                                "Sub-rule label with parentheses: '(1)', '(2)', '(1A)'. "
                                "Do NOT omit the parentheses."
                            )
                        },
                        "jurisdiction": {
                            "type": "string",
                            "description": "Jurisdiction filter. Default: 'Bangladesh'.",
                            "default": "Bangladesh"
                        }
                    },
                    "required": ["rule_number", "subrule_number"]
                }
            }
        },

        # ---- Drill-down by parent id -------------------------
        {
            "type": "function",
            "function": {
                "name": "get_rob_children_by_id",
                "description": (
                    "Fetch direct children of any row by its database id. "
                    "Works at every level automatically: "
                    "rule id → returns its sub-rules; "
                    "sub-rule id → returns its clauses; "
                    "clause id → returns its sub-clauses. "
                    "Use as a fast drill-down after any query that returns an id field or parent id field."
                    "i.e., to get get all clauses under a specific rule/subrule(parent) by its id, or to get get all sub-clauses under a specific clause(parent) by its id. You can also get the id of clause indirectly from the parent_clause_id of a specific subclause if you want to see all the subclauses under that specific clause."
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

        # ---- Chapter overview --------------------------------
        {
            "type": "function",
            "function": {
                "name": "list_rob_chapters",
                "description": (
                    "List all chapters in the Rules of Business, 1996 with their "
                    "titles and the count of top-level rules each chapter contains. "
                    "Use when the user asks a broad structural question or wants an "
                    "overview of the document before drilling into a specific chapter."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "jurisdiction": {
                            "type": "string",
                            "description": "Jurisdiction filter. Default: 'Bangladesh'.",
                            "default": "Bangladesh"
                        }
                    },
                    "required": []
                }
            }
        },

    ]


# ---- Master dispatch map ------------------------------------
_TOOLS_MAP = {
    "search_rob_chunks_by_keyword": search_rob_chunks_by_keyword,
    "search_rob_chunks_by_vector":  search_rob_chunks_by_vector,
    "get_whole_rob_rule_by_rule_number":       get_whole_rob_rule_by_rule_number,
    "list_rob_rules_in_chapter":    list_rob_rules_in_chapter,
    "list_rob_subrules_by_rule":     list_rob_subrules_by_rule,
    "get_whole_rob_subrule":              get_whole_rob_subrule,
    "get_rob_children_by_id":       get_rob_children_by_id,
    "list_rob_chapters":            list_rob_chapters,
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