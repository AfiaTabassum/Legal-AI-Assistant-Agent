# ragtools3.py
# ============================================================
# Tool registry for the Bangladesh Penal Code, 1860 legal database.
#
# Mirrors the structure of ragtools2.py (Rules of Business)
# but targets the split-schema tables:
#   penal_code_metadata  CROSS JOIN  penal_code_chunks
#
# Schema summary (from parser notebook, with post-creation rename):
#
#   penal_code_metadata  (1 row — document-level constants)
#     act_name       TEXT         
#     source_pdf     TEXT
#     jurisdiction   VARCHAR(100)              ← filter column lives HERE
#     document_type  VARCHAR(100)
#
#   penal_code_chunks    (N rows — one per parsed chunk)
#     id                   BIGINT PK AUTO_INCREMENT
#     chapter_number       VARCHAR(20)   'I', 'IXA', 'VA' …
#     chapter_title        TEXT
#     section_number       VARCHAR(30)   '1', '3A', '171-I', NULL
#     section_title        TEXT
#     chunk_type           VARCHAR(20)   'section' | 'explanation' | 'exception'
#     explanation_number   INT           1, 2, … or NULL
#     exception_number     INT           1, 2, … or NULL
#     parent_section_id    BIGINT        FK → id of the parent section chunk
#     content              LONGTEXT
#     marginal_note        TEXT          stored but excluded from embeddings
#     is_omitted           BOOLEAN       omitted/repealed sections flagged True
#     effective_date       DATE
#     amendment_number     VARCHAR(100)
#     embedding            VECTOR(384)
#
# HIERARCHY (Bangladesh Penal Code, 1860):
#   Act → Chapter → Section → Explanation | Exception
#   chapter_number : Roman + letter suffixes — I, IXA, VA …
#   section_number : integer, digit+letter, or hyphenated — 1, 3A, 171-I
#   explanation_number : INT (1, 2, …) — Explanation.- / Explanation 1.-
#   exception_number   : INT (1, 2, …) — Exception.- / First Exception.-
#
# KEY NOTES:
#   1. Tables: penal_code_metadata / penal_code_chunks
#   2. No overlapping column names between the two tables —
#      NO alias names needed in queries.
#   3. penal_code_metadata has NO id column — id belongs to
#      penal_code_chunks only; no aliasing needed.
#   4. chunk_type distinguishes 'section', 'explanation', 'exception'.
#   5. marginal_note is stored per chunk but excluded from embeddings.
#   6. is_omitted = TRUE marks repealed / omitted sections.
#   7. Column rename history:
#        metadata : act_name → code_name (briefly) → act_name (current)
#
# Public interface (identical shape to ragtools2.py):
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
                text("SELECT COUNT(*) FROM penal_code_chunks")
            ).scalar()
            meta = conn.execute(
                text("SELECT act_name, jurisdiction FROM penal_code_metadata LIMIT 1")
            ).mappings().fetchone()

        print(f"[ragtools3.py] TiDB OK — penal_code_chunks has {total:,} rows.")
        print(f"[ragtools3.py] Metadata: act_name='{meta['act_name']}', jurisdiction='{meta['jurisdiction']}'.")

        _embed_model = EMBED_MODEL
        print(f"[ragtools3.py] Embedding model loaded: {_EMBED_MODEL_NAME}")

        _legal_db_ok = True

    except Exception as e:
        print(f"[ragtools3.py] WARNING: Legal DB init failed — legal tools disabled. Error: {e}")
        _legal_db_ok = False


_init_legal_db()


# ============================================================
# QUERY FUNCTIONS
# ============================================================
#
# No column-name conflicts exist between the two tables:
#   penal_code_metadata has no id column.
# Table aliases and column aliases are therefore not needed —
# plain unqualified column names work without ambiguity.
#
# Common SELECT columns across all queries:
#   act_name, source_pdf, jurisdiction, document_type        ← from metadata
#   id, chapter_number, chapter_title,                       ← from chunks
#   section_number, section_title,
#   chunk_type, explanation_number, exception_number,
#   parent_section_id,
#   content, marginal_note, is_omitted,
#   effective_date, amendment_number
# ============================================================


def search_pc_chunks_by_keyword(
    keyword: str,
    jurisdiction: str = _DEFAULT_JURISDICTION,
    limit: int = 10
) -> list[dict]:
    """
    Full-text LIKE search across all text columns of penal_code_chunks
    and penal_code_metadata (case-insensitive via LOWER()).
    Best for known terms or phrases from the Penal Code:
    'murder', 'theft', 'culpable homicide', 'criminal conspiracy',
    'abetment', 'hurt', 'extortion', 'sedition', 'defamation'.
    Returns rows in document insertion order (id ASC).
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    sql = text("""
        SELECT
            act_name, source_pdf, jurisdiction, document_type,
            id,
            chapter_number, chapter_title,
            section_number, section_title,
            chunk_type, explanation_number, exception_number,
            parent_section_id,
            content, marginal_note, is_omitted,
            effective_date, amendment_number
        FROM penal_code_metadata
        CROSS JOIN penal_code_chunks
        WHERE jurisdiction = :jurisdiction
          AND (
              LOWER(content)          LIKE :kw
           OR LOWER(chapter_number)   LIKE :kw
           OR LOWER(chapter_title)    LIKE :kw
           OR LOWER(section_number)   LIKE :kw
           OR LOWER(section_title)    LIKE :kw
           OR LOWER(chunk_type)       LIKE :kw
           OR LOWER(marginal_note)    LIKE :kw
           OR LOWER(amendment_number) LIKE :kw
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


def search_pc_chunks_by_vector(
    query: str,
    jurisdiction: str = _DEFAULT_JURISDICTION,
    limit: int = 5,
    chapter_number: str | None = None,
    section_number: str | None = None,
) -> list[dict]:
    """
    Semantic ANN search using TiDB VEC_COSINE_DISTANCE over the
    Penal Code chunks. Results ordered closest-first.
    Best for natural-language questions where the exact section number
    is unknown:
    'what is the punishment for murder',
    'when is an act not an offence due to intoxication',
    'what constitutes abetment of a crime',
    'difference between culpable homicide and murder'.

    Optional metadata filters narrow the search scope:
      chapter_number — Roman numeral + optional letter suffix e.g. 'XVI', 'IXA', 'VA'
      section_number — e.g. '302', '3A', '171-I'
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

    sql = text(f"""
        SELECT
            act_name, source_pdf, jurisdiction, document_type,
            id,
            chapter_number, chapter_title,
            section_number, section_title,
            chunk_type, explanation_number, exception_number,
            parent_section_id,
            content, marginal_note, is_omitted,
            effective_date, amendment_number,
            VEC_COSINE_DISTANCE(embedding, :vec) AS similarity_distance
        FROM penal_code_metadata
        CROSS JOIN penal_code_chunks
        WHERE jurisdiction = :jurisdiction
        {extra_filters}
        ORDER BY similarity_distance ASC
        LIMIT :limit
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, params).mappings().all()
    return [dict(r) for r in rows]


def get_whole_pc_section_by_section_number(
    section_number: str,
    jurisdiction: str = _DEFAULT_JURISDICTION
) -> list[dict]:
    """
    Fetch a section and ALL its descendants (explanations and exceptions)
    in correct reading order.
    Handles plain ('302'), alphanumeric ('3A', '53A', '263A'),
    and hyphenated ('171-I') section numbers.
    Use when the user cites a specific section: 'Section 302',
    'Section 379', 'Section 420', '171-I'.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    sql = text("""
        SELECT
            act_name, source_pdf, jurisdiction, document_type,
            id,
            chapter_number, chapter_title,
            section_number, section_title,
            chunk_type, explanation_number, exception_number,
            parent_section_id,
            content, marginal_note, is_omitted,
            effective_date, amendment_number
        FROM penal_code_metadata
        CROSS JOIN penal_code_chunks
        WHERE jurisdiction = :jurisdiction
          AND section_number = :section_number
        ORDER BY
            chunk_type = 'section' DESC,
            explanation_number IS NULL DESC,
            explanation_number ASC,
            exception_number IS NULL DESC,
            exception_number ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {
            "jurisdiction":   jurisdiction,
            "section_number": section_number,
        }).mappings().all()
    return [dict(r) for r in rows]


def list_pc_sections_in_chapter(
    chapter_number: str,
    jurisdiction: str = _DEFAULT_JURISDICTION,
    include_omitted: bool = False
) -> list[dict]:
    """
    List all top-level section rows in a chapter (table of contents view).
    Returns only true section rows — no explanations or exceptions.
    chapter_number must be as stored: 'I', 'II', 'IXA', 'VA', 'XVI', 'XXI', etc.
    Use when the user asks what a chapter covers or wants to browse
    before reading a specific section.

    include_omitted:
        True                — return all sections, including omitted/repealed ones.
        False  (default)    — return only active (non-omitted) sections.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    omitted_clause = "" if include_omitted else "AND is_omitted = FALSE"

    sql = text(f"""
        SELECT
            act_name, source_pdf, jurisdiction, document_type,
            id,
            chapter_number, chapter_title,
            section_number, section_title,
            is_omitted, effective_date, amendment_number
        FROM penal_code_metadata
        CROSS JOIN penal_code_chunks
        WHERE jurisdiction = :jurisdiction
          AND chapter_number = :chapter_number
          AND chunk_type     = 'section'
          AND section_number IS NOT NULL
          {omitted_clause}
        ORDER BY id ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {
            "jurisdiction":  jurisdiction,
            "chapter_number": chapter_number,
        }).mappings().all()
    return [dict(r) for r in rows]


def list_omitted_sections(
    jurisdiction: str = _DEFAULT_JURISDICTION
) -> list[dict]:
    """
    List every omitted/repealed section across the entire Penal Code.
    Returns only top-level section rows where is_omitted = TRUE.
    Use when the user asks which sections have been omitted or repealed
    from the Bangladesh Penal Code, 1860 as a whole.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    sql = text("""
        SELECT
            act_name, source_pdf, jurisdiction, document_type,
            id,
            chapter_number, chapter_title,
            section_number, section_title,
            is_omitted, effective_date, amendment_number
        FROM penal_code_metadata
        CROSS JOIN penal_code_chunks
        WHERE jurisdiction  = :jurisdiction
          AND chunk_type     = 'section'
          AND section_number IS NOT NULL
          AND is_omitted     = TRUE
        ORDER BY id ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {"jurisdiction": jurisdiction}).mappings().all()
    return [dict(r) for r in rows]


def list_omitted_sections_by_chapter_number(
    chapter_number: str,
    jurisdiction: str = _DEFAULT_JURISDICTION
) -> list[dict]:
    """
    List all omitted/repealed sections within a specific chapter.
    Returns only top-level section rows where is_omitted = TRUE,
    scoped to the given chapter_number.
    chapter_number must be as stored: 'I', 'II', 'IXA', 'VA', 'XVI', 'XXI', etc.
    Use when the user asks which sections in a particular chapter
    have been omitted or repealed.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    sql = text("""
        SELECT
            act_name, source_pdf, jurisdiction, document_type,
            id,
            chapter_number, chapter_title,
            section_number, section_title,
            is_omitted, effective_date, amendment_number
        FROM penal_code_metadata
        CROSS JOIN penal_code_chunks
        WHERE jurisdiction  = :jurisdiction
          AND chapter_number = :chapter_number
          AND chunk_type     = 'section'
          AND section_number IS NOT NULL
          AND is_omitted     = TRUE
        ORDER BY id ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {
            "jurisdiction":   jurisdiction,
            "chapter_number": chapter_number,
        }).mappings().all()
    return [dict(r) for r in rows]


def get_pc_explanations_by_section_number(
    section_number: str,
    jurisdiction: str = _DEFAULT_JURISDICTION
) -> list[dict]:
    """
    List all Explanation blocks of a given section.
    Returns explanation-type rows only (chunk_type = 'explanation').
    Use when the user specifically asks about the explanations
    attached to a section: 'Explanation to Section 300',
    'explanations under Section 499'.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    sql = text("""
        SELECT
            act_name, source_pdf, jurisdiction, document_type,
            id,
            section_number, section_title,
            chunk_type, explanation_number,
            parent_section_id,
            content, marginal_note,
            effective_date, amendment_number
        FROM penal_code_metadata
        CROSS JOIN penal_code_chunks
        WHERE jurisdiction  = :jurisdiction
          AND section_number = :section_number
          AND chunk_type     = 'explanation'
        ORDER BY explanation_number ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {
            "jurisdiction":   jurisdiction,
            "section_number": section_number,
        }).mappings().all()
    return [dict(r) for r in rows]


def get_pc_exceptions_by_section_number(
    section_number: str,
    jurisdiction: str = _DEFAULT_JURISDICTION
) -> list[dict]:
    """
    List all Exception blocks of a given section.
    Returns exception-type rows only (chunk_type = 'exception').
    Use when the user specifically asks about the exceptions
    attached to a section: 'exceptions to Section 300',
    'General Exceptions under Section 499'.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    sql = text("""
        SELECT
            act_name, source_pdf, jurisdiction, document_type,
            id,
            section_number, section_title,
            chunk_type, exception_number,
            parent_section_id,
            content, marginal_note,
            effective_date, amendment_number
        FROM penal_code_metadata
        CROSS JOIN penal_code_chunks
        WHERE jurisdiction  = :jurisdiction
          AND section_number = :section_number
          AND chunk_type     = 'exception'
        ORDER BY exception_number ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {
            "jurisdiction":   jurisdiction,
            "section_number": section_number,
        }).mappings().all()
    return [dict(r) for r in rows]


def get_pc_children_by_id(
    parent_id: int,
    jurisdiction: str = _DEFAULT_JURISDICTION
) -> list[dict]:
    """
    Fetch direct children of any chunk row by its id.
    Works at every level automatically:
      section id → returns its explanations and exceptions
    Use as a fast drill-down after any query that returns an id field.
    parent_id must be the value from the 'id' field of a previous result.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    sql = text("""
        SELECT
            act_name, source_pdf, jurisdiction, document_type,
            id,
            section_number, section_title,
            chunk_type, explanation_number, exception_number,
            parent_section_id,
            content, marginal_note,
            effective_date, amendment_number
        FROM penal_code_metadata
        CROSS JOIN penal_code_chunks
        WHERE jurisdiction     = :jurisdiction
          AND parent_section_id = :pid
        ORDER BY
            chunk_type ASC,
            explanation_number ASC,
            exception_number ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {
            "jurisdiction": jurisdiction,
            "pid":          parent_id,
        }).mappings().all()
    return [dict(r) for r in rows]


def list_pc_chapters(
    jurisdiction: str = _DEFAULT_JURISDICTION
) -> list[dict]:
    """
    List all chapters in the Penal Code with their titles and
    the count of top-level sections each chapter contains.
    Use as the first step when the user asks a broad question about
    the structure of the Penal Code, or to determine which chapter to
    explore before calling list_pc_sections_in_chapter.
    The Bangladesh Penal Code, 1860 has 23 chapters (I through XXIV,
    with some alphanumeric suffixes like IXA, VA, XVA).
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    sql = text("""
        SELECT
            chapter_number,
            chapter_title,
            COUNT(DISTINCT section_number) AS section_count
        FROM penal_code_metadata
        CROSS JOIN penal_code_chunks
        WHERE jurisdiction    = :jurisdiction
          AND chapter_number  IS NOT NULL
          AND section_number  IS NOT NULL
          AND chunk_type      = 'section'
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
      - search_pc_chunks_by_keyword
      - search_pc_chunks_by_vector
      - get_whole_pc_section_by_section_number
      - list_pc_sections_in_chapter
      - list_omitted_sections
      - list_omitted_sections_by_chapter_number
      - get_pc_explanations_by_section_number
      - get_pc_exceptions_by_section_number
      - get_pc_children_by_id
      - list_pc_chapters
    """
    return [

        # ---- Keyword search ----------------------------------
        {
            "type": "function",
            "function": {
                "name": "search_pc_chunks_by_keyword",
                "description": (
                    "Search Bangladesh Penal Code chunks by an exact keyword or phrase "
                    "using SQL LIKE matching across all hierarchy levels "
                    "(section, explanation, exception). "
                    "Best for known legal terms: 'murder', 'theft', 'culpable homicide', "
                    "'criminal conspiracy', 'abetment', 'hurt', 'extortion', "
                    "'sedition', 'defamation', 'mischief', 'wrongful restraint'."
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
                "name": "search_pc_chunks_by_vector",
                "description": (
                    "Semantic similarity search over the Bangladesh Penal Code, 1860 "
                    "using vector embeddings (TiDB VEC_COSINE_DISTANCE). "
                    "Best for natural-language questions where the exact section number "
                    "is unknown: 'what is the punishment for murder', "
                    "'when is an act not an offence due to intoxication', "
                    "'what constitutes abetment of a crime', "
                    "'difference between culpable homicide and murder', "
                    "'elements of criminal conspiracy'. "
                    "Optionally scope the search to a specific chapter or section using "
                    "the metadata filter parameters; this is useful when the user asks "
                    "about a topic within a known part of the code, "
                    "e.g. 'offences against the state in Chapter VI' or "
                    "'exceptions under Section 300'."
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
                                "Must be as stored: 'I', 'II', 'IXA', 'VA', 'XVI', 'XXI', etc. "
                                "Do NOT include the word 'Chapter'."
                            )
                        },
                        "section_number": {
                            "type": "string",
                            "description": (
                                "Optional. Restrict search to a specific section and its "
                                "explanations/exceptions. Use only when you know the relevant section_number from a previous vector search."
                                "Examples: '302', '379', '3A', '53A', '171-I', '263A'. "
                                "Do NOT include the word 'Section'."
                            )
                        }
                    },
                    "required": ["query"]
                }
            }
        },

        # ---- Full section + all descendants ------------------
        {
            "type": "function",
            "function": {
                "name": "get_whole_pc_section_by_section_number",
                "description": (
                    "Fetch the full text of a specific section AND all its descendants "
                    "(explanations and exceptions) in correct reading order. "
                    "Use when the user cites a specific section number: "
                    "'Section 302', 'Section 379', 'Section 420', 'Section 171-I', '3A'."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "section_number": {
                            "type": "string",
                            "description": (
                                "Section number as in the act: '302', '379', '3A', "
                                "'53A', '171-I', '263A'. "
                                "Do NOT include the word 'Section'."
                            )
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

        # ---- Chapter table of contents -----------------------
        {
            "type": "function",
            "function": {
                "name": "list_pc_sections_in_chapter",
                "description": (
                    "List all top-level sections (not explanations or exceptions) in a "
                    "chapter as a table of contents. Use when the user asks what a "
                    "chapter covers, or if a chapter covers a specific topic, or wants to "
                    "browse before reading a specific section. "
                    "chapter_number must be as stored: 'I', 'II', 'IXA', 'VA', 'XVI', 'XXI', etc. "
                    "Set include_omitted=True to include omitted/repealed sections in the listing."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "chapter_number": {
                            "type": "string",
                            "description": (
                                "Chapter number as stored: 'I', 'II', 'III', 'IXA', 'VA', "
                                "'XVI', 'XXI', etc. "
                                "Do NOT include the word 'Chapter'."
                            )
                        },
                        "jurisdiction": {
                            "type": "string",
                            "description": "Jurisdiction filter. Default: 'Bangladesh'.",
                            "default": "Bangladesh"
                        },
                        "include_omitted": {
                            "type": "boolean",
                            "description": (
                                "Whether to include omitted/repealed sections in the listing. "
                                "False (default) returns only currently active sections."
                                "True  returns all sections including omitted ones. "
                                "(NB: use include_omitted= True only if you need the repealed/omitted sections too for any specific context related to the user query, leave it at the default value otherwise.)"
                            ),
                            "default": False
                        }
                    },
                    "required": ["chapter_number"]
                }
            }
        },

        # ---- All omitted sections (code-wide) ----------------
        {
            "type": "function",
            "function": {
                "name": "list_omitted_sections",
                "description": (
                    "List every omitted or repealed section across the entire "
                    "Bangladesh Penal Code, 1860. "
                    "Returns only top-level section rows where is_omitted is TRUE. "
                    "Use when the user asks which sections have been omitted or repealed "
                    "from the Penal Code as a whole, e.g. 'which sections are omitted', "
                    "'show all repealed sections', 'what has been removed from the Penal Code'."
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

        # ---- Omitted sections within a chapter ---------------
        {
            "type": "function",
            "function": {
                "name": "list_omitted_sections_by_chapter_number",
                "description": (
                    "List all omitted or repealed sections within a specific chapter "
                    "of the Bangladesh Penal Code, 1860. "
                    "Returns only top-level section rows where is_omitted is TRUE, "
                    "scoped to the given chapter. "
                    "chapter_number must be as stored: 'I', 'II', 'IXA', 'VA', 'XVI', 'XXI', etc. "
                    "Use when the user asks which sections in a particular chapter have been "
                    "omitted or repealed, e.g. 'which sections in Chapter XVI are omitted', "
                    "'repealed sections in Chapter IXA'."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "chapter_number": {
                            "type": "string",
                            "description": (
                                "Chapter number as stored: 'I', 'II', 'III', 'IXA', 'VA', "
                                "'XVI', 'XXI', etc. "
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

        # ---- Explanations of a section -----------------------
        {
            "type": "function",
            "function": {
                "name": "get_pc_explanations_by_section_number",
                "description": (
                    "List all Explanation blocks attached to a specific section. "
                    "Returns explanation-type rows only. "
                    "Use when the user specifically asks about explanations: "
                    "'Explanation to Section 300', 'explanations under Section 499'. "
                    "Explanation labels: Explanation.- / Explanation 1.- / Explanation 2.-"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "section_number": {
                            "type": "string",
                            "description": "Section number e.g. '300', '499', '415'."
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

        # ---- Exceptions of a section -------------------------
        {
            "type": "function",
            "function": {
                "name": "get_pc_exceptions_by_section_number",
                "description": (
                    "List all Exception blocks attached to a specific section. "
                    "Returns exception-type rows only. "
                    "Use when the user specifically asks about exceptions: "
                    "'exceptions to Section 300', 'General Exceptions under Section 499'. "
                    "Exception labels: Exception.- / Exception 1.- / First Exception.- / "
                    "Second Exception.-"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "section_number": {
                            "type": "string",
                            "description": "Section number e.g. '300', '499', '375'."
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

        # ---- Drill-down by parent id -------------------------
        {
            "type": "function",
            "function": {
                "name": "get_pc_children_by_id",
                "description": (
                    "Fetch direct children of any chunk row by its database id. "
                    "Works at every level automatically: "
                    "section id → returns its explanations and exceptions. "
                    "Use as a fast drill-down after any query that returns an id field or parent id field."
                    "i.e., to get get all the explanations and exceptions together under a specific section(parent) by its id. Helpful when you want to know all the exceptions under a section with matching explanation(s) or vice versa."
                    "You can get the id of the concerned section indirectly from the parent_section_id of the specific explanation/exception you are interested in."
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
                "name": "list_pc_chapters",
                "description": (
                    "List all chapters in the Bangladesh Penal Code, 1860 with their "
                    "titles and the count of top-level sections each chapter contains. "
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
    "search_pc_chunks_by_keyword":    search_pc_chunks_by_keyword,
    "search_pc_chunks_by_vector":     search_pc_chunks_by_vector,
    "get_whole_pc_section_by_section_number":       get_whole_pc_section_by_section_number,
    "list_pc_sections_in_chapter":    list_pc_sections_in_chapter,
    "list_omitted_sections":          list_omitted_sections,
    "list_omitted_sections_by_chapter_number": list_omitted_sections_by_chapter_number,
    "get_pc_explanations_by_section_number": get_pc_explanations_by_section_number,
    "get_pc_exceptions_by_section_number":   get_pc_exceptions_by_section_number,
    "get_pc_children_by_id":          get_pc_children_by_id,
    "list_pc_chapters":               list_pc_chapters,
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