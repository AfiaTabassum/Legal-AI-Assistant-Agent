# ragtools5.py
# ============================================================
# Tool registry for the Bangladesh Acts multi-act legal database.
#
# Mirrors the structure of ragtools4.py (Bangladesh Evidence Act, 1872)
# but targets a fundamentally different schema:
#   Bangladesh_acts_metadata  NATURAL JOIN  Bangladesh_acts_section_chunks
#
# KEY STRUCTURAL DIFFERENCES FROM ragtools3/4:
#   1. Bangladesh_acts_metadata has MANY rows (one per act), not one.
#      act_title is the natural join key between the two tables.
#   2. There is NO jurisdiction column — filtering is done by act_title,
#      act_no, act_year, language, and/or is_repealed.
#   3. is_repealed is ACT-LEVEL metadata (marks the whole act as repealed),
#      NOT section-level metadata.
#   4. There is NO deep hierarchy (no Part / Chapter / Explanation /
#      Exception nesting) — the only level below the act is the section.
#   5. Section columns are section_no, section_title, section_content
#      (not section_number / content as in ragtools3/4).
#   6. Bangladesh_acts_section_chunks has NO embedding-join id across
#      tables — the join key is act_title (VARCHAR).
#
# Schema summary (from bangladesh_acts_tidb_pipeline(3).ipynb):
#
#   Bangladesh_acts_metadata        (many rows — one per act)
#     mid               BIGINT PK AUTO_INCREMENT
#     act_title         VARCHAR(512)   ← natural join key; also in chunks
#     act_no            VARCHAR(64)
#     act_year          VARCHAR(16)
#     publication_date  VARCHAR(64)
#     language          VARCHAR(32)    'English' | 'Bangla' | …
#     is_repealed       TINYINT(1)     0/1 — WHOLE-ACT flag, not section flag
#     source_url        TEXT
#     fetch_timestamp   VARCHAR(32)
#
#   Bangladesh_acts_section_chunks  (many rows — one per section per act)
#     id                BIGINT PK AUTO_INCREMENT
#     act_title         VARCHAR(512)   ← join key (matches metadata.act_title)
#     section_title     VARCHAR(1024)
#     section_no        VARCHAR(64)    extracted by regex; NULL if not detected
#     section_content   LONGTEXT
#     embedding         VECTOR(384)
#
# No overlapping column names between the two tables EXCEPT act_title,
# which is intentionally the same (it is the join key).
# All other columns are unique to their table — NO alias names are needed.
#
# SECTION-NUMBER NOTATION (stored in section_no):
#   English standard  : '1', '3A', '53A', '171-I', '263A'
#   Bangla numerals   : '১', '২', '৩', '২২ক', '২২খ'
#   Omitted section   : 'OMITTED'
#   No number found   : NULL
#
# Public interface (identical shape to ragtools3.py / ragtools4.py):
#   get_available_tools() → list[dict]
#   handle_tool_call(tool_call) → any
#   create_tool_response_message(tool_call, tool_result) → dict
# ============================================================

import os
import json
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

_EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"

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
            act_count  = conn.execute(
                text("SELECT COUNT(*) FROM Bangladesh_acts_metadata")
            ).scalar()
            chunk_count = conn.execute(
                text("SELECT COUNT(*) FROM Bangladesh_acts_section_chunks")
            ).scalar()

        print(f"[ragtools5.py] TiDB OK — "
              f"Bangladesh_acts_metadata has {act_count:,} acts, "
              f"Bangladesh_acts_section_chunks has {chunk_count:,} section rows.")

        _embed_model = EMBED_MODEL
        print(f"[ragtools5.py] Embedding model loaded: {_EMBED_MODEL_NAME}")

        _legal_db_ok = True

    except Exception as e:
        print(f"[ragtools5.py] WARNING: Legal DB init failed — legal tools disabled. Error: {e}")
        _legal_db_ok = False


_init_legal_db()


# ============================================================
# QUERY FUNCTIONS
# ============================================================
#
# Join: NATURAL JOIN on act_title (the shared column between the two tables).
# NATURAL JOIN automatically matches rows where act_title is equal —
# only sections belonging to the matching act are returned.
# All other columns are unique to their table — NO alias names needed.
#
# is_repealed is an ACT-LEVEL flag on Bangladesh_acts_metadata.
# It indicates the whole act has been repealed, NOT individual sections.
# include_repealed logic is retained for act-only queries.
# include_repealed logic for section-joining queries is REMOVED for now
# (the section-level repealed logic is not yet reliable in the database).
#
# Common SELECT columns across most queries:
#   mid, act_title, act_no, act_year, publication_date,   ← from metadata
#   language, is_repealed, source_url, fetch_timestamp
#   id, section_title, section_no, section_content        ← from chunks
# ============================================================


def search_sections_by_keyword(
    keyword: str,
    language: str = None,
    limit: int = 10
) -> list[dict]:
    """
    Full-text LIKE search across section_content, section_title, and act_title.
    Best for known legal terms or Act names:
    'contract', 'murder', 'property', 'marriage', 'company', 'tax',
    'arbitration', 'labour', 'environment', 'land', 'succession'.
    Returns rows ordered by id ASC (document insertion order).

    language : filter to 'English' or 'Bangla' chunks only; None = both.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    keyword = keyword.lower()
    language_clause = "AND language = :language" if language else ""

    params: dict = {"kw": f"%{keyword}%", "limit": limit}
    if language:
        params["language"] = language

    sql = text(f"""
        SELECT
            mid, act_title, act_no, act_year, publication_date,
            language, is_repealed, source_url, fetch_timestamp,
            id, section_title, section_no, section_content
        FROM Bangladesh_acts_metadata
        NATURAL JOIN Bangladesh_acts_section_chunks
        WHERE (
              LOWER(section_content)    LIKE :kw
           OR LOWER(section_title)      LIKE :kw
           OR LOWER(section_no)         LIKE :kw
           OR LOWER(act_title)          LIKE :kw
           OR LOWER(act_no)             LIKE :kw
           OR LOWER(act_year)           LIKE :kw
           OR LOWER(publication_date)   LIKE :kw
           OR LOWER(language)           LIKE :kw
           OR LOWER(source_url)         LIKE :kw
           OR LOWER(fetch_timestamp)    LIKE :kw
          )
          {language_clause}
        ORDER BY id ASC
        LIMIT :limit
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, params).mappings().all()
    return [dict(r) for r in rows]


def search_sections_by_vector(
    query: str,
    language: str = None,
    limit: int = 5,
    act_title: str | None = None,
) -> list[dict]:
    """
    Semantic ANN search using TiDB VEC_COSINE_DISTANCE over all section
    chunks. Results ordered closest-first.
    Best for natural-language questions where the exact act or section
    number is unknown:
    'what are the penalties for breach of contract',
    'how is property transferred after death',
    'rules for forming a company in Bangladesh',
    'workers rights and overtime pay',
    'environmental protection duties'.

    language  : filter to 'English' or 'Bangla' chunks only; None = both.
    act_title : optional exact act title to restrict the search to a single
                act (e.g. 'The Contract Act, 1872'). Must match the stored
                act_title exactly — use search_act_metadata_by_keyword first
                if unsure of the exact title.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    query_vec       = _embed_model.get_text_embedding(query)
    language_clause = "AND language = :language" if language else ""
    act_clause      = "AND act_title = :act_title" if act_title is not None else ""

    params: dict = {"vec": json.dumps(query_vec), "limit": limit}
    if language:
        params["language"] = language
    if act_title is not None:
        params["act_title"] = act_title

    sql = text(f"""
        SELECT
            mid, act_title, act_no, act_year, publication_date,
            language, is_repealed, source_url, fetch_timestamp,
            id, section_title, section_no, section_content,
            VEC_COSINE_DISTANCE(embedding, :vec) AS similarity_distance
        FROM Bangladesh_acts_metadata
        NATURAL JOIN Bangladesh_acts_section_chunks
        WHERE 1=1
          {language_clause}
          {act_clause}
        ORDER BY similarity_distance ASC
        LIMIT :limit
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, params).mappings().all()
    return [dict(r) for r in rows]


def get_sections_by_act_title(
    act_title: str
) -> list[dict]:
    """
    Fetch all section chunks for a given act, ordered by id ASC
    (which preserves the original document section order).
    Use when the user asks for the full text of a specific act
    or wants to browse all sections of an act they already know by name.
    act_title must match the stored value exactly (case-sensitive).
    Use search_act_metadata_by_keyword first if unsure of the exact title.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    sql = text("""
        SELECT
            mid, act_title, act_no, act_year, publication_date,
            language, is_repealed, source_url, fetch_timestamp,
            id, section_title, section_no, section_content
        FROM Bangladesh_acts_metadata
        NATURAL JOIN Bangladesh_acts_section_chunks
        WHERE act_title = :act_title
        ORDER BY id ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {"act_title": act_title}).mappings().all()
    return [dict(r) for r in rows]


def get_section_by_act_title_and_Section_number(
    act_title: str,
    section_no: str
) -> list[dict]:
    """
    Fetch a specific section of an act by its section number.
    section_no must match the stored value (e.g. '3', '22A', '১', '২২ক').
    Use when the user references a specific section of a known act:
    'Section 3 of the Contract Act', 'Section 22A of the ...'.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    sql = text("""
        SELECT
            mid, act_title, act_no, act_year, publication_date,
            language, is_repealed, source_url, fetch_timestamp,
            id, section_title, section_no, section_content
        FROM Bangladesh_acts_metadata
        NATURAL JOIN Bangladesh_acts_section_chunks
        WHERE act_title = :act_title
          AND section_no = :section_no
        ORDER BY id ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {
            "act_title":  act_title,
            "section_no": section_no,
        }).mappings().all()
    return [dict(r) for r in rows]


def search_act_metadata_by_keyword(
    keyword: str,
    language: str = None,
    include_repealed: bool = False,
    limit: int = 20
) -> list[dict]:
    """
    Search act-level metadata only (no section content) by keyword in
    act_title, act_no, or act_year.
    Returns one row per matching act (no section data).
    Use to discover act titles before calling get_sections_by_act_title,
    or when the user asks which acts exist on a topic:
    'find acts about land', 'which laws cover companies',
    'any acts from 1872', 'Act No. XIV of 1882'.

    include_repealed: 
    False (default) — exclude repealed acts from results.
    True            — include all acts, including omitted/repealed ones.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    keyword = keyword.lower()
    repealed_clause = "" if include_repealed else "AND is_repealed = 0"
    language_clause = "AND language = :language" if language else ""

    params: dict = {"kw": f"%{keyword}%", "limit": limit}
    if language:
        params["language"] = language

    sql = text(f"""
        SELECT
            mid, act_title, act_no, act_year, publication_date,
            language, is_repealed, source_url, fetch_timestamp
        FROM Bangladesh_acts_metadata
        WHERE (
            LOWER(act_title)         LIKE :kw
         OR LOWER(act_no)            LIKE :kw
         OR LOWER(act_year)          LIKE :kw
         OR LOWER(publication_date)  LIKE :kw
         OR LOWER(language)          LIKE :kw
         OR LOWER(source_url)        LIKE :kw
         OR LOWER(fetch_timestamp)   LIKE :kw
        )
        {repealed_clause}
        {language_clause}
        ORDER BY act_year ASC, act_title ASC
        LIMIT :limit
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, params).mappings().all()
    return [dict(r) for r in rows]


def list_acts_by_year(
    act_year: str,
    language: str = None,
    include_repealed: bool = False
) -> list[dict]:
    """
    List all acts enacted in a given year, with their metadata.
    Returns one row per act (no section content).
    Use when the user asks about laws from a specific year:
    'all acts from 1860', 'laws enacted in 1972', 'Bangladesh acts of 2006'.
    act_year is stored as a string (e.g. '1860', '1972', '2006').

    include_repealed: 
    False (default) — exclude repealed acts.
    True            — include all acts, including omitted/repealed ones.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    repealed_clause = "" if include_repealed else "AND is_repealed = 0"
    language_clause = "AND language = :language" if language else ""

    params: dict = {"act_year": act_year}
    if language:
        params["language"] = language

    sql = text(f"""
        SELECT
            mid, act_title, act_no, act_year, publication_date,
            language, is_repealed, source_url, fetch_timestamp
        FROM Bangladesh_acts_metadata
        WHERE act_year = :act_year
          {repealed_clause}
          {language_clause}
        ORDER BY act_title ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, params).mappings().all()
    return [dict(r) for r in rows]


def list_repealed_acts(
    language: str = None,
    limit: int = 50
) -> list[dict]:
    """
    List all acts in the database that are marked as repealed
    (is_repealed = 1). Returns act-level metadata only (no section content).
    Use when the user asks which acts have been repealed or are no longer
    in force: 'which Bangladesh acts are repealed',
    'list all repealed laws', 'show historical/abolished acts'.

    NOTE: is_repealed marks the WHOLE ACT as repealed — individual
    sections within an active act do NOT have their own repealed flag.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    language_clause = "AND language = :language" if language else ""
    params: dict    = {"limit": limit}
    if language:
        params["language"] = language

    sql = text(f"""
        SELECT
            mid, act_title, act_no, act_year, publication_date,
            language, is_repealed, source_url, fetch_timestamp
        FROM Bangladesh_acts_metadata
        WHERE is_repealed = 1
          {language_clause}
        ORDER BY act_year ASC, act_title ASC
        LIMIT :limit
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, params).mappings().all()
    return [dict(r) for r in rows]


def list_acts_with_overview(
    language: str = None,
    include_repealed: bool = False,
    limit: int = 100
) -> list[dict]:
    """
    List all acts in the database with their metadata and section counts.
    Returns one row per act — useful for an overview of what the database
    contains before drilling into specific acts.
    Use when the user asks what acts are available, wants a table of
    contents of the database, or needs to find an act by browsing.

    include_repealed: 
    False (default) — exclude repealed acts.
    True            — include all acts, including omitted/repealed ones.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    repealed_clause = "" if include_repealed else "AND is_repealed = 0"
    language_clause = "AND language = :language" if language else ""

    params: dict = {"limit": limit}
    if language:
        params["language"] = language

    sql = text(f"""
        SELECT
            mid, act_title, act_no, act_year,
            publication_date, language, is_repealed, source_url, fetch_timestamp,
            COUNT(id) AS section_count
        FROM Bangladesh_acts_metadata
        NATURAL JOIN Bangladesh_acts_section_chunks
        WHERE 1=1
          {repealed_clause}
          {language_clause}
        GROUP BY mid, act_title, act_no, act_year,
                 publication_date, language, is_repealed, source_url, fetch_timestamp
        ORDER BY act_year ASC, act_title ASC
        LIMIT :limit
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, params).mappings().all()
    return [dict(r) for r in rows]


def get_act_metadata_by_act_title(
    act_title: str
) -> list[dict]:
    """
    Fetch the metadata row for a single act by its exact title.
    Returns act-level fields only (no section content):
    mid, act_title, act_no, act_year, publication_date, language,
    is_repealed, source_url, fetch_timestamp.
    Use when the user asks for details about a specific act
    (year, act number, language, whether it is repealed, source URL)
    without needing its sections.
    act_title must match the stored value exactly.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    sql = text("""
        SELECT
            mid, act_title, act_no, act_year, publication_date,
            language, is_repealed, source_url, fetch_timestamp
        FROM Bangladesh_acts_metadata
        WHERE act_title = :act_title
        LIMIT 1
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {"act_title": act_title}).mappings().all()
    return [dict(r) for r in rows]


def list_omitted_sections_by_act_title(
    act_title: str
) -> list[dict]:
    """
    List all sections within a specific act whose section_no is 'OMITTED'.
    These are sections where the source text contained only an omission
    marker (e.g. '14[***]') — the section body has been removed by
    amendment but the slot is tracked in the database.
    Use when the user asks which sections of a specific act have been
    omitted or removed by amendment.
    act_title must match the stored value exactly.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    sql = text("""
        SELECT
            mid, act_title, act_no, act_year, publication_date,
            language, is_repealed, source_url, fetch_timestamp,
            id, section_title, section_no, section_content
        FROM Bangladesh_acts_metadata
        NATURAL JOIN Bangladesh_acts_section_chunks
        WHERE act_title = :act_title
          AND section_no = 'OMITTED'
        ORDER BY id ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {"act_title": act_title}).mappings().all()
    return [dict(r) for r in rows]


# ============================================================
# UNIFIED TOOL REGISTRY
# ============================================================

def get_available_tools() -> list[dict]:
    """
    Return the complete list of tool schemas for all registered tools:
      - search_sections_by_keyword
      - search_sections_by_vector
      - get_sections_by_act_title
      - get_section_by_act_title_and_Section_number
      - search_act_metadata_by_keyword
      - list_acts_by_year
      - list_repealed_acts
      - list_acts_with_overview
      - get_act_metadata_by_act_title
      - list_omitted_sections_by_act_title
    """
    return [

        # ---- Keyword search across sections ------------------
        {
            "type": "function",
            "function": {
                "name": "search_sections_by_keyword",
                "description": (
                    "Search section content, section titles, and act titles across ALL "
                    "Bangladesh acts in the database using SQL LIKE keyword matching. "
                    "Best for known legal terms or act names: "
                    "'contract', 'murder', 'property', 'marriage', 'company', 'tax', "
                    "'arbitration', 'labour', 'environment', 'land', 'succession', "
                    "'negligence', 'evidence', 'insolvency', 'copyright'. "
                    "Filter by language='English' or language='Bangla' if needed."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "keyword": {
                            "type": "string",
                            "description": ("The legal term, phrase, or act-name fragment to search for."
                                            "In case of searching for phrases, keep the phrase short limited to four words phrase at most."
                                            "Break the searching phrase into substrings, and then search for a specific substring of that phrasec, choosing the most important substring of that phrase,"
                                            "if the phrase you want to search for is too long or if you can not find a specific substring."
                                            )
                        },
                        "language": {
                            "type": "string",
                            "description": (
                                "Optional language filter: 'English' or 'Bangla'. "
                                "Omit to search both languages."
                            )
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

        # ---- Vector / semantic search across sections --------
        {
            "type": "function",
            "function": {
                "name": "search_sections_by_vector",
                "description": (
                    "Semantic similarity search over section chunks across Bangladesh acts "
                    "using vector embeddings (TiDB VEC_COSINE_DISTANCE). Results ordered closest-first. "
                    "Best for natural-language questions where the exact act or section "
                    "number is unknown: "
                    "'what are the penalties for breach of contract', "
                    "'how is property transferred after death in Bangladesh', "
                    "'rules for forming a company in Bangladesh', "
                    "'workers rights and overtime pay', "
                    "'what constitutes murder under Bangladesh law', "
                    "'environmental protection obligations'. "
                    "Filter by language='English' or language='Bangla' if needed. "
                    "Optionally restrict the search to a single act using act_title; "
                    "this is useful when the user asks about a topic within a known act, "
                    "e.g. 'remedies for breach in the Contract Act' or "
                    "'self-defence provisions in the Penal Code'. "
                    "act_title must match the stored value exactly — use "
                    "search_act_metadata_by_keyword first if the exact title is unknown."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Natural language legal question or topic."
                        },
                        "language": {
                            "type": "string",
                            "description": (
                                "Optional language filter: 'English' or 'Bangla'. "
                                "Omit to search both languages."
                            )
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Maximum results to return. Default: 5.",
                            "default": 5
                        },
                        "act_title": {
                            "type": "string",
                            "description": (
                                "Optional. Restrict the search to a single act. Use only when you know the relevant act_title from a previous vector search."
                                "Must match the stored act_title exactly (case-sensitive), "
                                "e.g. 'The Contract Act, 1872', 'The Penal Code, 1860'. "
                                "Use search_act_metadata_by_keyword first if the exact title is unknown."
                            )
                        }
                    },
                    "required": ["query"]
                }
            }
        },

        # ---- All sections of a specific act ------------------
        {
            "type": "function",
            "function": {
                "name": "get_sections_by_act_title",
                "description": (
                    "Fetch ALL section chunks of a specific act in document order. "
                    "Use when the user question is matching a specific act, from the overview from the list_acts_with_overview results. "
                    "act_title must match the stored value exactly — use "
                    "search_act_metadata_by_keyword first if the exact title is unknown."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "act_title": {
                            "type": "string",
                            "description": "Exact stored act_title (case-sensitive)."
                        }
                    },
                    "required": ["act_title"]
                }
            }
        },

        # ---- Specific section of a specific act --------------
        {
            "type": "function",
            "function": {
                "name": "get_section_by_act_title_and_Section_number",
                "description": (
                    "Fetch a specific section of a known act by its section number. "
                    "Use when the user references a specific section of a named act: "
                    "'Section 3 of the Contract Act', 'Section 22A of the ...'. "
                    "section_no must match the stored value: '3', '22A', '৩', '২২ক', etc. "
                    "Do NOT include the word 'Section'. "
                    "act_title must match the stored value exactly."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "act_title": {
                            "type": "string",
                            "description": "Exact stored act_title (case-sensitive)."
                        },
                        "section_no": {
                            "type": "string",
                            "description": (
                                "Section number as stored: '3', '22A', '53A', '171-I', "
                                "'১', '২২ক'. Do NOT include the word 'Section'."
                            )
                        }
                    },
                    "required": ["act_title", "section_no"]
                }
            }
        },

        # ---- Act discovery by keyword (metadata only) --------
        {
            "type": "function",
            "function": {
                "name": "search_act_metadata_by_keyword",
                "description": (
                    "Search act-level metadata (title, act number, year) for acts "
                    "matching a keyword — returns one row per act, no section content. "
                    "Use to discover available act titles before calling "
                    "get_sections_by_act_title, or when the user asks which acts exist "
                    "on a topic: 'find acts about land', 'which laws cover companies', "
                    "'any acts from 1872', 'Act No. XIV'. "
                    "Also the right tool to resolve an approximate act name to the "
                    "exact stored act_title."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "keyword": {
                            "type": "string",
                            "description": "Act name fragment, act number, or year to search for."
                        },
                        "language": {
                            "type": "string",
                            "description": (
                                "Optional language filter: 'English' or 'Bangla'. "
                                "Omit to search both languages."
                            )
                        },
                        "include_repealed": {
                            "type": "boolean",
                            "description": (
                                "Whether to include repealed acts in results. "
                                "False (default) — active acts only;"
                                "True - includes omitted ones. "
                            ),
                            "default": False
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Maximum acts to return. Default: 20.",
                            "default": 20
                        }
                    },
                    "required": ["keyword"]
                }
            }
        },

        # ---- Acts by year ------------------------------------
        {
            "type": "function",
            "function": {
                "name": "list_acts_by_year",
                "description": (
                    "List all acts enacted in a specific year. "
                    "Returns act-level metadata only (no section content). "
                    "Use when you are searching for a specific act from a specific year: "
                    "'all acts from 1860', 'laws enacted in 1972', "
                    "'Bangladesh acts of 2006', 'what legislation was passed in 1882'. "
                    "act_year must be a 4-digit string: '1860', '1972', '2006'."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "act_year": {
                            "type": "string",
                            "description": "4-digit year string e.g. '1860', '1972', '2006'."
                        },
                        "language": {
                            "type": "string",
                            "description": (
                                "Optional language filter: 'English' or 'Bangla'. "
                                "Omit to list acts in both languages."
                            )
                        },
                        "include_repealed": {
                            "type": "boolean",
                            "description": (
                                "Whether to include repealed acts. "
                                "False (default) — active acts only."
                                "True - includes omitted ones. "
                            ),
                            "default": False
                        }
                    },
                    "required": ["act_year"]
                }
            }
        },

        # ---- List all repealed acts --------------------------
        {
            "type": "function",
            "function": {
                "name": "list_repealed_acts",
                "description": (
                    "List all acts in the database that are marked as repealed "
                    "(is_repealed = 1). Returns act-level metadata only. "
                    "Use when the user asks which acts have been repealed or are no "
                    "longer in force: 'which Bangladesh acts are repealed', "
                    "'list all repealed laws', 'show abolished/historical acts'. "
                    "IMPORTANT: is_repealed marks the WHOLE ACT as repealed — "
                    "individual sections do NOT have their own repealed flag."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "language": {
                            "type": "string",
                            "description": (
                                "Optional language filter: 'English' or 'Bangla'. "
                                "Omit to list repealed acts in both languages."
                            )
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Maximum acts to return. Default: 50.",
                            "default": 50
                        }
                    },
                    "required": []
                }
            }
        },

        # ---- Database overview (all acts with section counts) -
        {
            "type": "function",
            "function": {
                "name": "list_acts_with_overview",
                "description": (
                    "List all acts in the database with their metadata and section counts. "
                    "Returns one row per act — useful as a table of contents of the "
                    "entire database. Use to identify the relevant act(s) to the user query from the table of contents of **all listed acts**,"
                    "getting the exact needed act_title."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "language": {
                            "type": "string",
                            "description": (
                                "Optional language filter: 'English' or 'Bangla'. "
                                "Omit to include acts in both languages."
                            )
                        },
                        "include_repealed": {
                            "type": "boolean",
                            "description": (
                                "Whether to include repealed acts. "
                                "False (default) — active acts only."
                                "True - includes omitted ones. "
                            ),
                            "default": False
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Maximum acts to return. Default: 100.",
                            "default": 100
                        }
                    },
                    "required": []
                }
            }
        },

        # ---- Metadata for a single act -----------------------
        {
            "type": "function",
            "function": {
                "name": "get_act_metadata_by_act_title",
                "description": (
                    "Fetch the metadata row for a single act by its exact title. "
                    "Returns act-level fields only — no section content. "
                    "Use when the user asks for details about a specific act: "
                    "its year, act number, language, whether it is repealed, or source URL. "
                    "act_title must match the stored value exactly — use "
                    "search_act_metadata_by_keyword first if unsure of the exact title."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "act_title": {
                            "type": "string",
                            "description": "Exact stored act_title (case-sensitive)."
                        }
                    },
                    "required": ["act_title"]
                }
            }
        },

        # ---- Omitted sections within an act ------------------
        {
            "type": "function",
            "function": {
                "name": "list_omitted_sections_by_act_title",
                "description": (
                    "List all sections within a specific act whose section_no is "
                    "'OMITTED' — sections where the body has been removed by amendment "
                    "but the slot is still tracked in the database. "
                    "Use when the user asks which sections of a specific act have been "
                    "omitted or removed by amendment: "
                    "'which sections of the Contract Act are omitted', "
                    "'show removed sections in the Penal Code'. "
                    "act_title must match the stored value exactly. "
                    "NOTE: 'OMITTED' here means the section content was struck out by "
                    "amendment; this is different from is_repealed which marks a whole act."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "act_title": {
                            "type": "string",
                            "description": "Exact stored act_title (case-sensitive)."
                        }
                    },
                    "required": ["act_title"]
                }
            }
        },

    ]


# ---- Master dispatch map ------------------------------------
_TOOLS_MAP = {
    "search_sections_by_keyword":      search_sections_by_keyword,
    "search_sections_by_vector":       search_sections_by_vector,
    "get_sections_by_act_title":       get_sections_by_act_title,
    "get_section_by_act_title_and_Section_number":   get_section_by_act_title_and_Section_number,
    "search_act_metadata_by_keyword":  search_act_metadata_by_keyword,
    "list_acts_by_year":               list_acts_by_year,
    "list_repealed_acts":              list_repealed_acts,
    "list_acts_with_overview":              list_acts_with_overview,
    "get_act_metadata_by_act_title":       get_act_metadata_by_act_title,
    "list_omitted_sections_by_act_title":    list_omitted_sections_by_act_title,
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