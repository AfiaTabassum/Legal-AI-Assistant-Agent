# ragtools8.py
# ============================================================
# Tool registry for the Code of Criminal Procedure, 1898 legal database.
#
# Mirrors the structure of ragtools7.py (Code of Civil Procedure)
# but targets the split-schema tables:
#   criminal_procedure_code_metadata  CROSS JOIN  criminal_procedure_code_chunks
#
# Schema summary (from CrPC_1898_parser3.ipynb):
#
#   criminal_procedure_code_metadata  (1 row — document-level constants)
#     legislation_name  TEXT
#     source_pdf        TEXT
#     jurisdiction      VARCHAR(100)   'Bangladesh'
#     document_type     VARCHAR(100)   'Title'
#
#   criminal_procedure_code_chunks   (N rows — one per parsed chunk)
#     id                BIGINT PK AUTO_INCREMENT
#     part_number       VARCHAR(20)    e.g. 'I', 'II', ... 'IX'
#     part_title        TEXT
#     chapter_number    VARCHAR(20)    e.g. 'I', 'XIV', 'XLVI'
#     chapter_title     TEXT
#     chapter_part_title TEXT          NULL when no chapter-part heading present
#     section_number    VARCHAR(20)    e.g. '4', '46B', '265-I', '265A'
#     section_title     TEXT
#     marginal_note     TEXT           stored but excluded from embeddings
#     subsection_number VARCHAR(10)    NULL when chunk_type='section' or direct-clause
#     clause_letter     VARCHAR(5)     NULL unless chunk_type='clause'/'subclause'
#     subclause_roman   VARCHAR(10)    NULL unless chunk_type='subclause'
#     chunk_type        VARCHAR(20)    'section'|'subsection'|'clause'|'subclause'
#     content           LONGTEXT
#     is_omitted        BOOLEAN        NOT NULL DEFAULT FALSE
#     effective_date    DATE
#     amendment_number  VARCHAR(100)
#     embedding         VECTOR(384)
#
# HIERARCHY (Code of Criminal Procedure — CrPC):
#   Title → Part → Chapter → Chapter-part (optional) → Section → Sub-section → Clause → Sub-clause
#   Part          : PART I – PART IX
#   Chapter       : CHAPTER I – CHAPTER XLVI (with gaps; XLIVA excluded)
#   Chapter-part  : A.-, B.-, C.- style headings or bare headings in Chapter XIX
#   Section       : 1. / 4A. / 46B. / 265-I. / 265A. etc.
#   Sub-section   : (1),(2),(3),(5A) — digit[+uppercase-letter] in parens
#   Clause        : (a),(b),(c) — pure lowercase alpha in parens
#                   (may also appear directly under a section with no sub-section wrapper)
#   Sub-clause    : (i),(ii),(iii) — Roman numerals in parens
#
# NOTE ON NO ALIASING:
#   criminal_procedure_code_metadata has no id column.
#   criminal_procedure_code_chunks has no legislation_name, source_pdf,
#   jurisdiction, or document_type columns.
#   There are NO overlapping column names between the two tables;
#   no alias names are needed while retrieving.
#
# Public interface (identical shape to ragtools7.py):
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
                text("SELECT COUNT(*) FROM criminal_procedure_code_chunks")
            ).scalar()
            meta = conn.execute(
                text("SELECT legislation_name, jurisdiction FROM criminal_procedure_code_metadata LIMIT 1")
            ).mappings().fetchone()

        print(f"[ragtools8.py] TiDB OK — criminal_procedure_code_chunks has {total:,} rows.")
        print(f"[ragtools8.py] Metadata: legislation='{meta['legislation_name']}', jurisdiction='{meta['jurisdiction']}'.")

        _embed_model = EMBED_MODEL
        print(f"[ragtools8.py] Embedding model loaded: {_EMBED_MODEL_NAME}")

        _legal_db_ok = True

    except Exception as e:
        print(f"[ragtools8.py] WARNING: Legal DB init failed — legal tools disabled. Error: {e}")
        _legal_db_ok = False


_init_legal_db()


# ============================================================
# QUERY FUNCTIONS
# ============================================================
#
# No column-name conflicts exist between the two tables:
#   criminal_procedure_code_metadata has no id column.
#   criminal_procedure_code_chunks has no legislation_name, source_pdf,
#   jurisdiction, or document_type column.
# Plain unqualified column names work without any aliasing.
#
# Common SELECT columns across all queries:
#   legislation_name, source_pdf, jurisdiction, document_type   ← from metadata
#   id, part_number, part_title,                                ← from chunks
#   chapter_number, chapter_title, chapter_part_title,
#   section_number, section_title, marginal_note,
#   subsection_number, clause_letter, subclause_roman,
#   chunk_type, content, is_omitted,
#   effective_date, amendment_number
# ============================================================


def search_crpc_chunks_by_keyword(
    keyword: str,
    jurisdiction: str = _DEFAULT_JURISDICTION,
    limit: int = 10
) -> list[dict]:
    """
    Case-insensitive full-text LIKE search across every column in
    criminal_procedure_code_chunks and criminal_procedure_code_metadata.
    The keyword is lowercased and matched against LOWER() of each column.
    Best for known terms or phrases from the Code of Criminal Procedure:
    'arrest', 'bail', 'cognizance', 'complaint', 'custody', 'discharge',
    'FIR', 'inquiry', 'investigation', 'magistrate', 'police report',
    'remand', 'summons', 'trial', 'warrant'.
    Returns rows in document insertion order (id ASC).
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    keyword = keyword.lower()

    sql = text("""
        SELECT
            legislation_name, source_pdf, jurisdiction, document_type,
            id,
            part_number, part_title,
            chapter_number, chapter_title, chapter_part_title,
            section_number, section_title, marginal_note,
            subsection_number, clause_letter, subclause_roman,
            chunk_type, content, is_omitted,
            effective_date, amendment_number
        FROM criminal_procedure_code_metadata
        CROSS JOIN criminal_procedure_code_chunks
        WHERE jurisdiction = :jurisdiction
          AND ( LOWER(part_number)         LIKE :kw
           OR LOWER(part_title)          LIKE :kw
           OR LOWER(chapter_number)      LIKE :kw
           OR LOWER(chapter_title)       LIKE :kw
           OR LOWER(chapter_part_title)  LIKE :kw
           OR LOWER(section_number)      LIKE :kw
           OR LOWER(section_title)       LIKE :kw
           OR LOWER(marginal_note)       LIKE :kw
           OR LOWER(subsection_number)   LIKE :kw
           OR LOWER(clause_letter)       LIKE :kw
           OR LOWER(subclause_roman)     LIKE :kw
           OR LOWER(chunk_type)          LIKE :kw
           OR LOWER(content)             LIKE :kw
           OR LOWER(amendment_number)    LIKE :kw
          )
        ORDER BY id ASC
        LIMIT :limit
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {
            "jurisdiction": jurisdiction,
            "kw":           f"%{keyword}%",
            "limit":        limit,
        }).mappings().all()
    return [dict(r) for r in rows]


def search_crpc_chunks_by_vector(
    query: str,
    jurisdiction: str = _DEFAULT_JURISDICTION,
    limit: int = 5,
    part_number: str | None = None,
    chapter_number: str | None = None,
    section_number: str | None = None,
    subsection_number: str | None = None,
) -> list[dict]:
    """
    Semantic ANN search using TiDB VEC_COSINE_DISTANCE over the
    Code of Criminal Procedure chunks. Results ordered closest-first.
    Best for natural-language questions where the exact section number
    is unknown:
    'when can police arrest without a warrant',
    'what are the conditions for granting bail',
    'how is a charge framed by a magistrate',
    'procedure for filing a complaint before a magistrate',
    'when can a court take cognizance of an offence'.

    Optional metadata filters narrow the search scope:
      part_number       — Roman numeral e.g. 'I', 'V', 'IX'
      chapter_number    — Roman numeral e.g. 'I', 'XIV', 'XLVI'
      section_number    — e.g. '4', '46B', '265-I', '265A'
      subsection_number — with parentheses e.g. '(1)', '(2)', '(1A)'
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
    if part_number is not None:
        extra_filters += " AND part_number = :part_number"
        params["part_number"] = part_number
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
            legislation_name, source_pdf, jurisdiction, document_type,
            id,
            part_number, part_title,
            chapter_number, chapter_title, chapter_part_title,
            section_number, section_title, marginal_note,
            subsection_number, clause_letter, subclause_roman,
            chunk_type, content, is_omitted,
            effective_date, amendment_number,
            VEC_COSINE_DISTANCE(embedding, :vec) AS similarity_distance
        FROM criminal_procedure_code_metadata
        CROSS JOIN criminal_procedure_code_chunks
        WHERE jurisdiction = :jurisdiction
        {extra_filters}
        ORDER BY similarity_distance ASC
        LIMIT :limit
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, params).mappings().all()
    return [dict(r) for r in rows]


def get_whole_crpc_section_by_section_number(
    section_number: str,
    jurisdiction: str = _DEFAULT_JURISDICTION
) -> list[dict]:
    """
    Fetch a section and ALL its descendants (sub-sections, clauses,
    sub-clauses) in correct reading order.
    Handles plain ('4') and alphanumeric suffixed ('4A', '46B', '265-I', '265A').
    Use when the user cites a specific section: 'Section 4', 'Section 46B',
    'Section 265A', 'Section 265-I', 's. 154'.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    sql = text("""
        SELECT
            legislation_name, source_pdf, jurisdiction, document_type,
            id,
            part_number, part_title,
            chapter_number, chapter_title, chapter_part_title,
            section_number, section_title, marginal_note,
            subsection_number, clause_letter, subclause_roman,
            chunk_type, content, is_omitted,
            effective_date, amendment_number
        FROM criminal_procedure_code_metadata
        CROSS JOIN criminal_procedure_code_chunks
        WHERE jurisdiction = :jurisdiction
          AND section_number = :section_number
        ORDER BY
            subsection_number IS NULL DESC,
            subsection_number ASC,
            clause_letter IS NULL DESC,
            clause_letter ASC,
            subclause_roman IS NULL DESC,
            subclause_roman ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {
            "jurisdiction":   jurisdiction,
            "section_number": section_number,
        }).mappings().all()
    return [dict(r) for r in rows]


def list_sections_in_part(
    part_number: str,
    jurisdiction: str = _DEFAULT_JURISDICTION,
    include_omitted: bool = False
) -> list[dict]:
    """
    List all top-level section rows in a part (table of contents view).
    Returns only true section-level rows — no sub-sections, clauses, or
    sub-clauses. part_number must be a Roman numeral: 'I' through 'IX'.
    Use when the user asks what a part covers or wants to browse
    before reading a specific section.

    include_omitted: if False (default) omitted sections are excluded;
                     if True omitted sections are included in the results.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    omitted_filter = "" if include_omitted else "AND is_omitted = FALSE"

    sql = text(f"""
        SELECT
            legislation_name, source_pdf, jurisdiction, document_type,
            id,
            part_number, part_title,
            chapter_number, chapter_title, chapter_part_title,
            section_number, section_title, marginal_note,
            is_omitted, effective_date, amendment_number
        FROM criminal_procedure_code_metadata
        CROSS JOIN criminal_procedure_code_chunks
        WHERE jurisdiction = :jurisdiction
          AND part_number        = :part_number
          AND subsection_number  IS NULL
          AND clause_letter      IS NULL
          AND subclause_roman    IS NULL
          AND section_number     IS NOT NULL
          {omitted_filter}
        ORDER BY CAST(section_number AS UNSIGNED) ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {
            "jurisdiction": jurisdiction,
            "part_number":  part_number,
        }).mappings().all()
    return [dict(r) for r in rows]


def list_sections_in_chapter(
    chapter_number: str,
    jurisdiction: str = _DEFAULT_JURISDICTION,
    include_omitted: bool = False
) -> list[dict]:
    """
    List all top-level section rows within a specific chapter
    (table of contents view for that chapter).
    Returns only true section-level rows — no sub-sections, clauses, or
    sub-clauses. chapter_number must be a Roman numeral: 'I' through 'XLVI'.
    Use when the user asks what a chapter covers or wants to browse
    sections under a specific chapter before reading one specific section.

    include_omitted: if False (default) omitted sections are excluded;
                     if True omitted sections are included in the results.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    omitted_filter = "" if include_omitted else "AND is_omitted = FALSE"

    sql = text(f"""
        SELECT
            legislation_name, source_pdf, jurisdiction, document_type,
            id,
            part_number, part_title,
            chapter_number, chapter_title, chapter_part_title,
            section_number, section_title, marginal_note,
            is_omitted, effective_date, amendment_number
        FROM criminal_procedure_code_metadata
        CROSS JOIN criminal_procedure_code_chunks
        WHERE jurisdiction = :jurisdiction
          AND chapter_number     = :chapter_number
          AND subsection_number  IS NULL
          AND clause_letter      IS NULL
          AND subclause_roman    IS NULL
          AND section_number     IS NOT NULL
          {omitted_filter}
        ORDER BY CAST(section_number AS UNSIGNED) ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {
            "jurisdiction":   jurisdiction,
            "chapter_number": chapter_number,
        }).mappings().all()
    return [dict(r) for r in rows]


def list_subsections_by_section(
    section_number: str,
    jurisdiction: str = _DEFAULT_JURISDICTION,
    include_omitted: bool = False
) -> list[dict]:
    """
    List all sub-sections of a given section.
    Returns sub-section-level rows only
    (subsection_number IS NOT NULL, clause_letter IS NULL).
    In the Code of Criminal Procedure, sub-sections carry numeric labels: (1), (2), (3).
    Use to browse subdivisions of a section before reading one
    specific sub-section.

    include_omitted: if False (default) omitted entries are excluded;
                     if True omitted entries are included.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    omitted_filter = "" if include_omitted else "AND is_omitted = FALSE"

    sql = text(f"""
        SELECT
            legislation_name, source_pdf, jurisdiction, document_type,
            id,
            section_number, section_title, marginal_note,
            subsection_number,
            content, is_omitted, effective_date, amendment_number
        FROM criminal_procedure_code_metadata
        CROSS JOIN criminal_procedure_code_chunks
        WHERE jurisdiction     = :jurisdiction
          AND section_number   = :section_number
          AND subsection_number IS NOT NULL
          AND clause_letter    IS NULL
          {omitted_filter}
        ORDER BY subsection_number ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {
            "jurisdiction":   jurisdiction,
            "section_number": section_number,
        }).mappings().all()
    return [dict(r) for r in rows]


def get_whole_crpc_subsection(
    section_number: str,
    subsection_number: str,
    jurisdiction: str = _DEFAULT_JURISDICTION
) -> list[dict]:
    """
    Fetch one specific sub-section and all its child clauses and
    sub-clauses in reading order.
    In the Code of Criminal Procedure:
      Sub-section labels : (1), (2), (3), (5A) — numeric (+ optional uppercase letter)
      Clause labels      : (a), (b), (c) — pure lowercase alpha
      Sub-clause labels  : (i), (ii), (iii) — Roman numerals
    subsection_number must include parentheses: '(1)', '(2)', '(5A)'.
    Example: 'Section 154(1)' → section_number='154', subsection_number='(1)'.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    sql = text("""
        SELECT
            legislation_name, source_pdf, jurisdiction, document_type,
            id,
            section_number, section_title, marginal_note,
            subsection_number, clause_letter, subclause_roman,
            chunk_type, content, is_omitted,
            effective_date, amendment_number
        FROM criminal_procedure_code_metadata
        CROSS JOIN criminal_procedure_code_chunks
        WHERE jurisdiction      = :jurisdiction
          AND section_number    = :section_number
          AND subsection_number = :subsection_number
        ORDER BY
            clause_letter IS NULL DESC,
            clause_letter ASC,
            subclause_roman IS NULL DESC,
            subclause_roman ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {
            "jurisdiction":      jurisdiction,
            "section_number":    section_number,
            "subsection_number": subsection_number,
        }).mappings().all()
    return [dict(r) for r in rows]


def get_crpc_children_by_id(
    parent_id: int,
    jurisdiction: str = _DEFAULT_JURISDICTION
) -> list[dict]:
    """
    Fetch direct children of any chunk row by its id using the
    chunk_type hierarchy.
    Works at every level automatically:
      section id    → returns its sub-sections (subsection_number IS NOT NULL, clause_letter IS NULL)
      subsection id → returns its clauses (clause_letter IS NOT NULL, subclause_roman IS NULL)
      clause id     → returns its sub-clauses (subclause_roman IS NOT NULL)

    Uses a self-referencing approach: finds all rows that share the same
    section_number and have the next-level identifier set, while the
    parent row's specific identifier matches the parent_id's position.

    Note: Because criminal_procedure_code_chunks does not store explicit
    parent_id foreign keys, this tool fetches all descendants of a
    given chunk row by matching section+subsection context derived
    from the parent row's own fields.

    Use as a fast drill-down after any query that returns an id field.
    parent_id must be the value from the 'id' field of a previous result.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    # Step 1: look up the parent row's key fields
    parent_sql = text("""
        SELECT
            section_number, subsection_number, clause_letter,
            subclause_roman, chunk_type
        FROM criminal_procedure_code_chunks
        WHERE id = :parent_id
    """)
    with _engine.connect() as conn:
        parent = conn.execute(parent_sql, {"parent_id": parent_id}).mappings().fetchone()

    if not parent:
        return [{"error": f"No chunk found with id={parent_id}."}]

    parent = dict(parent)
    chunk_type = parent.get("chunk_type")

    # Step 2: based on chunk_type, query the appropriate children
    if chunk_type == "section":
        # Children are sub-sections of this section
        child_sql = text("""
            SELECT
                legislation_name, source_pdf, jurisdiction, document_type,
                id,
                section_number, section_title, marginal_note,
                subsection_number, clause_letter, subclause_roman,
                chunk_type, content, is_omitted,
                effective_date, amendment_number
            FROM criminal_procedure_code_metadata
            CROSS JOIN criminal_procedure_code_chunks
            WHERE jurisdiction      = :jurisdiction
              AND section_number    = :section_number
              AND subsection_number IS NOT NULL
              AND clause_letter     IS NULL
            ORDER BY subsection_number ASC
        """)
        params = {
            "jurisdiction":   jurisdiction,
            "section_number": parent["section_number"],
        }

    elif chunk_type == "subsection":
        # Children are clauses of this sub-section
        child_sql = text("""
            SELECT
                legislation_name, source_pdf, jurisdiction, document_type,
                id,
                section_number, section_title, marginal_note,
                subsection_number, clause_letter, subclause_roman,
                chunk_type, content, is_omitted,
                effective_date, amendment_number
            FROM criminal_procedure_code_metadata
            CROSS JOIN criminal_procedure_code_chunks
            WHERE jurisdiction      = :jurisdiction
              AND section_number    = :section_number
              AND subsection_number = :subsection_number
              AND clause_letter     IS NOT NULL
              AND subclause_roman   IS NULL
            ORDER BY clause_letter ASC
        """)
        params = {
            "jurisdiction":      jurisdiction,
            "section_number":    parent["section_number"],
            "subsection_number": parent["subsection_number"],
        }

    elif chunk_type == "clause":
        # Children are sub-clauses of this clause
        child_sql = text("""
            SELECT
                legislation_name, source_pdf, jurisdiction, document_type,
                id,
                section_number, section_title, marginal_note,
                subsection_number, clause_letter, subclause_roman,
                chunk_type, content, is_omitted,
                effective_date, amendment_number
            FROM criminal_procedure_code_metadata
            CROSS JOIN criminal_procedure_code_chunks
            WHERE jurisdiction      = :jurisdiction
              AND section_number    = :section_number
              AND subsection_number IS NOT DISTINCT FROM :subsection_number
              AND clause_letter     = :clause_letter
              AND subclause_roman   IS NOT NULL
            ORDER BY subclause_roman ASC
        """)
        params = {
            "jurisdiction":      jurisdiction,
            "section_number":    parent["section_number"],
            "subsection_number": parent["subsection_number"],
            "clause_letter":     parent["clause_letter"],
        }

    else:
        return [{"info": f"chunk_type='{chunk_type}' has no further children (leaf node)."}]

    with _engine.connect() as conn:
        rows = conn.execute(child_sql, params).mappings().all()
    return [dict(r) for r in rows]


def list_crpc_parts(
    jurisdiction: str = _DEFAULT_JURISDICTION
) -> list[dict]:
    """
    List all parts in the Code of Criminal Procedure, 1898 with their
    titles and the count of top-level sections each part contains.
    Use as the first step when the user asks a broad question about
    the structure of the CrPC, or to determine which part to explore
    before calling list_sections_in_part.
    The CrPC has: PART I through PART IX.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    sql = text("""
        SELECT
            part_number,
            part_title,
            COUNT(DISTINCT section_number) AS section_count
        FROM criminal_procedure_code_metadata
        CROSS JOIN criminal_procedure_code_chunks
        WHERE jurisdiction     = :jurisdiction
          AND part_number      IS NOT NULL
          AND section_number   IS NOT NULL
          AND subsection_number IS NULL
          AND clause_letter    IS NULL
          AND subclause_roman  IS NULL
          AND is_omitted       = FALSE
        GROUP BY part_number, part_title
        ORDER BY part_number ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {"jurisdiction": jurisdiction}).mappings().all()
    return [dict(r) for r in rows]


def list_chapters_in_part(
    part_number: str,
    jurisdiction: str = _DEFAULT_JURISDICTION,
    include_omitted: bool = False
) -> list[dict]:
    """
    List all distinct chapters within a given part, together with
    the count of sections under each chapter.
    Use when the user asks about the chapters of a part, or wants to
    navigate to a specific chapter before browsing sections.
    Call this before list_sections_in_chapter if the exact chapter_number
    string is not already known.

    include_omitted: if False (default) subparts containing only omitted
                     sections are still shown (chapter heading is structural);
                     setting True explicitly includes omitted section counts.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    omitted_filter = "" if include_omitted else "AND is_omitted = FALSE"

    sql = text(f"""
        SELECT
            part_number,
            part_title,
            chapter_number,
            chapter_title,
            COUNT(DISTINCT section_number) AS section_count
        FROM criminal_procedure_code_metadata
        CROSS JOIN criminal_procedure_code_chunks
        WHERE jurisdiction     = :jurisdiction
          AND part_number      = :part_number
          AND chapter_number   IS NOT NULL
          AND section_number   IS NOT NULL
          AND subsection_number IS NULL
          AND clause_letter    IS NULL
          AND subclause_roman  IS NULL
          {omitted_filter}
        GROUP BY part_number, part_title, chapter_number, chapter_title
        ORDER BY MIN(id) ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {
            "jurisdiction": jurisdiction,
            "part_number":  part_number,
        }).mappings().all()
    return [dict(r) for r in rows]


# ============================================================
# UNIFIED TOOL REGISTRY
# ============================================================

def get_available_tools() -> list[dict]:
    """
    Return the complete list of tool schemas for all registered tools:
      - search_crpc_chunks_by_keyword
      - search_crpc_chunks_by_vector
      - get_whole_crpc_section_by_section_number
      - list_sections_in_part
      - list_sections_in_chapter
      - list_subsections_by_section
      - get_whole_crpc_subsection
      - get_crpc_children_by_id
      - list_crpc_parts
      - list_chapters_in_part
    """
    return [

        # ---- Keyword search ----------------------------------
        {
            "type": "function",
            "function": {
                "name": "search_crpc_chunks_by_keyword",
                "description": (
                    "Search Bangladeshi Code of Criminal Procedure, 1898 chunks by an exact "
                    "keyword or phrase using SQL LIKE matching across all hierarchy levels "
                    "(section, sub-section, clause, sub-clause). "
                    "Best for known legal terms: 'arrest', 'bail', 'cognizance', 'complaint', "
                    "'custody', 'discharge', 'FIR', 'inquiry', 'investigation', 'magistrate', "
                    "'police report', 'remand', 'summons', 'trial', 'warrant', 'charge-sheet'."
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
                "name": "search_crpc_chunks_by_vector",
                "description": (
                    "Semantic similarity search over the Code of Criminal Procedure, 1898 using "
                    "vector embeddings (TiDB VEC_COSINE_DISTANCE). "
                    "Best for natural-language questions where the exact section number "
                    "is unknown: 'when can police arrest without a warrant', "
                    "'what are the conditions for granting bail', "
                    "'how is a charge framed by a magistrate', "
                    "'procedure for filing a complaint before a magistrate', "
                    "'when can a court take cognizance of an offence'. "
                    "Optionally scope the search to a specific part, chapter, section, or "
                    "sub-section using the metadata filter parameters; this is useful "
                    "when the user asks about a topic within a known chapter of the code, "
                    "e.g. 'bail provisions in Chapter XXXIX' or "
                    "'appeal rules under Section 417'."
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
                        "part_number": {
                            "type": "string",
                            "description": (
                                "Optional. Restrict search to a specific part. Use only when you know "
                                "the relevant part from a previous search. "
                                "Must be a Roman numeral: 'I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX'. "
                                "Do NOT include the word 'Part'."
                            )
                        },
                        "chapter_number": {
                            "type": "string",
                            "description": (
                                "Optional. Restrict search to a specific chapter. Use only when you know "
                                "the relevant chapter from a previous search. "
                                "Must be a Roman numeral: e.g. 'I', 'XIV', 'XXXIX', 'XLVI'. "
                                "Do NOT include the word 'Chapter'."
                            )
                        },
                        "section_number": {
                            "type": "string",
                            "description": (
                                "Optional. Restrict search to a specific section. Use only when you "
                                "know the relevant section_number from a previous search. "
                                "Examples: '4', '46B', '265-I', '265A'. "
                                "Do NOT include the word 'Section' or 's.'."
                            )
                        },
                        "subsection_number": {
                            "type": "string",
                            "description": (
                                "Optional. Restrict search to a specific sub-section. Use only when "
                                "you know the relevant sub-section belonging to a specific section, "
                                "from a previous search. "
                                "Must include parentheses: '(1)', '(2)', '(5A)'. "
                                "Requires section_number to be meaningful."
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
                "name": "get_whole_crpc_section_by_section_number",
                "description": (
                    "Fetch the full text of a specific section AND all its descendants "
                    "(sub-sections, clauses, sub-clauses) in correct reading order. "
                    "Use when the user cites a specific section number: "
                    "'Section 4', 'Section 46B', 'Section 154', 'Section 265A', "
                    "'Section 265-I', 's. 197'."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "section_number": {
                            "type": "string",
                            "description": (
                                "Section number as in the code: '4', '46B', '265-I', '265A'. "
                                "Do NOT include the word 'Section' or 's.'."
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

        # ---- Part table of contents --------------------------
        {
            "type": "function",
            "function": {
                "name": "list_sections_in_part",
                "description": (
                    "List all top-level sections (not sub-sections or clauses) in a "
                    "part as a table of contents. Use when the user asks what a "
                    "part covers, whether a part covers a specific topic, or wants to "
                    "browse before reading a specific section. "
                    "part_number must be a Roman numeral from 'I' to 'IX'."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "part_number": {
                            "type": "string",
                            "description": (
                                "Roman numeral: 'I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX'. "
                                "Do NOT include the word 'Part'."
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
                                "Whether to include omitted sections in the results. "
                                "Default: false (omitted sections are excluded)."
                            ),
                            "default": False
                        }
                    },
                    "required": ["part_number"]
                }
            }
        },

        # ---- Chapter table of contents -----------------------
        {
            "type": "function",
            "function": {
                "name": "list_sections_in_chapter",
                "description": (
                    "List all top-level sections (not sub-sections or clauses) in a "
                    "specific chapter as a table of contents. Use when the user asks what "
                    "a chapter covers, or wants to browse sections under a specific chapter "
                    "before reading a specific section. "
                    "chapter_number must be a Roman numeral from 'I' to 'XLVI'."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "chapter_number": {
                            "type": "string",
                            "description": (
                                "Roman numeral: e.g. 'I', 'XIV', 'XXXIX', 'XLVI'. "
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
                                "Whether to include omitted sections in the results. "
                                "Default: false (omitted sections are excluded)."
                            ),
                            "default": False
                        }
                    },
                    "required": ["chapter_number"]
                }
            }
        },

        # ---- List sub-sections of a section ------------------
        {
            "type": "function",
            "function": {
                "name": "list_subsections_by_section",
                "description": (
                    "List all sub-sections of a specific section number, e.g. "
                    "sub-sections (1),(2),(3) of Section 154. "
                    "Returns sub-section-level rows only — not their child clauses. "
                    "Use to browse subdivisions before reading one specific sub-section."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "section_number": {
                            "type": "string",
                            "description": "Section number e.g. '154', '46B', '265A'."
                        },
                        "jurisdiction": {
                            "type": "string",
                            "description": "Jurisdiction filter. Default: 'Bangladesh'.",
                            "default": "Bangladesh"
                        },
                        "include_omitted": {
                            "type": "boolean",
                            "description": (
                                "Whether to include omitted sub-sections. "
                                "Default: false (omitted entries are excluded)."
                            ),
                            "default": False
                        }
                    },
                    "required": ["section_number"]
                }
            }
        },

        # ---- One sub-section + its clauses -------------------
        {
            "type": "function",
            "function": {
                "name": "get_whole_crpc_subsection",
                "description": (
                    "Fetch one specific sub-section and all its child clauses and "
                    "sub-clauses in reading order. "
                    "Use when the user asks about a specific sub-section: "
                    "'Section 154(1)' → section_number='154', subsection_number='(1)'. "
                    "subsection_number must include parentheses: '(1)', '(2)', '(5A)'."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "section_number": {
                            "type": "string",
                            "description": "Section number e.g. '154', '46B', '265A'."
                        },
                        "subsection_number": {
                            "type": "string",
                            "description": (
                                "Sub-section label with parentheses: '(1)', '(2)', '(5A)'. "
                                "Do NOT omit the parentheses."
                            )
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

        # ---- Drill-down by parent id -------------------------
        {
            "type": "function",
            "function": {
                "name": "get_crpc_children_by_id",
                "description": (
                    "Fetch direct children of any row by its database id. "
                    "Works at every level automatically based on chunk_type: "
                    "section id → returns its sub-sections; "
                    "sub-section id → returns its clauses (letter-labelled); "
                    "clause id → returns its sub-clauses (Roman-numeral-labelled). "
                    "Use as a fast drill-down after any query that returns an id field. "
                    "i.e., to get all sub-sections under a specific section(parent) by its id, "
                    "to get all clauses under a specific sub-section(parent) by its id, "
                    "or to get all sub-clauses under a specific clause(parent) by its id."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "parent_id": {
                            "type": "integer",
                            "description": "The 'id' field from a previous query result."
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

        # ---- Part overview -----------------------------------
        {
            "type": "function",
            "function": {
                "name": "list_crpc_parts",
                "description": (
                    "List all parts in the Code of Criminal Procedure, 1898 with their "
                    "titles and the count of top-level sections each part contains. "
                    "Use when the user asks a broad structural question or wants an "
                    "overview of the document before drilling into a specific part. "
                    "The CrPC has: PART I through PART IX."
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

        # ---- Chapter overview for a part ---------------------
        {
            "type": "function",
            "function": {
                "name": "list_chapters_in_part",
                "description": (
                    "List all distinct chapters within a given part, together with the "
                    "count of sections under each chapter. "
                    "Use when the user asks about the chapters within a part, or to find "
                    "the exact chapter_number string needed for list_sections_in_chapter. "
                    "Call this before list_sections_in_chapter if the exact chapter "
                    "number is not already known."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "part_number": {
                            "type": "string",
                            "description": (
                                "Roman numeral: 'I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX'. "
                                "Do NOT include the word 'Part'."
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
                                "Whether to count omitted sections in the section_count. "
                                "Default: false."
                            ),
                            "default": False
                        }
                    },
                    "required": ["part_number"]
                }
            }
        },

    ]


# ---- Master dispatch map ------------------------------------
_TOOLS_MAP = {
    "search_crpc_chunks_by_keyword":           search_crpc_chunks_by_keyword,
    "search_crpc_chunks_by_vector":            search_crpc_chunks_by_vector,
    "get_whole_crpc_section_by_section_number": get_whole_crpc_section_by_section_number,
    "list_sections_in_part":                   list_sections_in_part,
    "list_sections_in_chapter":                list_sections_in_chapter,
    "list_subsections_by_section":             list_subsections_by_section,
    "get_whole_crpc_subsection":               get_whole_crpc_subsection,
    "get_crpc_children_by_id":                 get_crpc_children_by_id,
    "list_crpc_parts":                         list_crpc_parts,
    "list_chapters_in_part":                   list_chapters_in_part,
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