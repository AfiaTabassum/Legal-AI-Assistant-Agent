# ragtools7.py
# ============================================================
# Tool registry for the Constitution of the People's Republic
# of Bangladesh legal database.
#
# Mirrors the structure of ragtools6.py but reflects the
# updated schema from constitution_of_BD_parser7.ipynb where
# the hierarchical level names were corrected:
#   OLD name  →  NEW name
#   clause    →  subarticle   (numbered, digit[+letter])
#   subclause →  clause       (lettered, single lowercase alpha)
#
# Targets the split-schema tables:
#   constitution_of_BD_metadata  CROSS JOIN  constitution_of_BD_chunks
#
# Schema summary (from constitution_of_BD_parser7.ipynb):
#
#   constitution_of_BD_metadata  (1 row — document-level constants)
#     legislation_name  TEXT
#     source_pdf        TEXT
#     jurisdiction      VARCHAR(100)   'Bangladesh'
#     document_type     VARCHAR(100)   'Title'
#
#   constitution_of_BD_chunks    (N rows — one per parsed chunk)
#     id                BIGINT PK AUTO_INCREMENT
#     part_number       VARCHAR(10)
#     part_title        TEXT
#     chapter_number    VARCHAR(20)
#     chapter_title     TEXT
#     article_number    VARCHAR(30)
#     article_title     TEXT
#     marginal_note     TEXT          ← stored but excluded from embeddings
#     subarticle_number VARCHAR(10)   ← NULL when chunk_type='article'
#                                        or chunk_type='clause' directly under article
#     clause_letter     VARCHAR(5)    ← NULL when chunk_type='article' or 'subarticle'
#     chunk_type        VARCHAR(20)   ← 'article' | 'subarticle' | 'clause'
#     content           LONGTEXT
#     is_omitted        BOOLEAN       ← TRUE for omitted articles/chapters/parts
#     effective_date    DATE
#     amendment_number  VARCHAR(100)
#     embedding         VECTOR(384)
#
# HIERARCHY (Constitution of Bangladesh):
#   Title → Part → Chapter (optional) → Article → Subarticle → Clause
#   Part        : PART I … XI; PART IXA; PART VIA (omitted)
#   Chapter     : CHAPTER I … CHAPTER IIA (omitted); optional within a Part
#   Article     : plain integer (1–153) or integer+letter (2A, 7A, 92A, 141A …)
#   Subarticle  : (1),(2),(3),(2A) — digit [+letter] in parentheses
#   Clause      : (a),(b),(c) — single lowercase alpha in parentheses
#                 NOTE: Clauses can appear directly under an Article
#                 (subarticle_number=NULL) OR under a Subarticle.
#
# CHUNK TYPES:
#   'article'    — article with no subarticle/clause sub-structure
#                  (single prose block)
#   'subarticle' — one numbered subarticle (N) within an article;
#                  also used for a subarticle preamble before its
#                  first clause
#   'clause'     — one lettered clause (a)/(b)/(c), either:
#                    (a) directly under the article (subarticle_number=NULL), or
#                    (b) under a subarticle (subarticle_number is set)
#
# KEY NOTES vs ragtools6.py:
#   1. Column rename: clause_number    → subarticle_number
#      Column rename: subclause_letter → clause_letter
#   2. chunk_type values renamed:
#        'clause'    → 'subarticle'
#        'subclause' → 'clause'
#   3. Clauses can appear BOTH directly under an article AND under a
#      subarticle. Distinguish via subarticle_number IS NULL vs IS NOT NULL.
#   4. New tool: list_clauses_in_subarticle
#      Renamed tool: get_whole_constitution_clause →
#                    get_whole_constitution_subarticle
#      New tool: list_clauses_in_article (direct clauses, no subarticle)
#   5. list_subarticles_in_article replaces list_clauses_in_article
#      (old tool name is gone).
#   6. Roman-numeral items (i)(ii)(iii) within a clause body are NOT a
#      separate level — they are treated as clause content continuation.
#   7. All other notes from ragtools6.py (no id on metadata, Roman-numeral
#      part/chapter numbers, is_omitted semantics) remain unchanged.
#
# Public interface (identical shape to ragtools6.py):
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
                text("SELECT COUNT(*) FROM constitution_of_BD_chunks")
            ).scalar()
            meta = conn.execute(
                text("SELECT legislation_name, jurisdiction FROM constitution_of_BD_metadata LIMIT 1")
            ).mappings().fetchone()

        print(f"[ragtools7.py] TiDB OK — constitution_of_BD_chunks has {total:,} rows.")
        print(f"[ragtools7.py] Metadata: legislation='{meta['legislation_name']}', jurisdiction='{meta['jurisdiction']}'.")

        _embed_model = EMBED_MODEL
        print(f"[ragtools7.py] Embedding model loaded: {_EMBED_MODEL_NAME}")

        _legal_db_ok = True

    except Exception as e:
        print(f"[ragtools7.py] WARNING: Legal DB init failed — legal tools disabled. Error: {e}")
        _legal_db_ok = False


_init_legal_db()


# ============================================================
# QUERY FUNCTIONS
# ============================================================
#
# No column-name conflicts exist between the two tables:
#   constitution_of_BD_metadata has no id column.
# Table aliases and column aliases are therefore not needed —
# plain unqualified column names work without ambiguity.
#
# Common SELECT columns across all queries:
#   legislation_name, source_pdf, jurisdiction, document_type  ← from metadata
#   id, part_number, part_title,                               ← from chunks
#   chapter_number, chapter_title,
#   article_number, article_title, marginal_note,
#   subarticle_number, clause_letter,
#   chunk_type, content, is_omitted,
#   effective_date, amendment_number
#
# Hierarchy reminder:
#   Article → Subarticle → Clause
#   Clause can also appear directly under Article (subarticle_number IS NULL).
# ============================================================


def search_constitution_chunks_by_keyword(
    keyword: str,
    jurisdiction: str = _DEFAULT_JURISDICTION,
    limit: int = 10
) -> list[dict]:
    """
    Full-text LIKE search across content, article_title, and legislation_name.
    Best for known terms or phrases from the Constitution:
    'fundamental rights', 'Parliament', 'Prime Minister', 'Supreme Court',
    'Emergency', 'Ombudsman', 'citizenship', 'state religion'.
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
            chapter_number, chapter_title,
            article_number, article_title, marginal_note,
            subarticle_number, clause_letter,
            chunk_type, content, is_omitted,
            effective_date, amendment_number
        FROM constitution_of_BD_metadata
        CROSS JOIN constitution_of_BD_chunks
        WHERE jurisdiction = :jurisdiction
          AND (
              LOWER(content)           LIKE :kw
           OR LOWER(part_number)       LIKE :kw
           OR LOWER(part_title)        LIKE :kw
           OR LOWER(chapter_number)    LIKE :kw
           OR LOWER(chapter_title)     LIKE :kw
           OR LOWER(article_number)    LIKE :kw
           OR LOWER(article_title)     LIKE :kw
           OR LOWER(marginal_note)     LIKE :kw
           OR LOWER(subarticle_number) LIKE :kw
           OR LOWER(clause_letter)     LIKE :kw
           OR LOWER(chunk_type)        LIKE :kw
           OR LOWER(amendment_number)  LIKE :kw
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

def search_constitution_chunks_by_vector(
    query: str,
    jurisdiction: str = _DEFAULT_JURISDICTION,
    limit: int = 5,
    part_number: str | None = None,
    chapter_number: str | None = None,
    article_number: str | None = None,
) -> list[dict]:
    """
    Semantic ANN search using TiDB VEC_COSINE_DISTANCE over the
    Constitution of Bangladesh chunks. Results ordered closest-first.
    Best for natural-language questions where the exact article number
    is unknown:
    'what are the fundamental rights of citizens',
    'how is the President elected',
    'what are the powers of the Supreme Court',
    'procedure for declaring an emergency'.

    Optional metadata filters narrow the search scope:
      part_number    — Roman numeral e.g. 'I', 'II', 'IXA', 'XI'
      chapter_number — Roman numeral e.g. 'I', 'II', 'IIA'
      article_number — e.g. '7', '2A', '141A', '145A'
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
    if article_number is not None:
        extra_filters += " AND article_number = :article_number"
        params["article_number"] = article_number

    sql = text(f"""
        SELECT
            legislation_name, source_pdf, jurisdiction, document_type,
            id,
            part_number, part_title,
            chapter_number, chapter_title,
            article_number, article_title, marginal_note,
            subarticle_number, clause_letter,
            chunk_type, content, is_omitted,
            effective_date, amendment_number,
            VEC_COSINE_DISTANCE(embedding, :vec) AS similarity_distance
        FROM constitution_of_BD_metadata
        CROSS JOIN constitution_of_BD_chunks
        WHERE jurisdiction = :jurisdiction
        {extra_filters}
        ORDER BY similarity_distance ASC
        LIMIT :limit
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, params).mappings().all()
    return [dict(r) for r in rows]


def get_whole_constitution_article(
    article_number: str,
    jurisdiction: str = _DEFAULT_JURISDICTION
) -> list[dict]:
    """
    Fetch a specific article AND ALL its descendants (subarticles, clauses)
    in correct reading order.
    Handles plain ('7') and alphanumeric suffixed ('2A', '141A', '145A').
    Use when the user cites a specific article: 'Article 7', 'Article 27',
    'Article 102', '141A', '7B'.

    Reading order:
      1. chunk_type='article'    (the article header/preamble, if any)
      2. chunk_type='subarticle' rows, ordered by subarticle_number
         — each followed by its clause children (clause_letter ASC)
      3. chunk_type='clause' with subarticle_number IS NULL
         (clauses that appear directly under the article, no subarticle)
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    sql = text("""
        SELECT
            legislation_name, source_pdf, jurisdiction, document_type,
            id,
            part_number, part_title,
            chapter_number, chapter_title,
            article_number, article_title, marginal_note,
            subarticle_number, clause_letter,
            chunk_type, content, is_omitted,
            effective_date, amendment_number
        FROM constitution_of_BD_metadata
        CROSS JOIN constitution_of_BD_chunks
        WHERE jurisdiction   = :jurisdiction
          AND article_number = :article_number
        ORDER BY
            -- article header always first
            CASE chunk_type WHEN 'article' THEN 0 ELSE 1 END ASC,
            -- direct clauses (no subarticle) last among non-article rows
            CASE WHEN subarticle_number IS NULL AND chunk_type = 'clause' THEN 1 ELSE 0 END ASC,
            -- order subarticles numerically then alphanumerically
            CAST(subarticle_number AS UNSIGNED) ASC,
            subarticle_number ASC,
            -- within a subarticle: subarticle preamble before its clauses
            CASE chunk_type WHEN 'subarticle' THEN 0 ELSE 1 END ASC,
            clause_letter ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {
            "jurisdiction":   jurisdiction,
            "article_number": article_number,
        }).mappings().all()
    return [dict(r) for r in rows]


def get_whole_constitution_subarticle(
    article_number: str,
    subarticle_number: str,
    jurisdiction: str = _DEFAULT_JURISDICTION
) -> list[dict]:
    """
    Fetch one specific subarticle and all its child clauses in reading order.
    In the Constitution of Bangladesh:
      Subarticle labels : (1),(2),(3),(2A) — digit [+letter] in parentheses
      Clause labels     : (a),(b),(c)      — single lowercase alpha letter

    subarticle_number must include parentheses: '(1)', '(2)', '(2A)'.
    Use when the user asks about a specific subarticle:
      'Article 26(2)' → article_number='26', subarticle_number='(2)'.

    Returns the subarticle row first (chunk_type='subarticle'), followed
    by its clause children (chunk_type='clause', clause_letter ASC).
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    sql = text("""
        SELECT
            legislation_name, source_pdf, jurisdiction, document_type,
            id,
            part_number, part_title,
            chapter_number, chapter_title,
            article_number, article_title, marginal_note,
            subarticle_number, clause_letter,
            chunk_type, content, is_omitted,
            effective_date, amendment_number
        FROM constitution_of_BD_metadata
        CROSS JOIN constitution_of_BD_chunks
        WHERE jurisdiction      = :jurisdiction
          AND article_number    = :article_number
          AND subarticle_number = :subarticle_number
        ORDER BY
            CASE chunk_type WHEN 'subarticle' THEN 0 ELSE 1 END ASC,
            clause_letter ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {
            "jurisdiction":      jurisdiction,
            "article_number":    article_number,
            "subarticle_number": subarticle_number,
        }).mappings().all()
    return [dict(r) for r in rows]


def list_articles_in_part(
    part_number: str,
    jurisdiction: str = _DEFAULT_JURISDICTION,
    include_omitted: bool = False,
) -> list[dict]:
    """
    List all top-level article rows, and the first subarticles (for overview
    only, as not all articles have a beginning line before subarticles) in a
    Part (as contents overview).
    part_number must be a Roman numeral: 'I', 'II', 'III' … 'XI', 'IXA', 'VIA'.
    Use when the user asks what a Part covers or wants to browse before
    reading a specific article.

    include_omitted=False (default) excludes omitted articles.
    Set include_omitted=True to include them.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    omitted_filter = "" if include_omitted else "AND is_omitted = FALSE"

    sql = text(f"""
        SELECT
            legislation_name, source_pdf, jurisdiction, document_type,
            id,
            part_number, part_title,
            chapter_number, chapter_title,
            article_number, article_title, marginal_note,
            chunk_type, is_omitted,
            effective_date, amendment_number
        FROM constitution_of_BD_metadata
        CROSS JOIN constitution_of_BD_chunks
        WHERE jurisdiction = :jurisdiction
          AND part_number   = :part_number
          AND (
              chunk_type = 'article'
              OR (chunk_type = 'subarticle' AND subarticle_number = '1')
          )
          {omitted_filter}
        ORDER BY CAST(article_number AS UNSIGNED) ASC, article_number ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {
            "jurisdiction": jurisdiction,
            "part_number":  part_number,
        }).mappings().all()
    return [dict(r) for r in rows]


def list_articles_in_chapter(
    part_number: str,
    chapter_number: str,
    jurisdiction: str = _DEFAULT_JURISDICTION,
    include_omitted: bool = False,
) -> list[dict]:
    """
    List all top-level article rows, and the first subarticles (for overview
    only, as not all articles have a beginning line before subarticles) within
    a specific Chapter of a Part.
    part_number and chapter_number must be Roman numerals:
      part_number    — 'I', 'II', 'III' … 'XI', 'IXA'
      chapter_number — 'I', 'II', 'IIA', 'III'
    Use when the user asks what a Chapter covers, or to browse articles
    before reading a specific one.

    include_omitted=False (default) excludes omitted articles.
    Set include_omitted=True to include them.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    omitted_filter = "" if include_omitted else "AND is_omitted = FALSE"

    sql = text(f"""
        SELECT
            legislation_name, source_pdf, jurisdiction, document_type,
            id,
            part_number, part_title,
            chapter_number, chapter_title,
            article_number, article_title, marginal_note,
            chunk_type, is_omitted,
            effective_date, amendment_number
        FROM constitution_of_BD_metadata
        CROSS JOIN constitution_of_BD_chunks
        WHERE jurisdiction   = :jurisdiction
          AND part_number    = :part_number
          AND chapter_number = :chapter_number
          AND (
              chunk_type = 'article'
              OR (chunk_type = 'subarticle' AND subarticle_number = '1')
          )
          {omitted_filter}
        ORDER BY CAST(article_number AS UNSIGNED) ASC, article_number ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {
            "jurisdiction":   jurisdiction,
            "part_number":    part_number,
            "chapter_number": chapter_number,
        }).mappings().all()
    return [dict(r) for r in rows]


def list_subarticles_in_article(
    article_number: str,
    jurisdiction: str = _DEFAULT_JURISDICTION,
    include_omitted: bool = False,
) -> list[dict]:
    """
    List all subarticle-level rows of a given article.
    Returns subarticle rows only (chunk_type='subarticle'; no clauses).
    Subarticle labels are digit[+letter]: (1), (2), (2A), (3A).
    Use to browse subarticle subdivisions before reading one specific
    subarticle, or to check whether an article has subarticles at all.

    include_omitted=False (default) excludes omitted subarticles.
    Set include_omitted=True to include them.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    omitted_filter = "" if include_omitted else "AND is_omitted = FALSE"

    sql = text(f"""
        SELECT
            legislation_name, source_pdf, jurisdiction, document_type,
            id,
            article_number, article_title, marginal_note,
            subarticle_number,
            chunk_type, content, is_omitted,
            effective_date, amendment_number
        FROM constitution_of_BD_metadata
        CROSS JOIN constitution_of_BD_chunks
        WHERE jurisdiction   = :jurisdiction
          AND article_number = :article_number
          AND chunk_type     = 'subarticle'
          {omitted_filter}
        ORDER BY CAST(subarticle_number AS UNSIGNED) ASC, subarticle_number ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {
            "jurisdiction":   jurisdiction,
            "article_number": article_number,
        }).mappings().all()
    return [dict(r) for r in rows]


def list_clauses_in_subarticle(
    article_number: str,
    subarticle_number: str,
    jurisdiction: str = _DEFAULT_JURISDICTION,
    include_omitted: bool = False,
) -> list[dict]:
    """
    List all clause-level rows within a specific subarticle.
    Returns clause rows only (chunk_type='clause') scoped to the given
    subarticle_number. Clause labels are single lowercase letters: (a),(b),(c).
    Use to browse clause subdivisions of a subarticle before reading a
    specific clause.

    subarticle_number must include parentheses: '(1)', '(2)', '(2A)'.

    include_omitted=False (default) excludes omitted clauses.
    Set include_omitted=True to include them.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    omitted_filter = "" if include_omitted else "AND is_omitted = FALSE"

    sql = text(f"""
        SELECT
            legislation_name, source_pdf, jurisdiction, document_type,
            id,
            article_number, article_title, marginal_note,
            subarticle_number, clause_letter,
            chunk_type, content, is_omitted,
            effective_date, amendment_number
        FROM constitution_of_BD_metadata
        CROSS JOIN constitution_of_BD_chunks
        WHERE jurisdiction      = :jurisdiction
          AND article_number    = :article_number
          AND subarticle_number = :subarticle_number
          AND chunk_type        = 'clause'
          {omitted_filter}
        ORDER BY clause_letter ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {
            "jurisdiction":      jurisdiction,
            "article_number":    article_number,
            "subarticle_number": subarticle_number,
        }).mappings().all()
    return [dict(r) for r in rows]


def list_direct_clauses_in_article(
    article_number: str,
    jurisdiction: str = _DEFAULT_JURISDICTION,
    include_omitted: bool = False,
) -> list[dict]:
    """
    List all clause-level rows that appear DIRECTLY under an article
    (i.e., subarticle_number IS NULL). These are clauses that exist
    without an enclosing subarticle — a structure that appears in some
    articles of the Constitution where lettered sub-items (a),(b),(c)
    hang directly off the article rather than off a numbered subarticle.

    Returns clause rows only (chunk_type='clause', subarticle_number=NULL).
    Clause labels are single lowercase letters: (a),(b),(c).

    include_omitted=False (default) excludes omitted clauses.
    Set include_omitted=True to include them.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    omitted_filter = "" if include_omitted else "AND is_omitted = FALSE"

    sql = text(f"""
        SELECT
            legislation_name, source_pdf, jurisdiction, document_type,
            id,
            article_number, article_title, marginal_note,
            subarticle_number, clause_letter,
            chunk_type, content, is_omitted,
            effective_date, amendment_number
        FROM constitution_of_BD_metadata
        CROSS JOIN constitution_of_BD_chunks
        WHERE jurisdiction      = :jurisdiction
          AND article_number    = :article_number
          AND chunk_type        = 'clause'
          AND subarticle_number IS NULL
          {omitted_filter}
        ORDER BY clause_letter ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {
            "jurisdiction":   jurisdiction,
            "article_number": article_number,
        }).mappings().all()
    return [dict(r) for r in rows]


def list_parts(
    jurisdiction: str = _DEFAULT_JURISDICTION,
    include_omitted: bool = False,
) -> list[dict]:
    """
    List all Parts in the Constitution with their titles and the count
    of articles each Part contains.
    Use as the first step when the user asks a broad question about the
    structure of the Constitution, or to find which Part to explore.
    The Constitution of Bangladesh has 11 Parts (I–XI) plus PART IXA
    and PART VIA (omitted).

    include_omitted=False (default) excludes PART VIA and omitted articles
    from the article count. Set include_omitted=True to count all chunks.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    omitted_filter = "" if include_omitted else "AND is_omitted = FALSE"

    sql = text(f"""
        SELECT
            part_number,
            part_title,
            COUNT(DISTINCT article_number) AS article_count
        FROM constitution_of_BD_metadata
        CROSS JOIN constitution_of_BD_chunks
        WHERE jurisdiction = :jurisdiction
          AND part_number  IS NOT NULL
          AND chunk_type   = 'article'
          {omitted_filter}
        GROUP BY part_number, part_title
        ORDER BY part_number ASC
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {"jurisdiction": jurisdiction}).mappings().all()
    return [dict(r) for r in rows]


def list_chapters_in_part(
    part_number: str,
    jurisdiction: str = _DEFAULT_JURISDICTION,
    include_omitted: bool = False,
) -> list[dict]:
    """
    List all Chapters within a Part, with their titles and article counts.
    Chapter numbers are Roman numerals: 'I', 'II', 'IIA', 'III'.
    Not all Parts have Chapters — returns an empty list if none exist.
    Use when the user asks about the structure of a Part before deciding
    which Chapter or article to read.

    include_omitted=False (default) excludes omitted articles from counts.
    Set include_omitted=True to include them.
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    omitted_filter = "" if include_omitted else "AND is_omitted = FALSE"

    sql = text(f"""
        SELECT
            chapter_number,
            chapter_title,
            COUNT(DISTINCT article_number) AS article_count
        FROM constitution_of_BD_metadata
        CROSS JOIN constitution_of_BD_chunks
        WHERE jurisdiction  = :jurisdiction
          AND part_number   = :part_number
          AND chapter_number IS NOT NULL
          AND chunk_type    = 'article'
          {omitted_filter}
        GROUP BY chapter_number, chapter_title
        ORDER BY chapter_number ASC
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
      - search_constitution_chunks_by_keyword
      - search_constitution_chunks_by_vector
      - get_whole_constitution_article
      - get_whole_constitution_subarticle
      - list_articles_in_part
      - list_articles_in_chapter
      - list_subarticles_in_article
      - list_clauses_in_subarticle
      - list_direct_clauses_in_article
      - list_parts
      - list_chapters_in_part
    """
    return [

        # ---- Keyword search ----------------------------------
        {
            "type": "function",
            "function": {
                "name": "search_constitution_chunks_by_keyword",
                "description": (
                    "Search Bangladesh Constitution chunks by an exact keyword or phrase "
                    "using SQL LIKE matching across all hierarchy levels "
                    "(article, subarticle, clause). "
                    "Best for known constitutional terms: 'fundamental rights', 'Parliament', "
                    "'Prime Minister', 'Supreme Court', 'Emergency', 'Ombudsman', "
                    "'citizenship', 'state religion', 'separation of powers', 'judicial review'."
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
                "name": "search_constitution_chunks_by_vector",
                "description": (
                    "Semantic similarity search over the Constitution of Bangladesh using "
                    "vector embeddings (TiDB VEC_COSINE_DISTANCE). "
                    "Best for natural-language questions where the exact article number "
                    "is unknown: 'what are the fundamental rights of citizens', "
                    "'how is the President elected', "
                    "'what are the powers of the Supreme Court', "
                    "'procedure for declaring a state of emergency', "
                    "'protections against arbitrary arrest'. "
                    "Optionally scope the search to a specific part, chapter, or article "
                    "using the metadata filter parameters; useful when the user asks about "
                    "a topic within a known section, e.g. 'rights in Part III' or "
                    "'emergency provisions in Article 141A'."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Natural language constitutional question or topic."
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
                                "Optional. Restrict search to a specific Part. Use only when you know "
                                "the relevant part from a previous vector search. "
                                "Must be a Roman numeral: 'I', 'II', 'III' … 'XI', 'IXA', 'VIA'. "
                                "Do NOT include the word 'Part'."
                            )
                        },
                        "chapter_number": {
                            "type": "string",
                            "description": (
                                "Optional. Restrict search to a specific Chapter. Use only when you know "
                                "the relevant chapter from a previous vector search. "
                                "Must be a Roman numeral: 'I', 'II', 'IIA', 'III'. "
                                "Do NOT include the word 'Chapter'."
                            )
                        },
                        "article_number": {
                            "type": "string",
                            "description": (
                                "Optional. Restrict search to a specific Article. Use only when you know "
                                "the relevant article from a previous vector search. "
                                "Examples: '7', '27', '102', '141A', '7B', '145A'. "
                                "Do NOT include the word 'Article'."
                            )
                        }
                    },
                    "required": ["query"]
                }
            }
        },

        # ---- Full article + all descendants ------------------
        {
            "type": "function",
            "function": {
                "name": "get_whole_constitution_article",
                "description": (
                    "Fetch the full text of a specific article AND all its descendants "
                    "(subarticles, clauses) in correct reading order. "
                    "Covers all three chunk types: 'article' (header/preamble), "
                    "'subarticle' (numbered sub-divisions), and 'clause' (lettered "
                    "sub-items — whether under a subarticle or directly under the article). "
                    "Use when the user cites a specific article number: "
                    "'Article 7', 'Article 27', 'Article 102', 'Article 141A', '7B'."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "article_number": {
                            "type": "string",
                            "description": (
                                "Article number as in the Constitution: '7', '27', '102', '141A', '7B'. "
                                "Do NOT include the word 'Article'."
                            )
                        },
                        "jurisdiction": {
                            "type": "string",
                            "description": "Jurisdiction filter. Default: 'Bangladesh'.",
                            "default": "Bangladesh"
                        }
                    },
                    "required": ["article_number"]
                }
            }
        },

        # ---- One subarticle + its clauses --------------------
        {
            "type": "function",
            "function": {
                "name": "get_whole_constitution_subarticle",
                "description": (
                    "Fetch one specific subarticle and all its child clauses in reading order. "
                    "In the Constitution of Bangladesh: "
                    "  Subarticle labels : (1),(2),(3),(2A) — digit [+letter] in parentheses "
                    "  Clause labels     : (a),(b),(c)      — single lowercase alpha letter. "
                    "Use when the user asks about a specific subarticle: "
                    "  'Article 26(2)'  → article_number='26', subarticle_number='(2)'. "
                    "  'Article 102(1)' → article_number='102', subarticle_number='(1)'. "
                    "subarticle_number must include parentheses: '(1)', '(2)', '(2A)'."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "article_number": {
                            "type": "string",
                            "description": "Article number e.g. '26', '102', '141A'."
                        },
                        "subarticle_number": {
                            "type": "string",
                            "description": (
                                "Subarticle label with parentheses: '(1)', '(2)', '(2A)'. "
                                "Do NOT omit the parentheses."
                            )
                        },
                        "jurisdiction": {
                            "type": "string",
                            "description": "Jurisdiction filter. Default: 'Bangladesh'.",
                            "default": "Bangladesh"
                        }
                    },
                    "required": ["article_number", "subarticle_number"]
                }
            }
        },

        # ---- Articles in a Part (table of contents) ----------
        {
            "type": "function",
            "function": {
                "name": "list_articles_in_part",
                "description": (
                    "List all top-level articles, and the first subarticles (for overview "
                    "only, as not all articles have a beginning line before subarticles) "
                    "in a Part as a table of contents. "
                    "Returns only true article-level rows — no subarticles or clauses. "
                    "part_number must be a Roman numeral: 'I', 'II' … 'XI', 'IXA', 'VIA'. "
                    "Use when the user asks what a Part covers or wants to browse "
                    "before reading a specific article."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "part_number": {
                            "type": "string",
                            "description": (
                                "Roman numeral part number: 'I', 'II', 'III' … 'XI', 'IXA', 'VIA'. "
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
                                "Whether to include omitted articles in the listing. "
                                "Default: false (omitted articles are excluded)."
                            ),
                            "default": False
                        }
                    },
                    "required": ["part_number"]
                }
            }
        },

        # ---- Articles in a Chapter ---------------------------
        {
            "type": "function",
            "function": {
                "name": "list_articles_in_chapter",
                "description": (
                    "List all top-level articles, and the first subarticles (for overview "
                    "only, as not all articles have a beginning line before subarticles) "
                    "in a specific Chapter of a Part. "
                    "Returns only true article-level rows — no subarticles or clauses. "
                    "Use when the user asks what a Chapter covers or wants to browse "
                    "before reading a specific article within that chapter."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "part_number": {
                            "type": "string",
                            "description": (
                                "Roman numeral part number: 'I', 'II' … 'XI', 'IXA'. "
                                "Do NOT include the word 'Part'."
                            )
                        },
                        "chapter_number": {
                            "type": "string",
                            "description": (
                                "Roman numeral chapter number: 'I', 'II', 'IIA', 'III'. "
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
                                "Whether to include omitted articles in the listing. "
                                "Default: false (omitted articles are excluded)."
                            ),
                            "default": False
                        }
                    },
                    "required": ["part_number", "chapter_number"]
                }
            }
        },

        # ---- Subarticles in an Article -----------------------
        {
            "type": "function",
            "function": {
                "name": "list_subarticles_in_article",
                "description": (
                    "List all subarticles of a specific article. "
                    "Returns subarticle-level rows only (chunk_type='subarticle'; no clauses). "
                    "Subarticle labels are digit[+letter]: (1),(2),(2A),(3A). "
                    "Use to browse numbered sub-divisions of an article before reading a "
                    "specific subarticle, or to confirm whether an article has subarticles "
                    "at all (as opposed to direct clauses or a plain prose body). "
                    "If no subarticles are returned, the article may contain direct clauses "
                    "(use list_direct_clauses_in_article) or be a plain prose block."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "article_number": {
                            "type": "string",
                            "description": "Article number e.g. '26', '102', '141A'."
                        },
                        "jurisdiction": {
                            "type": "string",
                            "description": "Jurisdiction filter. Default: 'Bangladesh'.",
                            "default": "Bangladesh"
                        },
                        "include_omitted": {
                            "type": "boolean",
                            "description": (
                                "Whether to include omitted subarticles in the listing. "
                                "Default: false (omitted subarticles are excluded)."
                            ),
                            "default": False
                        }
                    },
                    "required": ["article_number"]
                }
            }
        },

        # ---- Clauses in a Subarticle -------------------------
        {
            "type": "function",
            "function": {
                "name": "list_clauses_in_subarticle",
                "description": (
                    "List all clauses within a specific subarticle of an article. "
                    "Returns clause rows only (chunk_type='clause') for the given subarticle. "
                    "Clause labels are single lowercase letters: (a),(b),(c). "
                    "Use to browse lettered sub-items of a subarticle before reading a "
                    "specific clause. "
                    "subarticle_number must include parentheses: '(1)', '(2)', '(2A)'."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "article_number": {
                            "type": "string",
                            "description": "Article number e.g. '26', '102', '141A'."
                        },
                        "subarticle_number": {
                            "type": "string",
                            "description": (
                                "Subarticle label with parentheses: '(1)', '(2)', '(2A)'. "
                                "Do NOT omit the parentheses."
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
                                "Whether to include omitted clauses. "
                                "Default: false (omitted clauses are excluded)."
                            ),
                            "default": False
                        }
                    },
                    "required": ["article_number", "subarticle_number"]
                }
            }
        },

        # ---- Direct clauses under an Article -----------------
        {
            "type": "function",
            "function": {
                "name": "list_direct_clauses_in_article",
                "description": (
                    "List all clauses that appear DIRECTLY under an article — i.e., lettered "
                    "sub-items (a),(b),(c) that hang off the article itself rather than off a "
                    "numbered subarticle (subarticle_number IS NULL). "
                    "Returns clause rows only (chunk_type='clause', subarticle_number=NULL). "
                    "Clause labels are single lowercase letters: (a),(b),(c). "
                    "Use when the article has no subarticles but does have lettered "
                    "sub-items — confirmed by list_subarticles_in_article returning empty "
                    "while the article text suggests sub-items exist."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "article_number": {
                            "type": "string",
                            "description": "Article number e.g. '6', '47', '141B'."
                        },
                        "jurisdiction": {
                            "type": "string",
                            "description": "Jurisdiction filter. Default: 'Bangladesh'.",
                            "default": "Bangladesh"
                        },
                        "include_omitted": {
                            "type": "boolean",
                            "description": (
                                "Whether to include omitted clauses. "
                                "Default: false (omitted clauses are excluded)."
                            ),
                            "default": False
                        }
                    },
                    "required": ["article_number"]
                }
            }
        },

        # ---- Parts overview ----------------------------------
        {
            "type": "function",
            "function": {
                "name": "list_parts",
                "description": (
                    "List all Parts of the Constitution of Bangladesh with their titles "
                    "and the count of articles each Part contains. "
                    "Use when the user asks a broad structural question or wants an "
                    "overview of the document before drilling into a specific Part. "
                    "The Constitution has Parts I–XI plus PART IXA and PART VIA (omitted)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "jurisdiction": {
                            "type": "string",
                            "description": "Jurisdiction filter. Default: 'Bangladesh'.",
                            "default": "Bangladesh"
                        },
                        "include_omitted": {
                            "type": "boolean",
                            "description": (
                                "Whether to include omitted articles in the count per Part. "
                                "Default: false (omitted articles are excluded from counts)."
                            ),
                            "default": False
                        }
                    },
                    "required": []
                }
            }
        },

        # ---- Chapters in a Part ------------------------------
        {
            "type": "function",
            "function": {
                "name": "list_chapters_in_part",
                "description": (
                    "List all Chapters within a given Part, with their titles and "
                    "article counts. Not all Parts contain Chapters — returns an empty "
                    "list if none exist. Use when the user asks about the structure of "
                    "a Part before deciding which Chapter or article to read."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "part_number": {
                            "type": "string",
                            "description": (
                                "Roman numeral part number: 'I', 'II' … 'XI', 'IXA'. "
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
                                "Whether to include omitted articles in the count per Chapter. "
                                "Default: false (omitted articles are excluded from counts)."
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
    "search_constitution_chunks_by_keyword": search_constitution_chunks_by_keyword,
    "search_constitution_chunks_by_vector":  search_constitution_chunks_by_vector,
    "get_whole_constitution_article":        get_whole_constitution_article,
    "get_whole_constitution_subarticle":     get_whole_constitution_subarticle,
    "list_articles_in_part":                 list_articles_in_part,
    "list_articles_in_chapter":              list_articles_in_chapter,
    "list_subarticles_in_article":           list_subarticles_in_article,
    "list_clauses_in_subarticle":            list_clauses_in_subarticle,
    "list_direct_clauses_in_article":        list_direct_clauses_in_article,
    "list_parts":                            list_parts,
    "list_chapters_in_part":                 list_chapters_in_part,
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