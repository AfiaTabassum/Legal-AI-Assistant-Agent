# ragtools9.py
# ============================================================
# Tool registry for the Case Scenarios legal database.
#
# Targets the single flat table:
#   case_scenarios
#
# Schema (from case_scenarios_insertion(2).ipynb; record_id dropped):
#
#   case_scenarios
#     id                                       BIGINT PK AUTO_INCREMENT
#     country                                  TEXT
#     court_division                           TEXT
#     case_type                                TEXT
#     case_number                              TEXT
#     case_year                                TEXT
#     party1                                   LONGTEXT
#     party2                                   LONGTEXT
#     short_description                        LONGTEXT
#     outcome                                  LONGTEXT
#     judgement_date                           TEXT
#     hearing_date                             TEXT
#     filing_date                              TEXT
#     rule_order_judgment_date                 TEXT
#     upload_date                              TEXT
#     citation                                 TEXT
#     bench                                    TEXT
#     case_link                                TEXT
#     facts                                    LONGTEXT
#     rule_order_judgment                      LONGTEXT
#     area_of_law                              TEXT
#     keywords                                 TEXT
#     relevant_statute                         TEXT
#     reference                                LONGTEXT
#     affidavit_in_compliance                  TEXT
#     date_of_affidavit_in_compliance          TEXT
#     affidavit_in_reply_by_petitioner         TEXT
#     date_of_affidavit_in_reply_by_petitioner TEXT
#     act_name                                 TEXT
#     act_url                                  TEXT
#     provision                                TEXT
#     page_url                                 TEXT
#     section                                  TEXT
#     case_note                                LONGTEXT
#     embedding                                VECTOR(384)
#
# Embedding model: BAAI/bge-small-en-v1.5  (dim=384)
# All missing/blank values stored as "Not Available".
# case_year stored as plain string integer e.g. "2021", or "Not Available".
# Date columns (judgement_date, filing_date, rule_order_judgment_date,
#   hearing_date, upload_date, date_of_affidavit_*) stored as TEXT;
#   range filtering uses lexicographic string comparison (YYYY-MM-DD works).
#
# Public interface (identical shape to ragtools2.py):
#   get_available_tools() → list[dict]
#   handle_tool_call(tool_call) → any
#   create_tool_response_message(tool_call, tool_result) → dict
# ============================================================

import json
from embeddingModelLoader import EMBED_MODEL

from dotenv import load_dotenv
load_dotenv()

from sqlalchemy import create_engine, text
from llama_index.embeddings.huggingface import HuggingFaceEmbedding


# ============================================================
# LEGAL DB SETUP
# ============================================================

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

        with _engine.connect() as conn:
            total = conn.execute(
                text("SELECT COUNT(*) FROM case_scenarios")
            ).scalar()

        print(f"[ragtools9.py] TiDB OK — case_scenarios has {total:,} rows.")

        _embed_model = EMBED_MODEL
        print(f"[ragtools9.py] Embedding model loaded: {_EMBED_MODEL_NAME}")

        _legal_db_ok = True

    except Exception as e:
        print(f"[ragtools9.py] WARNING: Legal DB init failed — legal tools disabled. Error: {e}")
        _legal_db_ok = False


_init_legal_db()


# ============================================================
# COMMON SELECT COLUMNS
# ============================================================
# All non-embedding columns returned by every query.
_SELECT_COLS = """
    id,
    country, court_division, case_type, case_number, case_year,
    party1, party2,
    short_description, outcome,
    judgement_date, hearing_date, filing_date, rule_order_judgment_date,
    upload_date, citation, bench, case_link,
    facts, rule_order_judgment,
    area_of_law, keywords, relevant_statute, reference,
    affidavit_in_compliance, date_of_affidavit_in_compliance,
    affidavit_in_reply_by_petitioner, date_of_affidavit_in_reply_by_petitioner,
    act_name, act_url, provision, page_url, section, case_note
"""


# ============================================================
# QUERY FUNCTIONS
# ============================================================

def search_case_scenarios_by_keyword(
    keyword: str,
    limit: int = 10,
    supreme_court_cases_only: bool = False,
) -> list[dict]:
    """
    Case-insensitive full-text LIKE search across every text column of
    case_scenarios. The keyword is lowercased and matched against LOWER()
    of each column.
    Best for known terms or phrases:
      'right to education', 'writ of mandamus', 'environmental pollution',
      'labour rights', 'fundamental rights', 'contempt of court'.
    Returns rows in insertion order (id ASC).

    supreme_court_cases_only — When True, restricts results to cases whose
      case_link begins with 'https://supremecourt.gov.bd/', i.e. cases
      sourced from the Bangladesh Supreme Court website.
      Default: False (all cases are included regardless of their link).
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    keyword = keyword.lower()

    sc_filter = "AND case_link LIKE '%https://supremecourt.gov.bd/%'" if supreme_court_cases_only else ""

    sql = text(f"""
        SELECT {_SELECT_COLS}
        FROM case_scenarios
        WHERE (
              LOWER(country)                                  LIKE :kw
           OR LOWER(court_division)                           LIKE :kw
           OR LOWER(case_type)                                LIKE :kw
           OR LOWER(case_number)                              LIKE :kw
           OR LOWER(case_year)                                LIKE :kw
           OR LOWER(party1)                                   LIKE :kw
           OR LOWER(party2)                                   LIKE :kw
           OR LOWER(short_description)                        LIKE :kw
           OR LOWER(outcome)                                  LIKE :kw
           OR LOWER(judgement_date)                           LIKE :kw
           OR LOWER(hearing_date)                             LIKE :kw
           OR LOWER(filing_date)                              LIKE :kw
           OR LOWER(rule_order_judgment_date)                 LIKE :kw
           OR LOWER(upload_date)                              LIKE :kw
           OR LOWER(citation)                                 LIKE :kw
           OR LOWER(bench)                                    LIKE :kw
           OR LOWER(case_link)                                LIKE :kw
           OR LOWER(facts)                                    LIKE :kw
           OR LOWER(rule_order_judgment)                      LIKE :kw
           OR LOWER(area_of_law)                              LIKE :kw
           OR LOWER(keywords)                                 LIKE :kw
           OR LOWER(relevant_statute)                         LIKE :kw
           OR LOWER(reference)                                LIKE :kw
           OR LOWER(affidavit_in_compliance)                  LIKE :kw
           OR LOWER(date_of_affidavit_in_compliance)          LIKE :kw
           OR LOWER(affidavit_in_reply_by_petitioner)         LIKE :kw
           OR LOWER(date_of_affidavit_in_reply_by_petitioner) LIKE :kw
           OR LOWER(act_name)                                 LIKE :kw
           OR LOWER(act_url)                                  LIKE :kw
           OR LOWER(provision)                                LIKE :kw
           OR LOWER(page_url)                                 LIKE :kw
           OR LOWER(section)                                  LIKE :kw
           OR LOWER(case_note)                                LIKE :kw
        )
        {sc_filter}
        ORDER BY id ASC
        LIMIT :limit
    """)
    with _engine.connect() as conn:
        rows = conn.execute(sql, {
            "kw":    f"%{keyword}%",
            "limit": limit,
        }).mappings().all()
    return [dict(r) for r in rows]


def search_case_scenarios_by_vector(
    query: str,
    limit: int = 5,
    # ── categorical metadata filters ──────────────────────────────────────
    case_type:       str | None = None,
    country:         str | None = None,
    court_division:  str | None = None,
    party1:          str | None = None,
    party2:          str | None = None,
    bench:           str | None = None,
    relevant_statute: str | None = None,
    # ── range filters ─────────────────────────────────────────────────────
    case_year_range:               list | None = None,
    filing_date_range:             list | None = None,
    judgement_date_range:          list | None = None,
    rule_order_judgment_date_range: list | None = None,
    # ── boolean flags ─────────────────────────────────────────────────────
    supreme_court_cases_only: bool = False,
) -> list[dict]:
    """
    Semantic ANN search over case_scenarios using TiDB VEC_COSINE_DISTANCE.
    Results are ordered closest-first (most semantically relevant first).

    Best for natural-language questions:
      'cases about environmental protection in Bangladesh',
      'writ petitions challenging government orders on land acquisition',
      'cases involving rights of persons with disability',
      'court orders on access to justice and legal aid'.

    ── CATEGORICAL METADATA FILTERS ─────────────────────────────────────────
    All categorical filters use case-insensitive substring matching so
    partial or imprecise user input still finds results.

    case_type  — Type of case/proceeding.
      Examples: 'Writ Petition', 'Civil', 'Criminal', 'Appeal',
                'Revision', 'Contempt', 'PIL', 'Original Suit'

    country  — Country where the case was filed.
      Examples: 'Bangladesh', 'India', 'Pakistan', 'Nepal',
                'Sri Lanka', 'bhutan', 'maldiv'

    court_division  — Division or bench of the court.
      Examples: 'High Court Division', 'Appellate Division',
                'District Court', 'Labour Court', 'high court',
                'appellate', 'district'

    party1  — Name or partial name of the first party (petitioner/plaintiff).
      Examples: 'Bangladesh Environmental Lawyers', 'Ministry of',
                'BLAST', 'ASK', 'Government of Bangladesh', 'Rahim'
      NOTE: If only one party argument is given, the search checks for a
      match in BOTH the party1 AND party2 columns so no case is missed
      regardless of how the parties were recorded.

    party2  — Name or partial name of the second party (respondent/defendant).
      Examples: 'Secretary', 'Bangladesh Oil Gas', 'Director General',
                'Union Parishad', 'Ministry of Health', 'police'
      NOTE: When BOTH party1 and party2 are provided, the filter checks
      both orderings — (party1 in col_party1 AND party2 in col_party2)
      OR (party1 in col_party2 AND party2 in col_party1) — so no case
      is missed due to reversed party recording.

    bench  — Name of judge(s) or bench description.
      Examples: 'Justice Md. Ashfaqul Islam', 'Naima Haider',
                'Division Bench', 'Full Bench', 'Single Bench', 'islam'

    relevant_statute  — Name or partial name of a statute referenced in the case.
      Examples: 'Constitution of Bangladesh', 'Labour Act',
                'Environment Conservation Act', 'Code of Civil Procedure',
                'Penal Code', 'children act', 'disability welfare'

    ── RANGE FILTERS ────────────────────────────────────────────────────────
    All range filters accept a two-element list [start, end] (inclusive).
    Pass null/None for an open-ended bound (use ["2018", null] for 2018 onward).

    case_year_range  — Filter by the year the case was decided/filed.
      The case_year column stores plain integers as strings.
      Examples:
        ["2019", "2023"]   → cases from 2019 through 2023
        ["2020", "2020"]   → only cases from 2020
        ["2015", null]     → cases from 2015 onward
        [null, "2018"]     → cases up to and including 2018

    filing_date_range  — Filter by the date the case was filed (TEXT, YYYY-MM-DD).
      Examples:
        ["2021-01-01", "2021-12-31"]  → filed anywhere in 2021
        ["2020-06-01", null]          → filed on or after 1 June 2020
        [null, "2019-12-31"]          → filed on or before 31 Dec 2019

    judgement_date_range  — Filter by the date of the final judgement (TEXT, YYYY-MM-DD).
      Examples:
        ["2022-01-01", "2022-06-30"]  → judgement in the first half of 2022
        ["2023-03-15", null]          → judgement on or after 15 March 2023
        [null, "2020-12-31"]          → judgement on or before end of 2020

    rule_order_judgment_date_range  — Filter by the date of the rule/order/judgment
      (TEXT, YYYY-MM-DD). Useful for interlocutory orders or rule nisi dates.
      Examples:
        ["2021-07-01", "2021-09-30"]  → rule/order in Q3 2021
        ["2022-01-01", null]          → rule/order on or after 1 Jan 2022
        [null, "2021-06-30"]          → rule/order on or before 30 June 2021

    ── BOOLEAN FLAGS ────────────────────────────────────────────────────────

    supreme_court_cases_only  — When True, restricts results to cases whose
      case_link begins with 'https://supremecourt.gov.bd/', i.e. cases
      sourced from the Bangladesh Supreme Court website.
      Default: False (all cases are included regardless of their link).
    """
    if not _legal_db_ok:
        return [{"error": "Legal DB not available."}]

    query_vec = _embed_model.get_text_embedding(query)

    # ── Build dynamic WHERE clauses ───────────────────────────────────────
    filters: list[str] = []
    params: dict = {
        "vec":   json.dumps(query_vec),
        "limit": limit,
    }

    # Helper: add a case-insensitive substring filter on a single column
    def _add_substr(col: str, value: str, param_key: str) -> None:
        filters.append(f"LOWER({col}) LIKE LOWER(:_{param_key})")
        params[f"_{param_key}"] = f"%{value}%"

    # categorical single-column filters
    if case_type is not None:
        _add_substr("case_type", case_type, "case_type")

    if country is not None:
        _add_substr("country", country, "country")

    if court_division is not None:
        _add_substr("court_division", court_division, "court_division")

    if bench is not None:
        _add_substr("bench", bench, "bench")

    if relevant_statute is not None:
        _add_substr("relevant_statute", relevant_statute, "relevant_statute")

    # party matching logic
    # ── Case A: only party1 given — search in both columns ────────────────
    if party1 is not None and party2 is None:
        filters.append(
            "(LOWER(party1) LIKE LOWER(:_p1_only) OR LOWER(party2) LIKE LOWER(:_p1_only))"
        )
        params["_p1_only"] = f"%{party1}%"

    # ── Case B: only party2 given — search in both columns ────────────────
    elif party2 is not None and party1 is None:
        filters.append(
            "(LOWER(party1) LIKE LOWER(:_p2_only) OR LOWER(party2) LIKE LOWER(:_p2_only))"
        )
        params["_p2_only"] = f"%{party2}%"

    # ── Case C: both parties given — check both orderings ─────────────────
    elif party1 is not None and party2 is not None:
        filters.append("""
            (
                (LOWER(party1) LIKE LOWER(:_pa1) AND LOWER(party2) LIKE LOWER(:_pa2))
             OR (LOWER(party1) LIKE LOWER(:_pa2) AND LOWER(party2) LIKE LOWER(:_pa1))
            )
        """)
        params["_pa1"] = f"%{party1}%"
        params["_pa2"] = f"%{party2}%"

    # ── case_year_range ───────────────────────────────────────────────────
    # case_year is stored as a plain 4-digit integer string e.g. "2021".
    # Convert to a DATE (YYYY-01-01) for a real date comparison so that
    # "Not Available" and any non-numeric value yield NULL and are excluded.
    # The user bounds are also converted to YYYY-01-01 dates for symmetry.
    if case_year_range is not None:
        yr_start, yr_end = case_year_range[0], case_year_range[1]
        year_expr = (
            "CASE"
            " WHEN case_year REGEXP '^[0-9]{4}$'"
            "   THEN STR_TO_DATE(CONCAT(case_year, '-01-01'), '%Y-%m-%d')"
            " ELSE NULL"
            " END"
        )
        if yr_start is not None:
            filters.append(
                f"({year_expr} >= STR_TO_DATE(CONCAT(:_yr_start, '-01-01'), '%Y-%m-%d'))"
            )
            params["_yr_start"] = str(int(yr_start))
        if yr_end is not None:
            filters.append(
                f"({year_expr} <= STR_TO_DATE(CONCAT(:_yr_end, '-12-31'), '%Y-%m-%d'))"
            )
            params["_yr_end"] = str(int(yr_end))

    # ── date range helper (TEXT columns, real DATE comparison) ────────────
    def _date_expr(col: str) -> str:
        """
        Returns a SQL CASE expression that converts a TEXT date column to a
        DATE value, handling every common format found in the dataset:
          YYYY-MM-DD  or YYYY-M-D   (ISO / database export)
          D/M/YYYY    or DD/MM/YYYY (South-Asian / European slash)
          D-M-YYYY    or DD-MM-YYYY (South-Asian / European dash)
          M/D/YYYY    or MM/DD/YYYY (US slash — same regex, resolved by context)
        Rows that do not match any pattern (e.g. 'Not Available') return NULL
        and are therefore excluded from range comparisons automatically.
        Note: {{}} in the f-string literals produce literal {{ }} in the SQL,
        which are the regex quantifier braces required by TiDB/MySQL RE2.
        """
        return (
            f"CASE"
            # YYYY-MM-DD or YYYY-M-D
            f" WHEN {col} REGEXP '^[0-9]{{4}}-[0-9]{{1,2}}-[0-9]{{1,2}}$'"
            f"   THEN STR_TO_DATE({col}, '%Y-%m-%d')"
            # D/M/YYYY or DD/MM/YYYY
            f" WHEN {col} REGEXP '^[0-9]{{1,2}}/[0-9]{{1,2}}/[0-9]{{4}}$'"
            f"   THEN STR_TO_DATE({col}, '%d/%m/%Y')"
            # D-M-YYYY or DD-MM-YYYY
            f" WHEN {col} REGEXP '^[0-9]{{1,2}}-[0-9]{{1,2}}-[0-9]{{4}}$'"
            f"   THEN STR_TO_DATE({col}, '%d-%m-%Y')"
            # YYYY/MM/DD
            f" WHEN {col} REGEXP '^[0-9]{{4}}/[0-9]{{1,2}}/[0-9]{{1,2}}$'"
            f"   THEN STR_TO_DATE({col}, '%Y/%m/%d')"
            f" ELSE NULL"
            f" END"
        )

    def _add_date_range(col: str, date_range: list, prefix: str) -> None:
        """
        Adds date range filters for a TEXT column that may store dates in any
        common format.  The column value is converted to a real DATE via
        _date_expr() before comparison, so the range is a true date range —
        not a lexicographic string comparison.  Rows whose value cannot be
        parsed to a DATE (e.g. 'Not Available') return NULL from _date_expr
        and are automatically excluded by the >= / <= comparisons.
        The bound parameters must be passed as YYYY-MM-DD strings.
        """
        expr  = _date_expr(col)
        start, end = date_range[0], date_range[1]
        if start is not None:
            filters.append(
                f"({expr} >= STR_TO_DATE(:{prefix}_start, '%Y-%m-%d'))"
            )
            params[f"{prefix}_start"] = str(start)
        if end is not None:
            filters.append(
                f"({expr} <= STR_TO_DATE(:{prefix}_end, '%Y-%m-%d'))"
            )
            params[f"{prefix}_end"] = str(end)

    if filing_date_range is not None:
        _add_date_range("filing_date", filing_date_range, "_fd")

    if judgement_date_range is not None:
        _add_date_range("judgement_date", judgement_date_range, "_jd")

    if rule_order_judgment_date_range is not None:
        _add_date_range("rule_order_judgment_date", rule_order_judgment_date_range, "_rod")

    # ── supreme_court_cases_only ──────────────────────────────────────────
    if supreme_court_cases_only:
        filters.append("case_link LIKE '%https://supremecourt.gov.bd/%'")

    # ── Assemble final SQL ────────────────────────────────────────────────
    where_clause = ""
    if filters:
        where_clause = "WHERE " + "\n  AND ".join(filters)

    sql = text(f"""
        SELECT
            {_SELECT_COLS},
            VEC_COSINE_DISTANCE(embedding, :vec) AS similarity_distance
        FROM case_scenarios
        {where_clause}
        ORDER BY similarity_distance ASC
        LIMIT :limit
    """)

    with _engine.connect() as conn:
        rows = conn.execute(sql, params).mappings().all()
    return [dict(r) for r in rows]


# ============================================================
# UNIFIED TOOL REGISTRY
# ============================================================

def get_available_tools() -> list[dict]:
    """
    Return the complete list of tool schemas for all registered tools:
      - search_case_scenarios_by_keyword
      - search_case_scenarios_by_vector
    """
    return [

        # ---- Keyword search ------------------------------------------
        {
            "type": "function",
            "function": {
                "name": "search_case_scenarios_by_keyword",
                "description": (
                    "Full-text LIKE search across key text columns of the case_scenarios "
                    "database: short_description, facts, outcome, rule_order_judgment, "
                    "case_note, keywords, relevant_statute, area_of_law, bench, party1, party2. "
                    "Best for finding cases that contain a specific known legal term, phrase, "
                    "concept, or party name. "
                    "Examples: 'right to education', 'writ of mandamus', "
                    "'environmental pollution', 'labour rights', 'fundamental rights', "
                    "'contempt of court', 'Bangladesh Environmental Lawyers Association', "
                    "'Secretary Ministry of Health'. "
                    "Returns rows in insertion order (id ASC). "
                    "Set supreme_court_cases_only=true to restrict results to cases sourced "
                    "from the Bangladesh Supreme Court website (supremecourt.gov.bd)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "keyword": {
                            "type": "string",
                            "description": (
                                        "The term or phrase to search for across all major text columns. "
                                        "Examples: 'right to education', 'environmental pollution', "
                                        "'BLAST', 'writ petition', 'labour rights', 'contempt'."                                            
                                        "In case of searching for phrases, keep the phrase short limited to four words phrase at most."
                                        "Break the searching phrase into substrings, and then search for a specific substring of that phrasec, choosing the most important substring of that phrase,"
                                        "if the phrase you want to search for is too long or if you can not find a specific substring."
                                        )
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Maximum number of rows to return. Default: 10.",
                            "default": 10
                        },
                        "supreme_court_cases_only": {
                            "type": "boolean",
                            "description": (
                                "Optional. When true, restricts results to cases sourced from "
                                "the Bangladesh Supreme Court website "
                                "(case_link LIKE '%https://supremecourt.gov.bd/%'). "
                                "Default: false (all cases included regardless of their link). "
                                "Set to true when the user explicitly asks for Supreme Court "
                                "cases only, e.g. 'show only Supreme Court cases', "
                                "'Bangladesh Supreme Court judgements on land rights'."
                            ),
                            "default": False
                        }
                    },
                    "required": ["keyword"]
                }
            }
        },

        # ---- Vector / semantic search --------------------------------
        {
            "type": "function",
            "function": {
                "name": "search_case_scenarios_by_vector",
                "description": (
                    "Semantic similarity search over the case_scenarios database using "
                    "vector embeddings (TiDB VEC_COSINE_DISTANCE, BAAI/bge-small-en-v1.5). "
                    "Returns the most semantically relevant cases for a natural-language query, "
                    "ordered closest-first. "
                    "Best for open-ended legal questions: "
                    "'cases about environmental protection in Bangladesh', "
                    "'writ petitions challenging government land acquisition orders', "
                    "'cases involving rights of persons with disability', "
                    "'court orders on access to justice and legal aid', "
                    "'cases about child rights and education in South Asia'. "
                    "\n\n"
                    "All categorical filters use case-insensitive substring matching — "
                    "partial or imprecise input is fine. "
                    "All range filters accept a two-element list [start, end] (inclusive); "
                    "pass null for an open-ended bound."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {

                        "query": {
                            "type": "string",
                            "description": (
                                "Natural-language legal question or topic to search for. "
                                "Examples: "
                                "'cases about environmental protection in Bangladesh', "
                                "'writ petitions on disability rights', "
                                "'court orders compelling government action on health', "
                                "'cases involving freedom of speech and press freedom'."
                            )
                        },

                        "limit": {
                            "type": "integer",
                            "description": "Maximum number of results to return. Default: 5.",
                            "default": 5
                        },

                        "case_type": {
                            "type": "string",
                            "description": (
                                "Optional. Filter by type of legal proceeding. "
                                "Case-insensitive substring match. "
                                "Examples: 'Writ Petition', 'Civil', 'Criminal', "
                                "'Appeal', 'Revision', 'Contempt', 'PIL', 'Original Suit', "
                                "'writ', 'civil appeal'."
                            )
                        },

                        "country": {
                            "type": "string",
                            "description": (
                                "Optional. Filter by country where the case was filed. Only 'Bangladesh', 'India', 'Pakistan' are available in this database. DO NOT get out of this scope"
                                "Case-insensitive substring match. "
                                "Examples: 'Bangladesh', 'India', 'Pakistan'."
                            )
                        },

                        "court_division": {
                            "type": "string",
                            "description": (
                                "Optional. Filter by court division or level. "
                                "Case-insensitive substring match. "
                                "Examples: 'High Court Division', 'Appellate Division', "
                                "'District Court', 'Labour Court', 'high court', "
                                "'appellate', 'district', 'supreme court'."
                            )
                        },

                        "party1": {
                            "type": "string",
                            "description": (
                                "Optional. Filter by first party name (petitioner/plaintiff). "
                                "Case-insensitive substring match. "
                                "If only party1 is provided (party2 is omitted), the search "
                                "checks for a match in BOTH the party1 AND party2 columns, "
                                "so no case is missed regardless of how parties were recorded. "
                                "If both party1 and party2 are provided, both orderings are "
                                "checked: (party1→col1 AND party2→col2) OR (party1→col2 AND "
                                "party2→col1). "
                                "Examples: 'Bangladesh Environmental Lawyers', 'Ministry of', "
                                "'BLAST', 'ASK', 'Government of Bangladesh', 'Rahim', "
                                "'Secretary', 'Director General'."
                            )
                        },

                        "party2": {
                            "type": "string",
                            "description": (
                                "Optional. Filter by second party name (respondent/defendant). "
                                "Case-insensitive substring match. "
                                "If only party2 is provided (party1 is omitted), the search "
                                "checks for a match in BOTH the party1 AND party2 columns. "
                                "If both party1 and party2 are provided, both orderings are "
                                "checked to handle reversed party recording. "
                                "Examples: 'Secretary', 'Bangladesh Oil Gas', "
                                "'Director General', 'Union Parishad', "
                                "'Ministry of Health', 'police', 'government'."
                            )
                        },

                        "bench": {
                            "type": "string",
                            "description": (
                                "Optional. Filter by judge name(s) or bench description. "
                                "Case-insensitive substring match. "
                                "Examples: 'Justice Md. Ashfaqul Islam', 'Naima Haider', "
                                "'Division Bench', 'Full Bench', 'Single Bench', "
                                "'islam', 'haider', 'farid ahmed'."
                            )
                        },

                        "relevant_statute": {
                            "type": "string",
                            "description": (
                                "Optional. Filter by statute(s) referenced in the case. "
                                "Case-insensitive substring match. "
                                "Examples: 'Constitution of Bangladesh', 'Labour Act', "
                                "'Environment Conservation Act', 'Code of Civil Procedure', "
                                "'Penal Code', 'children act', 'disability welfare', "
                                "'Right to Information', 'Forest Act', 'Water Act'."
                            )
                        },

                        "case_year_range": {
                            "type": "array",
                            "items": {"type": ["integer", "string", "null"]},
                            "minItems": 2,
                            "maxItems": 2,
                            "description": (
                                "Optional. Filter by case year (inclusive). "
                                "Two-element list [start_year, end_year]. "
                                "Pass null for an open-ended bound. "
                                "case_year is stored as a plain integer string. "
                                "Examples: "
                                "[\"2019\", \"2023\"] → cases from 2019 through 2023; "
                                "[\"2020\", \"2020\"] → only cases from 2020; "
                                "[\"2015\", null]     → cases from 2015 onward; "
                                "[null, \"2018\"]     → cases up to and including 2018; "
                                "[2021, 2024]         → cases from 2021 through 2024 (ints also accepted)."
                            )
                        },

                        "filing_date_range": {
                            "type": "array",
                            "items": {"type": ["string", "null"]},
                            "minItems": 2,
                            "maxItems": 2,
                            "description": (
                                "Optional. Filter by filing date (inclusive). "
                                "Two-element list [start_date, end_date] in YYYY-MM-DD format. "
                                "Pass null for an open-ended bound. "
                                "Examples: "
                                "[\"2021-01-01\", \"2021-12-31\"] → filed anywhere in 2021; "
                                "[\"2020-06-01\", null]           → filed on or after 1 June 2020; "
                                "[null, \"2019-12-31\"]           → filed on or before 31 Dec 2019; "
                                "[\"2018-01-01\", \"2022-12-31\"] → filed between 2018 and 2022."
                            )
                        },

                        "judgement_date_range": {
                            "type": "array",
                            "items": {"type": ["string", "null"]},
                            "minItems": 2,
                            "maxItems": 2,
                            "description": (
                                "Optional. Filter by judgement date (inclusive). "
                                "Two-element list [start_date, end_date] in YYYY-MM-DD format. "
                                "Pass null for an open-ended bound. "
                                "Examples: "
                                "[\"2022-01-01\", \"2022-06-30\"] → judgement in H1 2022; "
                                "[\"2023-03-15\", null]           → judgement on or after 15 Mar 2023; "
                                "[null, \"2020-12-31\"]           → judgement on or before end of 2020; "
                                "[\"2019-07-01\", \"2021-06-30\"] → judgement in a 2-year window."
                            )
                        },

                        "rule_order_judgment_date_range": {
                            "type": "array",
                            "items": {"type": ["string", "null"]},
                            "minItems": 2,
                            "maxItems": 2,
                            "description": (
                                "Optional. Filter by the date of the rule, order, or judgment "
                                "(interlocutory or rule nisi dates). Inclusive. "
                                "Two-element list [start_date, end_date] in YYYY-MM-DD format. "
                                "Pass null for an open-ended bound. "
                                "Examples: "
                                "[\"2021-07-01\", \"2021-09-30\"] → rule/order in Q3 2021; "
                                "[\"2022-01-01\", null]           → rule/order on or after 1 Jan 2022; "
                                "[null, \"2021-06-30\"]           → rule/order on or before 30 Jun 2021; "
                                "[\"2020-01-01\", \"2020-12-31\"] → rule/order anywhere in 2020."
                            )
                        },

                        "supreme_court_cases_only": {
                            "type": "boolean",
                            "description": (
                                "Optional. When true, restricts results to cases sourced from "
                                "the Bangladesh Supreme Court website "
                                "(case_link LIKE '%https://supremecourt.gov.bd/%'). "
                                "Default: false (all cases included regardless of their link). "
                                "Set to true when the user explicitly asks for Supreme Court "
                                "cases only, e.g. 'show only Supreme Court cases', "
                                "'Bangladesh Supreme Court judgements on land rights'."
                            ),
                            "default": False
                        },

                    },
                    "required": ["query"]
                }
            }
        },

    ]


# ---- Master dispatch map ----------------------------------------
_TOOLS_MAP = {
    "search_case_scenarios_by_keyword": search_case_scenarios_by_keyword,
    "search_case_scenarios_by_vector":  search_case_scenarios_by_vector,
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