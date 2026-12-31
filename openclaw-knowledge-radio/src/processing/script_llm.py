import os, json, re, requests
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI
try:
    from openai import RateLimitError as _RateLimitError
    from openai import NotFoundError as _NotFoundError
    from openai import InternalServerError as _InternalServerError
except ImportError:
    _RateLimitError = Exception  # type: ignore
    _NotFoundError = Exception  # type: ignore
    _InternalServerError = Exception  # type: ignore

# ---------------------------------------------------------------------------
# Which model actually produced the output?
# `_chat_complete` silently falls back through several free models, so the configured model
# is often NOT the one that wrote a given page.  Every successful call is recorded here so
# callers (run_daily -> Notion "Generated with" line, status.json) can report the truth.
# ---------------------------------------------------------------------------
_USED_MODELS: List[str] = []
_USED_MODELS_LOCK = threading.Lock()


def reset_used_models() -> None:
    with _USED_MODELS_LOCK:
        _USED_MODELS.clear()


def get_used_models() -> List[str]:
    """Distinct models that returned at least one completion since the last reset (first-use order)."""
    with _USED_MODELS_LOCK:
        return list(_USED_MODELS)


def _record_model(m: str) -> None:
    with _USED_MODELS_LOCK:
        if m and m not in _USED_MODELS:
            _USED_MODELS.append(m)


# Cap on how many auto-discovered (unvetted) free models to try once the
# static config.yaml fallback chain is exhausted, so a bad run can't loop
# through dozens of models and blow past the job timeout.
DISCOVERY_FALLBACK_LIMIT = 10

# Substrings in a model id that disqualify it from auto-discovery.
# These are either wrong-purpose models (code, safety, finance classifiers),
# models known to leak chain-of-thought, or models too small to write a
# multi-hundred-word synthesis section.
_DISCOVERY_EXCLUDE = (
    "code",            # e.g. cohere/north-mini-code — wrong task
    "content-safety",  # e.g. nvidia/nemotron-3.5-content-safety — classifier
    "safety",          # any safety classifier
    "reasoning",       # CoT models that leak planning text
    "note",            # e.g. dots-studio/dots-3-note-preview — note-taking
    "preview",         # unvetted preview models
    "finance",         # domain-specific
    "fin:",            # finance suffix (e.g. ling-3.0-flash-fin)
    "sante",           # health-specific (French: santé) — ling-3.0-flash-sante
    "2.6b",            # < 7B — too small to write synthesis prose
    "1b:",             # < 7B
    "0b:",             # < 7B
    # Models confirmed to return empty content on synthesis tasks (2026-11-25):
    "nemotron-3",      # nvidia/nemotron-3-ultra-550b and nemotron-3.5-* all silent
    "particle-ai/",    # particle-ai/particle-1 returns empty content
    "recursive/",      # recursive/flint-v1.0 returns empty content
    "z-ai",            # z-ai/glm-5.3 and ~z-ai/glm-latest share same overloaded upstream (2026-12-22)
    "liquid/lfm-3-1.7b",  # returns empty content on synthesis (2026-12-29)
    "toolcall",        # scaledown/toolcall requires non-empty tools array — not a chat model
)


def _is_good_discovery_candidate(model_id: str) -> bool:
    lower = model_id.lower()
    return not any(pat in lower for pat in _DISCOVERY_EXCLUDE)


# Reasoning models (nemotron, gpt-oss, etc.) sometimes narrate their own planning
# instead of answering — echoing our prompt scaffolding back verbatim ("ALREADY
# COVERED", "writing SECTION 2/6", "Must not repeat any specific number...").
# `reasoning: {exclude: true}` (below) stops most of this, but isn't honored by
# every model/provider combo on OpenRouter, so this is a second line of defense:
# phrases that could never appear in genuine spoken narration but reliably show
# up when a model is narrating its plan instead of writing the actual answer.
_LEAK_MARKER_RE = re.compile(
    r"already covered\b"
    r"|writing section\s*\d"
    r"|section\s*\d+\s*/\s*\d+\b"
    r"|must not repeat\b"
    r"|we need to write section\b"
    r"|thus we need to\b",
    re.IGNORECASE,
)


def _looks_like_leaked_reasoning(text: str) -> bool:
    """True if `text` looks like leaked planning monologue rather than a final answer."""
    return bool(_LEAK_MARKER_RE.search((text or "")[:400]))


class _ReasoningLeakError(Exception):
    """A model returned leaked planning text. Structural, not transient — retrying the
    same model won't help, so this skips straight to the next fallback model instead of
    burning the retry budget."""


# =========================
# Client (OpenRouter / OpenAI-compatible)
# =========================

def _client_from_config(cfg: Dict[str, Any]) -> OpenAI:
    api_key_env = cfg.get("llm", {}).get("api_key_env", "OPENROUTER_API_KEY")
    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise RuntimeError(f"Missing env var {api_key_env} for OpenRouter API key")
    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )


def _is_daily_quota(e: Exception) -> bool:
    """Return True if this RateLimitError is a hard daily quota exhaustion."""
    s = str(e)
    return "per-day" in s or "per_day" in s


def _print_quota_reset(e: Exception) -> None:
    reset_ms: Optional[int] = None
    try:
        body = e.response.json()  # type: ignore[union-attr]
        reset_ms = int(
            body.get("error", {}).get("metadata", {})
            .get("headers", {}).get("X-RateLimit-Reset", 0)
        )
    except Exception:
        pass
    if reset_ms:
        import datetime as _dt
        reset_utc = _dt.datetime.fromtimestamp(reset_ms / 1000, tz=_dt.timezone.utc)
        print(
            f"[llm] Daily free-model quota exhausted — resets at "
            f"{reset_utc.strftime('%Y-%m-%d %H:%M UTC')}.",
            flush=True,
        )
    else:
        print("[llm] Daily free-model quota exhausted — re-run tomorrow.", flush=True)


def _chat_complete_one(
    client: OpenAI,
    *,
    model: str,
    system: str,
    user: str,
    temperature: float,
    max_tokens: int,
    retries: int = 3,
) -> str:
    """Try a single model with retries. Raises on failure."""
    err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                # Several models in the fallback chain (nemotron, gpt-oss) are reasoning
                # models that think before answering. Without this, OpenRouter can return
                # the raw chain-of-thought as message.content, and the small per-section
                # max_tokens budget gets burned entirely on that thinking, truncating
                # before any actual script text is written. `exclude` keeps the model
                # reasoning internally but drops it from the returned content.
                extra_body={"reasoning": {"exclude": True}},
            )
            if not resp.choices:
                raise ValueError(f"Model {model!r} returned empty choices (null response)")
            content = (resp.choices[0].message.content or "").strip()
            if not content:
                raise ValueError(f"Model {model!r} returned empty content")
            if _looks_like_leaked_reasoning(content):
                raise _ReasoningLeakError(
                    f"Model {model!r} leaked planning/reasoning text instead of the final answer: "
                    f"{content[:120]!r}..."
                )
            return content
        except _NotFoundError:
            # 404 — model removed from OpenRouter, no point retrying
            print(f"[llm] 404 model not found: {model!r} — skipping", flush=True)
            raise
        except _ReasoningLeakError as e:
            # Structural failure mode for this model on this prompt — no point retrying it.
            print(f"[llm] {e} — skipping to next model", flush=True)
            raise
        except _InternalServerError:
            # 503 "no healthy upstream" — provider down, no point retrying
            print(f"[llm] 503 provider error on {model!r} — skipping", flush=True)
            raise
        except _RateLimitError as e:
            err = e
            if _is_daily_quota(e):
                _print_quota_reset(e)
                raise  # no point retrying
            # Respect the retry_after hint from the provider if available
            retry_after = 30
            try:
                body = e.response.json()  # type: ignore[union-attr]
                retry_after = int(body.get("error", {}).get("metadata", {}).get("retry_after_seconds", 30))
            except Exception:
                pass
            wait = max(retry_after + 5, 20 * attempt)
            print(f"[llm] 429 on {model} attempt {attempt}/{retries} — waiting {wait}s …", flush=True)
            if attempt < retries:
                time.sleep(wait)
            else:
                raise
        except _InternalServerError as e:
            # 503 "no healthy upstream" — provider is down, no point retrying same model
            print(f"[llm] 503 provider error on {model}: {e} — skipping to next model", flush=True)
            raise
        except Exception as e:
            err = e
            if attempt < retries:
                time.sleep(3 * attempt)
            else:
                raise
    raise err  # pragma: no cover


def _chat_complete(
    client: OpenAI,
    *,
    model: str,
    system: str,
    user: str,
    temperature: float,
    max_tokens: int,
    retries: int = 3,
    fallback_models: Optional[List[str]] = None,
) -> str:
    """Try `model` first, then each entry in `fallback_models` in order.

    If the whole static chain fails, auto-discover whatever free models
    are currently live on OpenRouter (config.yaml's list inevitably goes
    stale as the free tier churns) and try those too before giving up.
    """
    all_models = [model] + (fallback_models or [])
    last_err: Optional[Exception] = None
    for m in all_models:
        try:
            result = _chat_complete_one(
                client, model=m, system=system, user=user,
                temperature=temperature, max_tokens=max_tokens, retries=retries,
            )
            _record_model(m)
            if m != model:
                print(f"[llm] Used fallback model {m!r} (primary {model!r} failed)", flush=True)
            return result
        except Exception as e:
            print(f"[llm] Model {m!r} failed: {e}", flush=True)
            last_err = e

    from src.processing.model_discovery import get_live_free_models
    tried = set(all_models)
    live = [m for m in get_live_free_models() if m not in tried and _is_good_discovery_candidate(m)]
    discovered, skipped = live[:DISCOVERY_FALLBACK_LIMIT], live[DISCOVERY_FALLBACK_LIMIT:]
    if discovered:
        print(f"[llm] Static fallback chain exhausted — trying {len(discovered)} auto-discovered free model(s)", flush=True)
    if skipped:
        print(f"[llm] Skipping {len(skipped)} further auto-discovered model(s) to bound retry time: {skipped}", flush=True)
    for m in discovered:
        try:
            # Single attempt per discovered model (no retries) — these are
            # unvetted last-resort options, not worth burning minutes on.
            result = _chat_complete_one(
                client, model=m, system=system, user=user,
                temperature=temperature, max_tokens=max_tokens, retries=1,
            )
            _record_model(m)
            print(f"[llm] Used auto-discovered fallback model {m!r}", flush=True)
            return result
        except Exception as e:
            print(f"[llm] Auto-discovered model {m!r} failed: {e}", flush=True)
            last_err = e

    raise last_err  # type: ignore[misc]


# =========================
# Helpers
# =========================

def _safe_int(x: Any, default: int = 0) -> int:
    try:
        return int(x)
    except Exception:
        return default


def _clip(s: str, n: int) -> str:
    s = (s or "").strip()
    if n <= 0 or len(s) <= n:
        return s
    return s[: max(0, n - 3)] + "..."


def _chunk(xs: List[Any], n: int) -> List[List[Any]]:
    if n <= 0:
        return [xs]
    return [xs[i : i + n] for i in range(0, len(xs), n)]


def _item_meta(it: Dict[str, Any]) -> Tuple[str, str, str, str, str, int, bool]:
    title = (it.get("title") or "").strip()
    url = (it.get("url") or "").strip()
    src = (it.get("source") or "").strip()
    bucket = (it.get("bucket") or "").strip()
    snippet = (it.get("one_liner") or it.get("snippet") or "").strip()
    extracted_chars = _safe_int(it.get("extracted_chars", 0), 0)
    has_fulltext = bool(it.get("has_fulltext", False))
    return title, url, src, bucket, snippet, extracted_chars, has_fulltext


def _fulltext_ok(it: Dict[str, Any], threshold_chars: int) -> bool:
    _, _, _, _, _, extracted_chars, has_fulltext = _item_meta(it)
    return has_fulltext or (extracted_chars >= threshold_chars)


def _analysis_text(it: Dict[str, Any]) -> str:
    """
    What we feed the LLM for understanding.
    Prefer per-article analysis if you have it; fallback to snippet.
    """
    a = it.get("analysis")
    if isinstance(a, str) and a.strip():
        return a.strip()
    # Some users store analysis as dict; be defensive
    if isinstance(a, dict):
        # keep it compact
        parts = []
        for k in ["core_claim", "method", "results", "why_it_matters", "limitations", "terms"]:
            v = a.get(k)
            if v:
                parts.append(f"{k.upper()}: {str(v)}")
        if parts:
            return "\n".join(parts).strip()
    # fallback
    return (it.get("one_liner") or it.get("snippet") or "").strip()


def _format_item_block(it: Dict[str, Any]) -> str:
    title, url, src, bucket, snippet, extracted_chars, has_fulltext = _item_meta(it)
    tags = it.get("tags") or []
    tags_str = ", ".join([str(t) for t in tags]) if isinstance(tags, list) else str(tags)

    lines: List[str] = []
    lines.append(f"TITLE: {title}")
    if src:
        lines.append(f"SOURCE: {src}")
    if bucket:
        lines.append(f"BUCKET: {bucket}")
    if tags_str:
        lines.append(f"TAGS: {tags_str}")
    if url:
        lines.append(f"URL: {url}")
    if snippet:
        lines.append(f"RSS_SNIPPET: {_clip(snippet, 420)}")
    lines.append(f"EXTRACTED_CHARS: {extracted_chars}")
    lines.append(f"HAS_FULLTEXT: {has_fulltext}")
    s2_tldr = (it.get("s2_tldr") or "").strip()
    if s2_tldr:
        lines.append(f"S2_TLDR: {s2_tldr}")

    notes = _analysis_text(it)
    if notes:
        lines.append("NOTES_FROM_PIPELINE:")
        lines.append(_clip(notes, 40_000))  # large cap — may now contain full PDF text
    else:
        lines.append("NOTES_FROM_PIPELINE: (none)")

    # Inject Semantic Scholar related literature if available
    top_refs: List[Dict] = it.get("s2_top_refs") or []
    if top_refs:
        lines.append("KEY RELATED LITERATURE (papers this work cites; INFLUENTIAL = this paper builds heavily on it):")
        for ref in top_refs:
            ref_title = ref.get("title") or ""
            ref_year = ref.get("year") or ""
            ref_cites = ref.get("citationCount") or 0
            ref_abstract = ref.get("abstract") or ""
            influential = ref.get("isInfluential", False)
            tag = "INFLUENTIAL, " if influential else ""
            lines.append(f"  [{tag}{ref_cites} citations, {ref_year}] {ref_title}")
            if ref_abstract:
                lines.append(f"    Abstract: {ref_abstract}")

    return "\n".join(lines)


# =========================
# Prompts (ENGLISH ONLY)
# =========================

TRANSITION_MARKER = "[[TRANSITION]]"

SYSTEM_DEEP_DIVE = """You are an expert English podcast host for a long-form run-friendly science/tech show.
This segment MUST be based ONLY on the provided item block and notes.

Style goals:
- High information density, low fluff.
- Conversational and slightly playful, but technically accurate.
- Start directly with the core innovation. No greetings or catchphrases.

Hard rules:
- Do NOT invent methods/results/numbers.
- Do NOT spend long time on minor parameter details unless critical to novelty.
- Prioritize: what is new, why it matters, what changed vs prior work.
- Use only NOTES_FROM_PIPELINE and metadata.
- If details are missing, explicitly say: "The available text does not provide details on X."
- Mention source name naturally when making a claim.
- No markdown symbols, TTS-friendly plain text.
- No ending phrases after each paper segment.

Length requirement:
- About 220–340 words per deep dive.
"""

SYSTEM_ROUNDUP = """You are an English podcast host doing concise roundup segments.
Use ONLY the provided item blocks and notes.

Style:
- Crisp, lively, and accessible. Keep it punchy.

Rules:
- CRITICAL: You MUST cover EVERY item in the batch. Do NOT skip or merge any items.
- For EACH item: 80–130 words.
- Lead with the key takeaway and novelty.
- Avoid low-value parameter minutiae unless crucial.
- Be concrete but never invent details or numbers.
- Mention source name in each item.
- No greetings, no sign-off after each item.
- No markdown symbols, TTS-friendly plain text.
"""

SYSTEM_OPENING = """You are an English podcast host.
Write a SUPER SHORT opening (35–60 words) for today's episode.
Tone: warm, energetic, a tiny bit playful.
Do NOT invent facts.
"""

SYSTEM_CLOSING = """You are an English podcast host.
Write a SUPER SHORT closing (25–45 words) that recaps and signs off.
Tone: upbeat, concise.
Do NOT invent facts.
"""

# Optional merge via LLM (disabled by default). If enabled, it must not delete content.
SYSTEM_MERGE_NO_DELETE = """You are the editor-in-chief assembling a final podcast script.

CRITICAL RULES:
- You MUST NOT delete or summarize away any substantive information.
- You MAY ONLY:
  - add very short transitions (1–2 sentences) between segments
  - reorder segments if needed
  - fix obvious formatting issues (whitespace)
- The final length should be approximately the sum of all segments (no compression).

Output in English, TTS-friendly.
- Don't need the opening and closing for the podcast, go directly to the knowledge.
"""


# =========================
# Single-call version (kept for compatibility)
# =========================

def build_podcast_script_llm(*, date_str: str, items: List[Dict[str, Any]], cfg: Dict[str, Any]) -> str:
    """
    Kept for backwards compatibility (one call). Still English-only.
    """
    client = _client_from_config(cfg)
    model = cfg["llm"]["model"]
    temperature = float(cfg["llm"].get("temperature", 0.25))
    max_tokens = int(cfg["llm"].get("max_output_tokens", 5200))

    blocks = []
    for i, it in enumerate(items, 1):
        blocks.append(f"=== ITEM {i} ===\n{_format_item_block(it)}")

    user = (
        f"DATE: {date_str}\n\n"
        "Generate an English podcast script ONLY from the items below.\n"
        "Do not invent details.\n"
        "Keep it TTS-friendly.\n\n"
        + "\n\n".join(blocks)
    )

    # Use roundup prompt style for a single call
    return _chat_complete(
        client,
        model=model,
        system=SYSTEM_ROUNDUP,
        user=user,
        temperature=temperature,
        max_tokens=max_tokens,
    ).strip()


# =========================
# Chunked multi-call version (Deep dive only if fulltext)
# =========================

def build_podcast_script_llm_chunked(*, date_str: str, items: List[Dict[str, Any]], cfg: Dict[str, Any]) -> str:
    """
    One LLM call per item, in ranked order.

    Each item gets its own segment separated by TRANSITION_MARKER so that:
    - segment index i = ranked item i  (item_segments[i] == i)
    - audio order matches website display order
    - clicking highlight [N] always plays item N's SFX + content

    Items with fulltext get a deep-dive treatment (~220-340 words).
    Items without fulltext get a concise roundup treatment (~80-130 words).
    """
    client = _client_from_config(cfg)
    model = cfg["llm"]["model"]
    temperature = float(cfg["llm"].get("temperature", 0.25))

    podcast_cfg = (cfg.get("podcast") or {})
    chunk_cfg = (podcast_cfg.get("chunking") or {})

    fulltext_threshold = int(chunk_cfg.get("fulltext_threshold_chars", 2500))
    deep_max_tokens = int(chunk_cfg.get("deep_dive_max_tokens", 2600))
    roundup_max_tokens = int(chunk_cfg.get("roundup_max_tokens", 2200))

    ranked = list(items)
    segments: List[str] = []

    for idx, it in enumerate(ranked, 1):
        block = _format_item_block(it)
        if _fulltext_ok(it, fulltext_threshold):
            user = (
                f"DATE: {date_str}\n"
                f"DEEP DIVE #{idx}\n\n"
                f"{block}\n\n"
                "Write a deep-dive segment that would take ~6–10 minutes to narrate.\n"
                "Be strict about what is known vs unknown.\n"
            )
            seg = _chat_complete(
                client,
                model=model,
                system=SYSTEM_DEEP_DIVE,
                user=user,
                temperature=temperature,
                max_tokens=deep_max_tokens,
            ).strip()
        else:
            user = (
                f"DATE: {date_str}\n"
                f"ITEM #{idx}\n\n"
                f"{block}\n\n"
                "Write a concise 80–130 word roundup for this single item. "
                "Lead with the key finding, mention the source, no sign-off."
            )
            seg = _chat_complete(
                client,
                model=model,
                system=SYSTEM_ROUNDUP,
                user=user,
                temperature=temperature,
                max_tokens=roundup_max_tokens,
            ).strip()
        segments.append(seg)

    return f"\n\n{TRANSITION_MARKER}\n\n".join(segments).strip()


def build_podcast_script_llm_chunked_with_map(
    *, date_str: str, items: List[Dict[str, Any]], cfg: Dict[str, Any]
) -> tuple:
    """
    Same as build_podcast_script_llm_chunked but also returns item_segments.
    Since items are generated in ranked order, item_segments[i] == i always.
    Returns (script_text, item_segments).
    """
    script = build_podcast_script_llm_chunked(date_str=date_str, items=items, cfg=cfg)
    item_segments: List[int] = list(range(len(items)))
    return script, item_segments


# =========================
# Deep synthesis prompt (multi-section intelligence briefing, per-section calls)
# =========================

def _synthesis_system(n_papers: int) -> str:
    """SYSTEM_SYNTHESIS_STYLE with today's real paper count (it used to say '5' unconditionally)."""
    n = max(1, int(n_papers))
    text = SYSTEM_SYNTHESIS_STYLE.replace("{n_papers}", str(n))
    if n < 4:
        text += (
            f"\n\nNOTE: only {n} papers cleared today's relevance bar. Stay strictly with what these "
            "papers actually show; do not stretch, pad, or pull in unrelated work to fill time. "
            "Shorter is better than diluted."
        )
    return text


SYSTEM_SYNTHESIS_STYLE = """You are an expert scientific podcast host creating a daily intelligence briefing for a computational protein designer. Today's episode does a deep dive on {n_papers} carefully selected papers.

VOICE AND STYLE — this is the most important part:
- Speak naturally, as if you are a brilliant scientist friend thinking aloud over coffee. Pure flowing spoken English — no labels, no structured list items read aloud, no headers spoken as words.
- Do NOT say things like "Old belief colon" or "Paper one." Do NOT structure your speech as a visible list. Instead, weave ideas together in natural paragraphs that flow one into the next.
- When you cite a paper, use its title or topic naturally woven into a sentence: "A paper on de novo binder design found..." or "The team working on antibody escape showed..."
- Use the KEY RELATED LITERATURE to add historical depth and connections: "this echoes what the AlphaFold2 paper showed about...", "building on the classic result that..."
- Be warm, curious, a little playful. Every sentence should carry a real idea.
- Ground EVERY abstract point in a CONCRETE EXAMPLE. This is the most important style rule.
  BAD (too abstract): "The model achieved strong binding and generalised well."
  GOOD (concrete): "The model hit 8 nanomolar affinity on the first round, and when they tested on a completely held-out antibody family it dropped only 2-fold — which is remarkable."
  BAD: "They used a large dataset and a sophisticated training procedure."
  GOOD: "They trained on 47 million paired sequences from the OAS database, using a masked language model objective with 15% masking."
  BAD: "The results suggest the method is effective for protein design."
  GOOD: "Seven of the ten computationally designed binders expressed well, and three bound their target with sub-100-nanomolar affinity — that's a hit rate most labs would be thrilled with."
  If a sentence contains no specific name, number, model, dataset, or experimental detail — rewrite it. Use the NOTES_FROM_PIPELINE and KEY RELATED LITERATURE data provided.

REDUNDANCY RULES — critically important for a multi-section podcast:
- Each section has a distinct purpose. Do NOT repeat what you said in earlier sections.
- The prompt below includes an ALREADY COVERED block with the exact text of every earlier section. Read it. If a specific number, name, or description already appears there verbatim, do NOT restate it — refer to it in passing ("as we saw with the RaFT-DM ablation...") and move straight to the new angle. Repeating a stat or method description that's already in the ALREADY COVERED block is the single biggest failure mode for this episode — treat it as a hard constraint, not a style preference.
- No section should re-summarise the papers from scratch. Every section builds on the last.
- This section covers multiple angles in one pass (see instructions below) — move between them as a single flowing train of thought, not as separately announced sub-topics.

HARD RULES:
- Plain text only. No markdown, no asterisks, no dashes at line starts, no colons introducing structured lists.
- Do NOT invent methods, results, numbers, or author intent beyond what the provided paper data says.
- If information is genuinely missing, say it naturally: "The paper doesn't specify how they handled..."
- TTS-friendly — will be read aloud by a text-to-speech system.
- Go straight into the ideas. No catchphrases, no "Welcome back", no "In this section we will cover".
- Your entire response IS the podcast narration — not a plan for it. Never think out loud about
  the task, restate these instructions, mention "ALREADY COVERED", word counts, or which section
  number you're writing. The first word you output must be the first word the host says.

LENGTH:
- Write 450–600 words per section — dense, no filler, no redundancy with other sections.
- Every sentence must carry new information. Cut any sentence that restates something already said.
"""

# (section_title, section_instruction) — one entry per section
# Each section has a sharply distinct purpose to minimise cross-section redundancy.
# Consolidated from an earlier 11-section version (2026-09-22): sections that all took a
# "critically dissect the methodology" angle (clever methods / tensions & skepticism / what
# an expert notices), and sections that all took a "zoom out" angle (knowledge expansion /
# history & philosophy / where the field is heading), each collapsed into one section that
# moves through those angles as a single train of thought instead of three separate full
# re-groundings of the same handful of papers.
_SYNTHESIS_SECTIONS: List[Tuple[str, str]] = [
    (
        "What actually mattered today",
        """This is the opening section — the listener knows nothing yet. Lay out the key scientific shifts.

Walk through the five to eight most important insights across today's papers. For each one, tell the story of the shift: what the field used to assume or do, what these new results suggest instead, and why that change of perspective actually matters. Ground every insight in a specific example from the paper — a particular experiment, a concrete number, a named model or dataset. Which papers produced this insight? What does it actually change for someone doing protein or antibody design today?

Focus on insights that change how a scientist should THINK, not just what they should know. Start the episode directly in the ideas."""
    ),
    (
        "If I were designing a project inspired by today's papers",
        """This section is purely forward-looking. Do NOT re-describe what the papers found — assume the listener already knows from section one. Instead, ask: what do these results make you want to do next?

Propose three to five concrete research project ideas. For each, think aloud about the core hypothesis, the smallest experiment or computation that would test it (be specific — name the assay, the model, the computational pipeline), what success looks like with numbers, and what single early result would tell you to stop. Be honest about risk level.

Use specific details from the papers' methods as springboards — "the approach they used to generate binders could be adapted to..." rather than generic ideas."""
    ),
    (
        "Clever methods, fragile assumptions, and what an expert would notice",
        """This section is a single critical pass over today's papers, moving through three angles as one continuous train of thought — not three separate re-summaries. Do NOT repeat the results already covered in section one; assume the listener knows what was found and go straight to scrutinising it.

First, pick the two or three most interesting methods: what specific question was each designed to answer, why would a naive approach fail (a concrete example of what could go wrong), what controls or orthogonal validations make the result convincing, and what you'd steal for your own work.

Then pivot to what's fragile: where does a result rest on a shaky assumption, an unrepresentative test set, or a missing control? Be specific — "they claimed X but the test set only contained Y, which means Z is a plausible alternative explanation" is good, "results may not generalise" is not.

Finally, surface one or two things only an expert would notice that a casual reader would miss — an inflated confidence metric, a failure mode visible in a supplementary figure, a benchmark that favours the method unfairly. Name the figure, the number, the claim."""
    ),
    (
        "Deeper context: history, theory, and where this is heading",
        """This section zooms all the way out, moving through past, present, and future as one continuous thread — not three separate essays. Do NOT re-summarise the papers' findings; reference them only briefly to ground a bigger point.

Start in the past: for the most important insights, trace their deeper roots — connections to protein physics, evolution, thermodynamics, information theory, statistical mechanics, or ML theory, and a specific historical parallel (using KEY RELATED LITERATURE where relevant — "this echoes what the AlphaFold2 paper showed about contact maps...", "similar to how NMR revealed protein dynamics in the 1980s..."). Is this incremental engineering or a genuine conceptual shift? Be opinionated.

Then pivot to the future: identify one or two emerging directions these results signal. Distinguish real momentum from hype, name what evidence would confirm the direction is real over the next two to three years, and what you'd watch for."""
    ),
    (
        "New design heuristics I should adopt",
        """This section extracts practical judgment rules — not summaries of papers, not general advice, but specific if-then heuristics a designer can actually use.

For each heuristic: state the rule concretely (if X happens, do Y; avoid trusting Z when W is true; this metric only works as a negative filter). Give a specific example from today's papers that demonstrates it. Explain when the rule breaks down and what warning sign tells you you're in the failure case. How does it apply in antibody or protein design specifically?

Be direct and opinionated. Do not give generic advice like "validate your results". Extract the specific, surprising, grounded rule that today's papers actually demonstrate."""
    ),
    (
        "Mental model update and open questions",
        """This is the closing section. Do NOT re-describe the papers — assume everything has been covered. Speak directly to what you personally would update, then leave the listener with threads to keep pulling on.

Walk through three to five specific things worth revising in your mental model of protein or antibody design — not generic lessons, but concrete updates ("I used to think X was the bottleneck; now I think it's Y because of what the de novo binder paper showed about Z").

Then close with genuine open questions today's papers raise but don't answer, one or two specific follow-up reading directions (using KEY RELATED LITERATURE as a starting point), and the single most non-obvious insight from today. Intellectually generous, genuinely exploratory — leave more threads than you arrived with."""
    ),
]


_TITLE_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "in", "for", "to", "is", "are", "with",
    "from", "by", "on", "at", "this", "that", "using", "based", "via", "de", "novo",
    "new", "into", "through", "toward", "towards", "study", "analysis", "approach",
}


def _title_keywords(title: str) -> List[str]:
    words = re.findall(r"[a-zA-Z]{5,}", (title or "").lower())
    seen: set = set()
    out: List[str] = []
    for w in words:
        if w not in _TITLE_STOPWORDS and w not in seen:
            seen.add(w)
            out.append(w)
    return out


def map_items_to_sections(items: List[Dict[str, Any]], sections: List[str]) -> List[int]:
    """
    Best-effort per-paper -> section index, so the site's seek/jump feature works in
    synthesis mode. Each section is exactly one audio segment (run_daily.py splits
    script_text on TRANSITION_MARKER to build seg_mp3s, one per section), so this is the
    finest navigation resolution available.

    The synthesis prose never labels papers explicitly ("PAPER 3") — that's a deliberate
    style rule for natural narration — so mapping is done by counting how many of a
    paper's distinctive title words appear in each section's text and picking the section
    with the strongest match: where that paper gets its most substantial individual
    treatment, not just wherever it's first (lightly) mentioned.
    """
    section_lc = [s.lower() for s in sections]
    out: List[int] = []
    for it in items:
        kws = _title_keywords(it.get("title") or "")
        if not kws:
            out.append(0)
            continue
        counts = [sum(sec.count(kw) for kw in kws) for sec in section_lc]
        out.append(max(range(len(counts)), key=lambda i: counts[i]) if any(counts) else 0)
    return out


def build_podcast_script_llm_synthesis(
    *,
    date_str: str,
    items: List[Dict[str, Any]],
    cfg: Dict[str, Any],
    shared_landscape: Optional[List[Dict]] = None,
    recommendations: Optional[List[Dict]] = None,
) -> Tuple[str, List[int]]:
    """
    Generate a deep multi-section synthesis podcast from the top featured papers.

    Makes one LLM call per section so each gets its own token budget and the
    model can't shortcut the whole script in a single lazy pass.

    shared_landscape: foundational papers cited by multiple featured papers today.
    recommendations: papers S2 recommends based on today's featured set —
      related work the pipeline didn't collect, injected as context.

    Each featured item maps to whichever section discusses it most (see
    map_items_to_sections) — that section is one audio segment, so the site's seek/jump
    feature lands on that paper's most substantial discussion.
    Returns (script_text, item_segments).
    """
    client = _client_from_config(cfg)
    llm_cfg = cfg.get("llm", {})
    model = llm_cfg["model"]
    fallback_models: List[str] = llm_cfg.get("model_fallbacks", [])
    temperature = float(llm_cfg.get("temperature", 0.25))

    podcast_cfg = cfg.get("podcast") or {}
    # Per-section token budget — 900 tokens covers the 450-600 word target with headroom
    section_max_tokens = int(podcast_cfg.get("synthesis_section_max_tokens", 900))

    # Build shared paper context block (reused across all section calls)
    blocks: List[str] = []
    for i, it in enumerate(items, 1):
        blocks.append(f"=== PAPER {i} ===\n{_format_item_block(it)}")
    papers_block = "\n\n".join(blocks)

    landscape_block = ""
    if shared_landscape:
        lines = ["SHARED REFERENCE LANDSCAPE (papers cited by multiple of today's featured papers):"]
        for entry in shared_landscape:
            title = entry.get("title") or "(unknown)"
            year  = entry.get("year") or ""
            count = entry.get("cited_by_count", 0)
            lines.append(f"  Cited by {count} papers: \"{title}\" ({year})")
        landscape_block = "\n".join(lines) + "\n\n"

    recommendations_block = ""
    if recommendations:
        lines = [
            "S2 RECOMMENDED PAPERS (related work S2 found based on today's featured set —"
            " use these to expand context, spot gaps, and generate hypotheses):"
        ]
        for rec in recommendations:
            rec_title = (rec.get("title") or "").strip()
            rec_year = rec.get("year") or ""
            rec_cites = rec.get("citationCount") or 0
            rec_authors = ", ".join(
                (a.get("name") or "") for a in (rec.get("authors") or [])[:3]
            )
            rec_abstract = (rec.get("abstract") or "").strip()[:300]
            lines.append(f"  [{rec_cites} citations, {rec_year}] {rec_title}")
            if rec_authors:
                lines.append(f"    Authors: {rec_authors}")
            if rec_abstract:
                lines.append(f"    Abstract: {rec_abstract}")
        recommendations_block = "\n".join(lines) + "\n\n"

    header = (
        f"DATE: {date_str}\n\n"
        + landscape_block
        + recommendations_block
        + f"TODAY'S FEATURED PAPERS ({len(items)} papers):\n\n"
        + papers_block
        + "\n\n"
    )

    n_sections = len(_SYNTHESIS_SECTIONS)
    sections: List[str] = []
    for idx, (title, instruction) in enumerate(_SYNTHESIS_SECTIONS, 1):
        if idx > 1:
            time.sleep(60)  # let the OpenRouter 20-req/min free quota recover between sections
            prior_text = "\n\n".join(
                f"[Section {j}: {_SYNTHESIS_SECTIONS[j - 1][0]}]\n{seg}"
                for j, seg in enumerate(sections, 1)
            )
            prior_note = (
                "ALREADY COVERED — verbatim text of every earlier section. Do not restate any "
                "specific number, name, or description that appears below; refer to it only in "
                "passing (\"as we saw with the RaFT-DM ablation...\") and move straight to the "
                f"new angle for this section:\n\n{prior_text}"
            )
        else:
            prior_note = ""
        user = (
            header
            + f"You are now writing SECTION {idx}/{n_sections}: {title}\n\n"
            + instruction
            + (f"\n\n{prior_note}" if prior_note else "")
            + "\n\nUse concrete examples and specific numbers from the paper data. Do not invent details. Write 450–600 words — dense and specific, zero filler."
        )
        print(f"[synthesis] Generating section {idx}/{n_sections}: {title} ...", flush=True)
        seg = _chat_complete(
            client,
            model=model,
            system=_synthesis_system(len(items)),
            user=user,
            temperature=temperature,
            max_tokens=section_max_tokens,
            fallback_models=fallback_models,
        ).strip()
        sections.append(seg)

    script = f"\n\n{TRANSITION_MARKER}\n\n".join(sections)

    item_segments = map_items_to_sections(items, sections)
    return script, item_segments
