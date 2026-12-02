"""Files a checkout carries beside its code: its work records, lessons and rules.

The memory database is machine-wide, but three kinds of project content belong
to the checkout itself, not to one machine's store::

    <projectRoot>/.agents/memory/<YYYY-MM-DD>.md  work summary of one day, derived per day
    <projectRoot>/.agents/memory/LESSONS.md       lessons learned, one undated file
    <projectRoot>/.agents/rules/<name>.md         one project rule per file

The three are deliberately told apart, because "what was done", "what was
learned" and "what must be done" answer different questions and decay at
different rates:

* A **date file** answers "what happened on that day" and nothing else — no
  lessons, no preferences, no open questions. It is a summary of the day's work,
  so a model reading it learns the project's recent history, not its rules.
* The **lessons file** answers "what went wrong last time". A lesson has no
  date worth filing under: the same mistake is rediscovered months later, and a
  lesson buried in the day it was learned is invisible to the session that needs
  it. One undated file keeps them all in front of every session.
* A **rule** answers "what must (not) be done", is authored by the user, and is
  injected verbatim as a constraint.

**The work records are derived.** A day file is rewritten from that day's L2
episodes and never read back as a source of truth; deleting one loses nothing
but the local readable copy. Splitting the record by day keeps it navigable: a
diff names the day that changed, a year of work does not become one unbounded
file, and the prompt path can show the newest days without reading the whole
history. Keeping the files under ``.agents/`` puts them next to the other
agent-facing files (``.agents/skills``) instead of dropping generated files in
the repository root, and a project that wants them versioned or ignored can
choose either without the layout moving again.

**The lessons file is derived too, from what was learned, not what was done.**
It is rebuilt from the project's ``postmortem`` records (the one ``event_type``
that means "a lesson worth keeping"; ``incident`` names the event, not what it
taught), so a lesson is added by calling ``memory_add`` with that type and
never by hand-editing the file. A hand-written lessons file without the
writer's marker is left untouched: the writer only owns what it generated.

The file date is the UTC date of the records it holds — the same date the
timestamps inside it show — so the derived text is identical on every machine
that shares the checkout. A record made at 00:30 local time in UTC+8 therefore
belongs to the previous UTC day; that is deliberate stability, not an accident.

**The rules are authored content.** A rule is a constraint the user places on
the project ("comments are Chinese", "never write to the release branch"), so
it must be reviewable in the repository and readable by a human. The model
writes one file per rule through ``rule_add`` / ``rule.write``; the plugin reads
them back for the system prompt. Rules do not enter L2, L3 or the digest: they
are requirements, not work that was done.

**``AGENTS.md`` is read, never written.** DSH loads that file into every session
on its own, so a rule repeating what it already says would put the same
constraint in the context twice. ``create_rule`` therefore compares the new body
against ``AGENTS.md`` (:func:`agents_duplicate`) and refuses the duplicate. The
comparison is the only contact this module has with that file: it is the user's
text, and nothing here rewrites, appends to or moves it.

Why a single markdown per rule instead of one big file: a diff then names the
rule that changed, two authors rarely edit the same rule, and a retired rule is
a file deletion instead of an in-place edit that loses its history. The YAML
frontmatter mirrors the skill convention (``name`` / ``description`` plus
``metadata``), parsed with the same small subset implemented in
:mod:`memory_system.project_skills` — deliberately not a second YAML dialect.

The module takes a resolved project root and never walks the tree: locating the
root is the bridge's job, exactly as with :mod:`memory_system.project_skills`.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from .errors import ConflictError, ValidationError
from .project_skills import SKILL_NAME, parse_frontmatter
from .storage import to_iso, utcnow

#: Agent-facing directory shared by the work records, the rules and the skills.
AGENTS_DIR = Path(".agents")
MEMORY_DIR = AGENTS_DIR / "memory"
RULES_DIR = AGENTS_DIR / "rules"

#: One generated work record per day, named after the UTC date of its records.
MEMORY_FILE_SUFFIX = ".md"
_MEMORY_DAY_FILE = re.compile(r"^(\d{4}-\d{2}-\d{2})\.md$")
_MEMORY_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")

#: The one undated file beside the day files. Named rather than date-named so a
#: reader (and :func:`_generated_memory_files`) can tell the two apart at a
#: glance: every file in this directory whose name is *not* a date is not a day
#: record, whatever else it is.
LESSONS_FILE = "LESSONS.md"

#: The marker the writer puts on line 1 of every generated file; it is how a
#: generated record is told apart from a Markdown file a human wrote by hand.
#: Kept identical to the historical ``DSH_MEMORY.md`` marker so old checkouts
#: are recognized, and shared by the day files and the lessons file: both are
#: generated by this module and neither is ever deleted on a guess.
PROJECT_SUMMARY_MARKER = "<!-- dsh-memory:project-summary -->"

#: The pre-``.agents`` location. Still recognized, never written again.
LEGACY_PROJECT_SUMMARY_FILE = "DSH_MEMORY.md"

#: The one-file-per-project ``.agents`` layout, where ``MEMORY.md`` held every
#: day. Recognized only so the writer can replace it with the date files.
LEGACY_PROJECT_MEMORY_FILE = "MEMORY.md"

#: Forward-slash spellings used in docs, status payloads and tests.
PROJECT_MEMORY_DIR_RELATIVE = MEMORY_DIR.as_posix()
PROJECT_RULES_RELATIVE = RULES_DIR.as_posix()

#: The writer's own header line records the newest record's time.
_UPDATED = re.compile(r"更新于\s+(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
_RULE_HEADING = re.compile(r"^#\s+(.+)$", re.MULTILINE)

#: The workspace instruction file DSH reads into every session
#: (``.agents/rules`` is *not* scanned by DSH, which is why this module reads it
#: separately). Used only to refuse a duplicate rule: the memory system never
#: writes this file — the user owns it.
INSTRUCTION_FILE = "AGENTS.md"

#: How much of a rule body must already appear in ``AGENTS.md`` before the write
#: is refused. Exact sub-phrase matching alone would miss the common case (the
#: same constraint worded nearly the same), while a low bar would reject rules
#: that merely share vocabulary with the instruction file. Three quarters of the
#: body's clauses is the point where "this is already recorded" is the honest
#: reading; anything below is a rule that says something new.
AGENTS_DUPLICATE_RATIO = 0.7

#: A clause shorter than this carries no checkable meaning ("必须", "见上"), so it
#: is dropped instead of being counted as a match or a miss.
_MIN_CLAUSE_CHARS = 8


# ══ paths ═══════════════════════════════════════════════════════════════


def memory_dir(project_root: Path | str) -> Path:
    """The directory holding this checkout's one-file-per-day work records."""
    return Path(project_root) / MEMORY_DIR


def day_memory_path(project_root: Path | str, day: str) -> Path:
    """The record file for one UTC day, e.g. ``.agents/memory/2026-11-07.md``."""
    return memory_dir(project_root) / f"{day}{MEMORY_FILE_SUFFIX}"


def lessons_path(project_root: Path | str) -> Path:
    """The project's undated lessons file, ``.agents/memory/LESSONS.md``.

    Beside the day files rather than replacing one: a lesson is not the work of
    a day, so it must not disappear when that day's record is reconciled away
    (the writer deletes a day file whose records were all forgotten).
    """
    return memory_dir(project_root) / LESSONS_FILE


def rules_dir(project_root: Path | str) -> Path:
    """The directory scanned for this checkout's one-file-per-rule Markdown."""
    return Path(project_root) / RULES_DIR


def instruction_path(project_root: Path | str) -> Path | None:
    """The checkout's ``AGENTS.md``, or ``None`` when it has none.

    Matched case-insensitively: DSH itself looks for the exact candidate name,
    but a checkout edited on Windows routinely holds ``agents.md`` (the
    ``animation`` workspace does), and a rule that repeats that file is a
    duplicate whatever the casing. Only the file's *location* is resolved here;
    this module never writes it.
    """
    root = Path(project_root)
    try:
        for entry in root.iterdir():
            if entry.is_file() and entry.name.lower() == INSTRUCTION_FILE.lower():
                return entry
    except OSError:
        return None
    return None


def legacy_memory_path(project_root: Path | str) -> Path:
    """The old root file, kept only so the writer can clean it up."""
    return Path(project_root) / LEGACY_PROJECT_SUMMARY_FILE


def single_file_memory_path(project_root: Path | str) -> Path:
    """The previous ``.agents/memory/MEMORY.md`` layout, kept for migration."""
    return memory_dir(project_root) / LEGACY_PROJECT_MEMORY_FILE


# ══ the derived work summary ════════════════════════════════════════════


def _clean_memory_text(text: str, *, keep_headings: bool = False) -> str:
    """Drop the file's own chrome and keep the content worth injecting.

    The prompt does not need the marker comment, the ``# `` title or the
    ``> 项目 ID …`` blockquote: those are metadata for a human opening the
    file. What a session needs is the day headings and the work lines. A file
    with none of those (a project that has recorded nothing yet) yields an
    empty excerpt, and the caller omits the block instead of injecting
    "nothing has been done" into every request.

    ``keep_headings`` keeps the nested ``### …`` group headings the lessons
    file uses to show when a lesson was learned. The day record needs no such
    thing -- there the ``## day`` heading *is* the grouping -- so it stays off
    by default and the day excerpt is unchanged.
    """
    kept: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line == PROJECT_SUMMARY_MARKER or line.startswith("# "):
            continue
        if line.startswith(">"):
            continue
        if line.startswith("## ") or line.startswith("- "):
            kept.append(line)
        elif keep_headings and line.startswith("### "):
            kept.append(line)
    return "\n".join(kept)


def _cap_lines(
    text: str, max_chars: int, *, headings: tuple[str, ...] = ()
) -> tuple[str, bool]:
    """Cut ``text`` to at most ``max_chars`` without splitting a memory entry.

    The atomic unit is one ``- ...`` work line (or one ``## day`` heading): half
    an entry states a fact that stops mid-token -- a real excerpt ended ``…跑一次
    selfchec`` -- so the last unit that does not fit is dropped whole instead of
    being cut to length, and ``truncated`` says the record continues.

    A day heading that ends up last is dropped too: it would name a day whose
    entries were all cut away, which reads as "nothing happened on 2026-11-06".
    For the same reason the excerpt is often shorter than ``max_chars`` even
    though more text exists -- a prompt block that ends on a complete entry reads
    as an answer, while one cut at the limit reads as corruption. ``chars`` stays
    the full size, so a host can still say how much was left out.

    ``headings`` names the extra heading levels (``("###",)`` for the grouped
    lessons file) that may start a block instead of just ``##``. One rule
    applies to every heading: a heading that no entry follows is dropped, so a
    group never appears to exist while stating nothing.
    """
    if max_chars <= 0:
        return "", bool(text)
    if len(text) <= max_chars:
        return text, False
    prefixes = ("## ", *headings)
    out: list[str] = []
    used = 0
    for line in text.splitlines():
        cost = len(line) + (1 if out else 0)
        if used + cost > max_chars:
            break
        out.append(line)
        used += cost
    # A heading with nothing under it dates a group with no entries; drop the
    # heading rather than report an empty group. Repeated because dropping the
    # last heading can expose another heading right above it.
    while out and out[-1].startswith(prefixes):
        out.pop()
    if not out:
        # Not even the first entry fits. A heading is still worth keeping: it
        # dates the block, and ``truncated`` carries the "there is more" signal
        # the omitted entries would have given.
        return text.splitlines()[0][:max_chars], True
    return "\n".join(out), True


def _generated_memory_files(project_root: Path | str) -> list[tuple[str, Path, str]]:
    """This checkout's generated day files as ``(day, path, text)``, newest first.

    Only files named ``YYYY-MM-DD.md`` and carrying the writer's marker are
    returned: ``.agents/memory`` is agent-facing, but a hand-written note that
    happens to be date-named must not be read back as recorded work or deleted
    by the writer. Unreadable files are skipped, exactly as a missing directory
    is: a read-only checkout is not an error.
    """
    base = memory_dir(project_root)
    try:
        entries = sorted(base.iterdir(), key=lambda path: path.name, reverse=True)
    except OSError:
        return []
    found: list[tuple[str, Path, str]] = []
    for path in entries:
        match = _MEMORY_DAY_FILE.match(path.name)
        if match is None or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        if not text.lstrip().startswith(PROJECT_SUMMARY_MARKER):
            continue
        found.append((match.group(1), path, text))
    return found


def _cap_day_blocks(
    days: Sequence[tuple[str, str]], max_chars: int
) -> tuple[str, bool]:
    """Share ``max_chars`` between dated blocks so no block can eat the budget.

    Two passes over the blocks (given newest first):

    1. *One line each, oldest first.* A single line per block -- cheapest entry
       first -- is taken out of the remaining budget for every block in still-
       unstarved order. This is the floor: a long-lived project sees at least
       one line from every day it has records on, instead of a full brief of the
       newest day and silence before it.
    2. *Spend what is left, newest first.* Whatever the floor did not use goes
       to the newest blocks in their own order, so today's detail survives once
       every older day has had its one line.

    Newest-first prefix packing -- the previous behaviour -- spent the whole
    budget on the newest block whenever it had enough entries (a real project:
    24240 chars over 9 days, an 1067-char excerpt holding only that one day), so
    "what did we do last week" was unanswerable from the prompt. The same
    packing starved ``LESSONS.md`` of the older lessons, the very failure the
    separate lessons file exists to prevent. A first attempt at this fix shared
    evenly but ran *oldest* first with ``remaining // left``, which handed the
    oldest day the largest share -- the mirror-image bug, caught on the real
    project where only 10-26..10-30 survived.

    A block appears only when at least one of its entries fits under its
    heading: a heading with nothing beneath it names a day that looks empty,
    which is worse than not naming it (``truncated`` carries the omission).

    ``truncated`` is set whenever a block was cut short, whether by the floor or
    by the total budget, so the caller can say "there is more" without reading
    the files again.
    """
    if max_chars <= 0:
        return "", bool(days)
    if not days:
        return "", False

    blocks: list[tuple[str, str, list[str]]] = []
    for day, body in days:
        lines = [line for line in body.split("\n") if line.strip()]
        if not lines:
            continue
        if not lines[0].startswith("## ") and not lines[0].startswith("### "):
            lines.insert(0, f"## {day}")
        blocks.append((day, lines[0], lines[1:]))
    if not blocks:
        return "", False
    # The caller may hand blocks over newest-first (the day reader) or in file
    # order (the lessons reader); normalise the top-of-budget preference.
    blocks.sort(key=lambda block: block[0], reverse=True)

    full = "\n\n".join("\n".join([head, *entries]) for _day, head, entries in blocks)
    if len(full) <= max_chars:
        return full, False

    # Pass 1: one line per block, cheapest first within the block.
    #
    # The *newest* blocks are served first, oldest last, because "one line each"
    # in the other direction lets a busy newest day's big lines run the budget
    # down to where "one line each" no longer means equal service: the nearest
    # days -- the ones a session opens needing -- were the ones missing while
    # 10-26..10-30 got a line. Old blocks are still served from whatever is
    # left, so the floor guarantee ends where the budget really ends.
    taken: list[list[str]] = [[] for _ in blocks]
    remaining = max_chars
    budget_spent = False

    def floor_line(index: int) -> bool:
        """Take the cheapest entry of block ``index`` under its heading."""
        nonlocal remaining
        _day, head, entries = blocks[index]
        if not entries:
            return False
        cheapest = min(entries, key=len)
        cost = len(head) + 1 + len(cheapest) + 2
        if cost > remaining:
            return False
        taken[index] = [cheapest]
        remaining -= cost
        return True

    for index in range(len(blocks)):
        # A block that cannot take even one line from what is left was cut by
        # the budget, which the caller must be able to tell from "no records".
        if not floor_line(index):
            budget_spent = True
    if not taken[0]:
        # Not even one line of the newest block fits: return nothing rather than
        # something older, so a tiny budget degrades to "read the files" -- and
        # say so, since the omission is the caller's only signal that this was a
        # budget cut rather than an empty record.
        return "", True

    # Pass 2: give the rest to the newest blocks, keeping original line order.
    for index in range(len(blocks)):
        _day, head, entries = blocks[index]
        if not taken[index]:
            continue
        already = taken[index][0]
        rest = [entry for entry in entries if entry != already]
        grew = False
        for entry in rest:
            cost = len(entry) + 1
            if cost > remaining:
                budget_spent = True
                break
            taken[index].append(entry)
            remaining -= cost
            grew = True
        if grew:
            # Keep the file's own order rather than "cheapest, then the rest".
            order = {entry: position for position, entry in enumerate(entries)}
            taken[index] = sorted(taken[index], key=lambda item: order[item])
        elif len(taken[index]) < len(entries):
            budget_spent = True

    kept: list[str] = []
    for index, (_day, head, entries) in enumerate(blocks):
        if not taken[index]:
            continue
        if len(taken[index]) < len(entries):
            budget_spent = True
        kept.append("\n".join([head, *taken[index]]))
    truncated = budget_spent or len(kept) < len(blocks)
    return "\n\n".join(kept), truncated


def _day_blocks(days: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    """``(day, block)`` pairs, each block being its ``## day`` heading plus lines.

    Cleaned text for one day is ``## 2026-12-02`` followed by ``- ...`` lines.
    Grouping here (rather than re-parsing further down) is what lets the cap be
    computed per day: the budget question is "how much may each day have", not
    "how many characters fit before the first cut".
    """
    blocks: list[tuple[str, str]] = []
    for day, text in days:
        lines = [line for line in text.splitlines() if line.strip()]
        if not lines:
            continue
        # The first line is expected to be the day heading; keep the file's own
        # heading when a day record somehow lacks one, so the block stays dated.
        if not lines[0].startswith("## "):
            lines.insert(0, f"## {day}")
        blocks.append((day, "\n".join(lines)))
    return blocks


def _lesson_blocks(text: str) -> list[tuple[str, str]]:
    """Split the cleaned lessons text into ``(heading, block)`` pairs.

    The lessons file is grouped by the day a lesson was learned on, the same
    shape a day record has, so the same fair-share cap applies. An entry that
    appears before any ``###`` heading is kept under its own ''-headed block so
    a malformed file degrades to "lessons with no date" instead of losing them.
    """
    blocks: list[tuple[str, str]] = []
    current_heading: str | None = None
    current: list[str] = []
    for line in text.splitlines():
        if line.strip().startswith("### "):
            if current_heading is not None and any(
                item.startswith("- ") for item in current
            ):
                blocks.append((current_heading, current_heading + "\n" + "\n".join(current)))
            current_heading = line.strip()
            current = []
        elif line.strip():
            current.append(line.strip())
    if current_heading is not None and any(item.startswith("- ") for item in current):
        blocks.append((current_heading, current_heading + "\n" + "\n".join(current)))
    return blocks


def list_memory_files(project_root: Path | str) -> list[Path]:
    """The generated day files, newest date first (unreadable ones skipped)."""
    return [path for _day, path, _text in _generated_memory_files(project_root)]


def read_project_memory(project_root: Path | str, *, max_chars: int = 1200) -> dict[str, Any]:
    """Read the day records into the shape the prompt renderer consumes.

    The excerpt is built newest day first so a session always sees the most
    recent work; the whole-file ``chars`` (summed over days) lets a host say
    "there is more" without reading the records again. A project that recorded
    nothing — or a read-only checkout — is not an error: ``exists: false`` means
    "no readable record", and the caller falls back to the database.

    A checkout written by the previous single-file layout still yields its
    excerpt until the writer has converted it, so a read-only copy of an old
    project does not lose its context the moment the plugin is upgraded.
    """
    result: dict[str, Any] = {
        "dir": str(memory_dir(project_root)),
        "path": None,
        "exists": False,
        "files": [],
        "days": [],
        "chars": 0,
        "updated": None,
        "excerpt": "",
        "truncated": False,
        "legacy": False,
    }

    files = _generated_memory_files(project_root)
    if files:
        days: list[tuple[str, str]] = []
        for day, path, text in files:
            result["files"].append(str(path))
            result["days"].append(day)
            result["chars"] += len(text)
            if result["updated"] is None:
                stamp = _UPDATED.search(text)
                if stamp:
                    result["updated"] = stamp.group(1)
            cleaned = _clean_memory_text(text)
            if cleaned:
                days.append((day, cleaned))
        result["exists"] = True
        result["path"] = str(files[0][1])
        # Budget per day, not per prefix: see ``_cap_day_blocks``. Packing the
        # whole excerpt newest-first spent it all on today.
        excerpt, truncated = _cap_day_blocks(
            _day_blocks(days), int(max_chars)
        )
        result["excerpt"] = excerpt
        result["truncated"] = truncated or len(days) > excerpt.count("## ")
        return result

    # The previous single-file layout. Read-only checkouts keep working until
    # some write can convert the file into per-day records.
    legacy = single_file_memory_path(project_root)
    try:
        text = legacy.read_text(encoding="utf-8")
    except OSError:
        return result
    if not text.strip():
        return result
    result["exists"] = True
    result["legacy"] = True
    result["path"] = str(legacy)
    result["chars"] = len(text)
    stamp = _UPDATED.search(text)
    result["updated"] = stamp.group(1) if stamp else None
    excerpt, truncated = _cap_lines(_clean_memory_text(text), int(max_chars))
    result["excerpt"] = excerpt
    result["truncated"] = truncated
    return result


def read_lessons(project_root: Path | str, *, max_chars: int = 1600) -> dict[str, Any]:
    """Read ``.agents/memory/LESSONS.md`` into the same prompt-sized shape.

    Separated from :func:`read_project_memory` because the two answer different
    questions and are injected as different blocks: the day record is "what was
    done", this is "what to avoid next time". Keeping them apart is what stops a
    lesson from ageing out with the day it was learned on -- the day files are
    capped and read newest-first, so an older day's lesson would eventually fall
    off the excerpt, which is exactly the one a session needs before repeating
    the mistake.

    A missing, unreadable or unmarked file is not an error: the marker check
    means a hand-written notes file of this name is never read back as a
    generated record (the writer would otherwise overwrite it).
    """
    result: dict[str, Any] = {
        "path": str(lessons_path(project_root)),
        "exists": False,
        "chars": 0,
        "count": 0,
        "updated": None,
        "excerpt": "",
        "truncated": False,
    }
    try:
        text = lessons_path(project_root).read_text(encoding="utf-8")
    except OSError:
        return result
    if not text.lstrip().startswith(PROJECT_SUMMARY_MARKER):
        return result
    excerpt, truncated = _cap_day_blocks(
        _lesson_blocks(_clean_memory_text(text, keep_headings=True)), int(max_chars)
    )
    stamp = _UPDATED.search(text)
    # ``exists`` describes the *file*, not the excerpt: a budget too small to
    # fit one lesson still means the file is there and something was left out.
    # Reporting "no lessons file" for that would tell a reader the project has
    # learned nothing, which is the opposite of what happened.
    result.update(
        {
            "exists": True,
            "chars": len(text),
            # Only the lesson lines count: the grouped headings date them, and
            # the count is of what the excerpt actually carries.
            "count": sum(1 for line in excerpt.splitlines() if line.startswith("- ")),
            "groups": sum(1 for line in excerpt.splitlines() if line.startswith("### ")),
            "updated": stamp.group(1) if stamp else None,
            "excerpt": excerpt,
            "truncated": truncated,
        }
    )
    return result


# ══ writing the derived day records ═════════════════════════════════════


def render_memory_day(
    *,
    project_id: str,
    display_name: str | None,
    day: str,
    updated: str,
    entries: Sequence[str],
) -> str:
    """One day's record file: marker, title, provenance block, date and lines.

    ``entries`` are already-rendered ``- ...`` lines; separating the formatting
    from the database query keeps this module free of storage imports. The
    per-day ``## day`` heading is kept even though the file name carries the
    date: the prompt concatenates several day excerpts, and a heading is what
    keeps the boundary readable there.
    """
    display = display_name or project_id
    lines = [
        PROJECT_SUMMARY_MARKER,
        f"# 项目工作摘要：{display} · {day}",
        "",
        f"> 项目 ID：`{project_id}` · 由 dsh-memory 自动维护 · 更新于 {updated}",
        f"> 本文件只记录 {day} 做过的工作（摘要）；经验教训在 `.agents/memory/LESSONS.md`，不在此文件中。",
        "> 用户对项目的约定、规则、限制在 `.agents/rules/`（一条规则一份 markdown）。",
        "",
        f"## {day}",
        "",
        *entries,
        "",
    ]
    return "\n".join(lines).rstrip() + "\n"


def render_lessons(
    *,
    project_id: str,
    display_name: str | None,
    updated: str,
    groups: Sequence[tuple[str, Sequence[str]]],
) -> str:
    """The undated lessons file: marker, title, provenance block, grouped lines.

    ``groups`` is ``(heading, entries)`` pairs, newest first, where each heading
    is the day a lesson was learned on and each entry is an already-rendered
    ``- ...`` line. The file itself is *not* split by day -- one file, one
    history -- but the headings keep a reader able to see which lesson is old
    and which is from this week, which is what makes "has this happened before?"
    answerable at all.
    """
    display = display_name or project_id
    lines = [
        PROJECT_SUMMARY_MARKER,
        f"# 经验教训：{display}",
        "",
        f"> 项目 ID：`{project_id}` · 由 dsh-memory 从 postmortem 记录自动维护 · 更新于 {updated}",
        "> 本文件不分日期，全项目的经验教训都在这一份里；做过的工作不在此文件中（见按日期的工作摘要）。",
        "> 用户对项目的约定、规则、限制在 `.agents/rules/`（一条规则一份 markdown）。",
    ]
    for heading, entries in groups:
        if not entries:
            continue
        lines.extend(["", f"### {heading}", ""])
        lines.extend(entries)
    return "\n".join(lines).rstrip() + "\n"


def write_memory_files(
    project_root: Path | str,
    days: Mapping[str, str],
    *,
    known_days: Sequence[str] | None = None,
) -> list[str]:
    """Reconcile ``.agents/memory`` with the derived per-day records.

    Each changed day is written atomically (temp file + ``os.replace``) with
    LF endings; a day whose file already holds the exact text is left alone, so
    a digest commit that records nothing new touches no file.

    ``known_days`` is every day this project has ever had a record on, whatever
    its later state. A generated day file is deleted only when its day is in
    ``known_days`` but no longer in ``days`` (all its records were forgotten or
    superseded). A file whose day the project never knew is left alone on
    purpose: project identity can drift (a git remote added later turns a
    path-based id into a remote-based one), and a checkout shared by two ids
    must not lose the other id's record to a reconcile. Files without the
    writer's marker are never deleted: a hand-written note there is not
    provably ours. The single-file ``MEMORY.md`` and the older root
    ``DSH_MEMORY.md`` are removed once they carry the marker and there are
    records to replace them, which is what finishes the two layout migrations.
    OSError is left to the caller, which contains it per project so a read-only
    checkout cannot fail digest generation.
    """
    root = Path(project_root)
    base = memory_dir(root)
    wanted = {
        str(day): str(text)
        for day, text in days.items()
        if _MEMORY_DAY.match(str(day)) and str(text).strip()
    }
    if wanted:
        base.mkdir(parents=True, exist_ok=True)

    written: list[str] = []
    for day in sorted(wanted, reverse=True):
        target = day_memory_path(root, day)
        text = wanted[day]
        if target.is_file():
            try:
                if target.read_text(encoding="utf-8") == text:
                    continue
            except OSError:
                pass
        temporary = target.with_name(target.name + ".tmp")
        with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        os.replace(temporary, target)
        written.append(str(target))

    known = set(known_days or ())
    for day, path, _text in _generated_memory_files(root):
        if day in wanted:
            continue
        if day not in known:
            continue
        try:
            path.unlink()
        except OSError:
            # Cleanup is best effort: the new records have already been
            # written, and a vanished/locked old file is not a write failure.
            pass

    if wanted:
        for legacy in (single_file_memory_path(root), legacy_memory_path(root)):
            try:
                if legacy.is_file() and legacy.read_text(
                    encoding="utf-8"
                ).lstrip().startswith(PROJECT_SUMMARY_MARKER):
                    legacy.unlink()
            except OSError:
                pass
    return written


def write_lessons_file(
    project_root: Path | str, text: str, *, known_lessons: bool = True
) -> list[str]:
    """Reconcile ``.agents/memory/LESSONS.md`` with the derived lessons.

    Same contract as :func:`write_memory_files`, with two differences that
    matter. First, a *hand-written* lessons file (no marker) is never overwritten
    and never deleted: lessons are the part of the record a team most often edits
    by hand, so the writer refuses to clobber a file it cannot prove it wrote.
    Second, ``known_lessons`` guards the deletion the same way ``known_days``
    guards a day file: a checkout shared by two project ids (a path-derived id
    and a git-remote-derived one both resolve to the same root) must not have one
    id's empty derivation delete the other id's file. The caller passes
    ``known_lessons=True`` only when this project actually has a recorded lesson
    (or the file is provably stale), so an empty derivation from the *other*
    project id leaves the file alone.

    When the writer owns the file and the project's last ``postmortem`` record
    was forgotten, the file is removed rather than left stating a withdrawn
    lesson.

    Returns the paths written (empty when nothing changed).
    """
    root = Path(project_root)
    target = lessons_path(root)
    text = str(text or "").strip()
    try:
        existing = target.read_text(encoding="utf-8")
    except OSError:
        existing = None
    if existing is not None and not existing.lstrip().startswith(PROJECT_SUMMARY_MARKER):
        return []
    if not text:
        if existing is None or not known_lessons:
            return []
        try:
            target.unlink()
        except OSError:
            return []
        return [str(target)]
    if existing == text:
        return []
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    os.replace(temporary, target)
    return [str(target)]


# ══ project rules (one Markdown per rule) ═══════════════════════════════

#: Clause breaks used when comparing a rule with ``AGENTS.md``. Newlines,
#: punctuation and the list/table markers all end one instruction and start the
#: next; the separators themselves carry no meaning to compare.
_CLAUSE_SPLIT = re.compile(r"[\n\r。；;！!？?、|]+")
#: Characters that mean nothing when asking "does this text already say that?".
#: Backticks and emphasis go because the same instruction is written with and
#: without them in a rule file and in ``AGENTS.md``; comparison is otherwise
#: exact, so no stemming or fuzzy matching can turn a new rule into a duplicate.
_CLAUSE_NOISE = re.compile(r"[`*_#>~\-\[\]()（）「」『』“”\"'，,：:.\s]+")


def _clauses(text: str) -> list[str]:
    """Meaningful clauses of ``text``, normalized for a containment test."""
    out: list[str] = []
    for raw in _CLAUSE_SPLIT.split(text):
        normalized = _CLAUSE_NOISE.sub("", raw)
        if len(normalized) >= _MIN_CLAUSE_CHARS:
            out.append(normalized)
    return out


def _instruction_text(text: str) -> str:
    """``AGENTS.md`` without its fenced code blocks.

    A command sample inside a fence is an example of the instruction, not the
    instruction: keeping it would let a rule quoting the same command look
    duplicated, and would make the comparison depend on which code sample the
    file happens to carry.
    """
    kept: list[str] = []
    fenced = False
    for line in text.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
            continue
        if not fenced:
            kept.append(line)
    return "\n".join(kept)


def agents_duplicate(
    project_root: Path | str, content: str, *, title: str = ""
) -> tuple[Path, float] | None:
    """Whether ``AGENTS.md`` already records this rule body.

    Returns ``(path, ratio)`` when it does — the instruction file the rule
    repeats and how much of the body it covers — and ``None`` otherwise.

    The title is left out of the comparison and so is a body's own ``# title``
    heading: a rule restating an instruction still needs its own name, so the
    title would otherwise be counted as text that only the rule has.

    This is a *read*. ``AGENTS.md`` belongs to the user: the memory system
    refuses to duplicate what it already says and never edits it.
    """
    path = instruction_path(project_root)
    if path is None:
        return None
    try:
        instruction = _instruction_text(path.read_text(encoding="utf-8"))
    except OSError:
        return None
    haystack = _CLAUSE_NOISE.sub("", instruction)
    if not haystack:
        return None
    # ``render_rule`` repeats the title in the body as a ``# title`` heading;
    # that heading is the rule's *name*, not a constraint, so match it against
    # the title rather than letting it count as text only the rule has.
    skip = _CLAUSE_NOISE.sub("", str(title or ""))
    clauses = [c for c in _clauses(_rule_body(content)) if c != skip]
    if not clauses:
        return None
    covered = sum(1 for clause in clauses if clause in haystack)
    ratio = covered / len(clauses)
    if ratio < AGENTS_DUPLICATE_RATIO:
        return None
    return path, ratio


def _rule_body(body: str) -> str:
    """The rule text without the duplicated ``# title`` heading."""
    lines = body.strip().splitlines()
    if lines and lines[0].lstrip().startswith("# "):
        lines = lines[1:]
    return "\n".join(lines).strip()


def _rule_title(data: dict[str, Any], body: str, fallback: str) -> str:
    meta = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    title = str(meta.get("title") or meta.get("name") or "").strip()
    if title:
        return title
    heading = _RULE_HEADING.search(body)
    if heading:
        return heading.group(1).strip()
    return str(data.get("title") or fallback).strip() or fallback


def read_rules(
    project_root: Path | str, *, max_rules: int = 12, max_chars: int = 2400
) -> tuple[list[dict[str, Any]], bool]:
    """Read ``.agents/rules/*.md`` into prompt-sized records.

    Sorted by file name so the injected order is stable across assemblies (a
    system prompt that reorders itself defeats prefix caching). The caps are a
    budget, not a filter: the newest rules are not ordered by time, so the
    caller is told ``truncated`` instead of silently losing files.
    """
    root = rules_dir(project_root)
    try:
        entries = sorted(
            (p for p in root.iterdir() if p.is_file() and p.suffix.lower() == ".md" and not p.name.startswith(".")),
            key=lambda p: p.name,
        )
    except OSError:
        return [], False

    rules: list[dict[str, Any]] = []
    used = 0
    truncated = False
    for path in entries:
        if len(rules) >= max_rules:
            truncated = True
            break
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            truncated = True
            continue
        data, body = parse_frontmatter(text)
        content = _rule_body(body)
        if not content:
            # A file with no body carries no instruction; skipping it is more
            # honest than injecting an empty heading into every request.
            continue
        name = str(data.get("name") or path.stem).strip() or path.stem
        title = _rule_title(data, body, name)
        description = str(data.get("description") or "").strip()
        overhead = len(title) + len(name) + 16
        room = max_chars - used - overhead
        if room <= 0 or (rules and room < 120):
            truncated = True
            break
        if len(content) + overhead > max_chars - used:
            # A rule longer than the whole budget would otherwise evict every
            # other rule. Keep a readable prefix and tell the model where the
            # whole rule is, instead of injecting a silently partial rule.
            visible = max(60, room - 40)
            content = content[:visible].rstrip() + f"\n…（规则过长，完整内容见 {path}）"
            truncated = True
        rules.append(
            {
                "name": name,
                "title": title,
                "description": description,
                "path": str(path),
                "chars": len(content),
                "content": content,
            }
        )
        used += len(content) + overhead
    return rules, truncated


def validate_rule_name(name: str) -> str:
    """Keep rule file names to the same kebab-case shape as skill names.

    The rules directory is not scanned by DSH, but a stable name is what lets
    the model and a human refer to the same file, and it keeps the path safe:
    no ``..``, no separators, no case surprises on Windows.
    """
    text = str(name or "").strip()
    if not text:
        raise ValidationError("name is required: a kebab-case ASCII name, e.g. memory-file-location")
    if not SKILL_NAME.match(text):
        raise ValidationError(
            f"name {text!r} must be kebab-case ASCII ([a-z0-9] words joined by '-'); "
            "keep the Chinese title in `title`"
        )
    return text


def _emit(value: str) -> str:
    """Write a plain YAML scalar when unambiguous, JSON-quote it otherwise.

    The same subset :mod:`memory_system.project_skills` writes, so the rules
    and skill frontmatter stay readable in the same way. JSON double quotes are
    valid YAML, which is what makes the fallback safe.
    """
    text = str(value)
    needs_quotes = (
        text == ""
        or text != text.strip()
        or "\n" in text
        or any(ch in text for ch in ':#[]{},"\'')
        or text[0] in "-*&!|>%@`"
    )
    return json.dumps(text, ensure_ascii=False) if needs_quotes else text


def render_rule(
    *, name: str, title: str, description: str, content: str, created_at: str
) -> str:
    """The one-file-per-rule Markdown text."""
    return "\n".join(
        [
            "---",
            f"name: {_emit(name)}",
            f"description: {_emit(description)}",
            "metadata:",
            "  origin: dsh-memory",
            f"  title: {_emit(title)}",
            f"  created-at: {created_at}",
            "---",
            "",
            f"# {title}",
            "",
            content.rstrip(),
            "",
        ]
    )


def create_rule(
    project_root: Path | str,
    *,
    name: str,
    title: str,
    description: str,
    content: str,
    created_at: str | None = None,
) -> Path:
    """Write one rule file atomically and return its path.

    Nothing is overwritten: a second rule with the same name is a conflict the
    caller must resolve by editing the existing file. That is the same
    "duplicate means look first" rule the skill authoring path follows, and it
    keeps a rule's history in the file instead of silently replacing it.

    A rule the checkout's ``AGENTS.md`` already states is refused too — see
    :func:`agents_duplicate`. That file is injected into every session on its
    own, so writing the same constraint as a rule would load it twice. The check
    reads ``AGENTS.md`` and never rewrites it: that file belongs to the user.
    """
    clean_name = validate_rule_name(name)
    clean_title = " ".join(str(title or "").split())
    if not clean_title:
        raise ValidationError("title is required: a short Chinese title for the rule")
    clean_description = " ".join(str(description or "").split())
    if not clean_description:
        raise ValidationError("description is required: one line saying what the rule constrains")
    body = str(content or "").strip()
    if not body:
        raise ValidationError("content is required: the rule text (must/must-not, scope, exceptions)")
    # A rule is authored text that travels with the checkout: normalize its line
    # endings so the same text does not become a whole-file diff when written on
    # a different platform.
    body = body.replace("\r\n", "\n").replace("\r", "\n")

    path = rules_dir(project_root) / f"{clean_name}.md"
    if path.exists():
        raise ConflictError(
            f"rule {clean_name} already exists at {path}; read it and edit that file "
            "instead of creating a duplicate"
        )
    # Before writing: is this constraint already in the workspace instruction
    # file? It is injected into every session on its own, so a rule repeating it
    # would put the same text in the prompt twice. Only reads AGENTS.md.
    duplicate = agents_duplicate(project_root, body, title=clean_title)
    if duplicate is not None:
        source, ratio = duplicate
        raise ConflictError(
            f"rule {clean_name} is already recorded in {source} "
            f"({ratio:.0%} of the rule's clauses appear there); that file is already "
            "injected into every session, so create a rule only for what it does not "
            "say. The memory system never edits AGENTS.md — change that file yourself "
            "if the wording belongs there"
        )
    stamp = created_at or to_iso(utcnow())
    text = render_rule(
        name=clean_name,
        title=clean_title,
        description=clean_description,
        content=body,
        created_at=stamp,
    )
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise ValidationError(f"cannot create {path.parent}: {error}") from error
    temporary = path.with_name(path.name + ".tmp")
    try:
        # ``newline="\\n"`` keeps the file LF on every platform, like the
        # generated project memory file: a Windows-only CRLF rewrite would make
        # a one-line rule a whole-file diff in version control.
        with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        os.replace(temporary, path)
    except OSError as error:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise ValidationError(f"cannot write rule {path}: {error}") from error
    return path
