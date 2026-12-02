"""The checkout's own files: daily work summaries, lessons and ``.agents/rules``.

The work summaries are derived (rewritten from L2, never read back as truth), one
Markdown file per UTC day under ``.agents/memory/<YYYY-MM-DD>.md``; the lessons
are a second derived file at ``.agents/memory/LESSONS.md`` that is *not* split by
day; the rules are authored content (one Markdown per rule, the file is the
source of truth). These tests pin the contracts the prompt path depends on:

* the excerpt cleaning, day ordering and character cap the host renders into a
  system prompt, where the marker/title/blockquote are chrome and a missing
  directory is not an error;
* the split between "work done on a day" and "lessons learned, once": a day file
  never carries a lesson and the lessons file is never read as a day record;
* the atomic, unchanged-skipping writers and the deletion rules that make
  forgetting a record or migrating an older layout lossless;
* the atomic, never-overwriting rule writer.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from memory_system import project_files
from memory_system.errors import ConflictError, ValidationError
from memory_system.project_files import (
    LEGACY_PROJECT_MEMORY_FILE,
    LEGACY_PROJECT_SUMMARY_FILE,
    LESSONS_FILE,
    PROJECT_MEMORY_DIR_RELATIVE,
    PROJECT_SUMMARY_MARKER,
    agents_duplicate,
    create_rule,
    day_memory_path,
    legacy_memory_path,
    lessons_path,
    list_memory_files,
    memory_dir,
    read_lessons,
    read_project_memory,
    read_rules,
    render_lessons,
    render_memory_day,
    render_rule,
    rules_dir,
    single_file_memory_path,
    validate_rule_name,
    write_lessons_file,
    write_memory_files,
)
from memory_system.summary import write_project_summaries


# ── helpers ─────────────────────────────────────────────────────────────


def generated_memory_text(
    day: str = "2026-11-07",
    *,
    updated: str = "2026-11-07 09:30:00",
    entries: list[str] | None = None,
) -> str:
    """A day file in the exact shape ``write_project_summaries`` produces."""
    if entries is None:
        entries = [
            "- `09:30` （fix · 结果：success）修复了登录竞态",
            "- `10:00` （note）接入了记忆工具",
        ]
    return render_memory_day(
        project_id="proj-a",
        display_name="Project A",
        day=day,
        updated=updated,
        entries=entries,
    )


def write_memory_file(root: Path, text: str, day: str = "2026-11-07") -> Path:
    path = day_memory_path(root, day)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def write_rule_file(
    root: Path,
    filename: str,
    *,
    name: str,
    title: str,
    description: str,
    content: str,
    created_at: str = "2026-11-07T09:00:00+00:00",
) -> Path:
    path = rules_dir(root) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        render_rule(
            name=name,
            title=title,
            description=description,
            content=content,
            created_at=created_at,
        ),
        encoding="utf-8",
    )
    return path


# ── paths ───────────────────────────────────────────────────────────────


def test_project_files_live_under_the_agents_directory(tmp_path: Path):
    assert PROJECT_MEMORY_DIR_RELATIVE == ".agents/memory"
    assert memory_dir(tmp_path) == tmp_path / ".agents" / "memory"
    assert day_memory_path(tmp_path, "2026-11-07") == (
        tmp_path / ".agents" / "memory" / "2026-11-07.md"
    )
    assert single_file_memory_path(tmp_path) == (
        tmp_path / ".agents" / "memory" / LEGACY_PROJECT_MEMORY_FILE
    )
    assert rules_dir(tmp_path) == tmp_path / ".agents" / "rules"
    assert legacy_memory_path(tmp_path) == tmp_path / LEGACY_PROJECT_SUMMARY_FILE
    # The forward-slash spelling is the one the status payload and docs show.
    assert memory_dir(tmp_path).as_posix().endswith(PROJECT_MEMORY_DIR_RELATIVE)


def test_missing_memory_directory_reads_as_exists_false(tmp_path: Path):
    """A project that recorded nothing yet (or a read-only checkout) is fine.

    ``read_project_memory`` is a read: it must not create the directory, so the
    caller can distinguish "not written yet" from "this project has no work".
    """
    result = read_project_memory(tmp_path)
    assert result["exists"] is False
    assert result["chars"] == 0
    assert result["updated"] is None
    assert result["excerpt"] == ""
    assert result["truncated"] is False
    assert result["path"] is None
    assert result["dir"] == str(memory_dir(tmp_path))
    assert result["days"] == []
    assert result["files"] == []
    assert result["legacy"] is False
    assert not (tmp_path / ".agents").exists()


def test_generated_day_files_are_listed_newest_first(tmp_path: Path):
    write_memory_file(tmp_path, generated_memory_text("2026-11-05"), "2026-11-05")
    write_memory_file(tmp_path, generated_memory_text("2026-11-07"), "2026-11-07")
    write_memory_file(tmp_path, generated_memory_text("2026-11-06"), "2026-11-06")
    # Not ours: wrong name, an unmarked date-named file and a directory whose
    # name looks like a date file.
    (memory_dir(tmp_path) / "notes.md").write_text("note", encoding="utf-8")
    (memory_dir(tmp_path) / "2026-11-04.md").write_text("# 手写\n", encoding="utf-8")
    (memory_dir(tmp_path) / "2026-11-03.md").mkdir()

    paths = list_memory_files(tmp_path)

    assert [p.name for p in paths] == [
        "2026-11-07.md",
        "2026-11-06.md",
        "2026-11-05.md",
    ]


# ── the work record excerpt ─────────────────────────────────────────────


def test_excerpt_keeps_only_day_headings_and_work_lines(tmp_path: Path):
    text = generated_memory_text()
    write_memory_file(tmp_path, text)

    result = read_project_memory(tmp_path)

    assert result["exists"] is True
    assert result["legacy"] is False
    assert result["days"] == ["2026-11-07"]
    assert result["files"] == [str(day_memory_path(tmp_path, "2026-11-07"))]
    assert result["path"] == str(day_memory_path(tmp_path, "2026-11-07"))
    # `chars` is every file so a host can say "there is more" without reading
    # the records again; the excerpt is the prompt-sized view.
    assert result["chars"] == len(text)
    assert result["updated"] == "2026-11-07 09:30:00"
    assert result["excerpt"] == (
        "## 2026-11-07\n"
        "- `09:30` （fix · 结果：success）修复了登录竞态\n"
        "- `10:00` （note）接入了记忆工具"
    )
    # Marker, H1 title and the blockquote are metadata for a human opening the
    # file, not prompt content.
    assert PROJECT_SUMMARY_MARKER not in result["excerpt"]
    assert "# 项目摘要" not in result["excerpt"]
    assert "项目 ID" not in result["excerpt"]
    assert "更新于" not in result["excerpt"]
    assert result["truncated"] is False


def test_excerpt_keeps_the_newest_day_and_its_entries_whole(tmp_path: Path):
    older = generated_memory_text(
        "2026-11-06",
        updated="2026-11-06 18:00:00",
        entries=["- `18:00` （note）昨天的记录"],
    )
    newer = generated_memory_text("2026-11-07", entries=["- `09:30` （fix）今天的记录"])
    write_memory_file(tmp_path, older, "2026-11-06")
    write_memory_file(tmp_path, newer, "2026-11-07")

    full = read_project_memory(tmp_path, max_chars=10_000)
    assert full["truncated"] is False
    assert full["days"] == ["2026-11-07", "2026-11-06"]
    assert full["chars"] == len(newer) + len(older)
    assert full["updated"] == "2026-11-07 09:30:00"
    assert full["excerpt"].index("## 2026-11-07") < full["excerpt"].index("## 2026-11-06")
    assert full["excerpt"].endswith("昨天的记录")

    # A ceiling that fits only the newer day keeps that day and drops the older
    # one whole: no dangling heading and no line cut mid-token. The newest day is
    # reserved its line before the older days are served, so a small budget
    # never returns yesterday's work while today's is missing.
    one_day = "## 2026-11-07\n- `09:30` （fix）今天的记录"
    kept = read_project_memory(tmp_path, max_chars=len(one_day) + 5)
    assert kept["truncated"] is True
    assert kept["excerpt"] == one_day
    assert "2026-11-06" not in kept["excerpt"]

    # Below one day's size nothing is worth returning: the heading alone would
    # date a day whose entries are all gone, and the older day is not a
    # substitute for the newest. ``truncated`` is what says there is more.
    whole = read_project_memory(tmp_path, max_chars=len("## 2026-11-07"))
    assert whole["truncated"] is True
    assert whole["excerpt"] == ""

    empty = read_project_memory(tmp_path, max_chars=0)
    assert empty["excerpt"] == ""
    assert empty["truncated"] is True


def test_excerpt_never_names_a_day_whose_entries_were_all_cut(tmp_path: Path):
    """A heading whose entries were all cut away would read as an empty day."""
    newer = generated_memory_text("2026-11-07", entries=["- `09:30` （fix）今天的记录"])
    older = generated_memory_text("2026-11-06", entries=["- `18:00` （note）昨天的记录"])
    write_memory_file(tmp_path, newer, "2026-11-07")
    write_memory_file(tmp_path, older, "2026-11-06")

    today_block = "## 2026-11-07\n- `09:30` （fix）今天的记录"
    # Room for today's whole block plus the older ``## 2026-11-06`` heading, but
    # not for the entry under it.
    result = read_project_memory(tmp_path, max_chars=len(today_block) + 20)

    assert result["truncated"] is True
    assert result["excerpt"] == today_block
    assert not result["excerpt"].rstrip().splitlines()[-1].startswith("## ")


def test_excerpt_never_cuts_a_work_entry_in_half(tmp_path: Path):
    """A capped excerpt must end on a complete entry, not mid-line.

    The budget is applied to whole ``- `` lines: an earlier implementation
    appended ``line[:room]``, so the injected block could end ``…跑一次
    selfchec`` -- text that looks like a statement but is not one.
    """
    entries = [f"- `{10 + i:02d}:00` （fix）完成了第 {i} 项改动并验证通过" for i in range(6)]
    text = generated_memory_text("2026-11-07", entries=entries)
    write_memory_file(tmp_path, text, "2026-11-07")

    for cap in range(1, len(text) + 1):
        result = read_project_memory(tmp_path, max_chars=cap)
        excerpt = result["excerpt"]
        assert len(excerpt) <= cap, f"cap {cap} exceeded: {len(excerpt)} chars"
        if not excerpt:
            continue
        for line in excerpt.splitlines():
            if line.startswith("- "):
                # Every surviving work line is one of the original entries.
                assert line in entries, f"cap {cap} produced a partial entry: {line!r}"


def test_every_day_keeps_a_line_instead_of_today_eating_the_budget(tmp_path: Path):
    """A busy newest day must not starve every earlier day out of the excerpt.

    Regression. The excerpt was packed newest-first until the budget ran out, so
    a project whose newest record held enough entries spent the whole 1200
    characters on that one day: a real project with 24240 chars over 9 days
    produced an 1067-char excerpt naming only 2026-12-02. Sessions then opened
    with today's full brief and no idea what happened last week, which is the
    question the block exists to answer.
    """
    busy = [f"- `{i:02d}:00` （fix）今天的第 {i} 项改动与验证" for i in range(1, 13)]
    write_memory_file(tmp_path, generated_memory_text("2026-11-07", entries=busy), "2026-11-07")
    older_days = ["2026-11-06", "2026-11-05", "2026-11-04", "2026-11-03"]
    for day in older_days:
        write_memory_file(
            tmp_path,
            generated_memory_text(day, updated=f"{day} 18:00:00", entries=[f"- `18:00` （note）{day} 的记录"]),
            day,
        )

    result = read_project_memory(tmp_path, max_chars=420)

    assert len(result["excerpt"]) <= 420
    assert result["truncated"] is True
    # The newest day leads and is not starved by the older ones.
    assert result["excerpt"].startswith("## 2026-11-07")
    headings = [line for line in result["excerpt"].splitlines() if line.startswith("## ")]
    assert len(headings) == 5, f"only these days survived: {headings}"
    for day in older_days:
        assert f"## {day}" in result["excerpt"], f"{day} was packed out"
    # Every surviving line is whole, and no heading is left without an entry.
    entries = [line for line in result["excerpt"].splitlines() if line.startswith("- ")]
    for entry in entries:
        assert entry in busy or entry in [
            f"- `18:00` （note）{day} 的记录" for day in older_days
        ], f"a partial entry survived: {entry!r}"
    for block in result["excerpt"].split("\n\n"):
        lines = block.splitlines()
        assert lines[0].startswith("## ")
        assert len(lines) > 1, f"heading {lines[0]} has no entry under it"


def test_lessons_excerpt_does_not_let_the_newest_day_evict_the_older_ones(tmp_path: Path):
    """The lessons file has the same budget bug the day records had.

    Keeping lessons in their own file was meant to stop an older lesson ageing
    out with its day; packing the excerpt newest-first reintroduced the very
    failure at the excerpt stage.
    """
    groups = [
        ("2026-11-22", [f"- `{i:02d}:00` 最新一天的教训第 {i} 条：先读代码再断言" for i in range(1, 9)]),
        ("2026-11-07", ["- `09:10` 更早的一条教训：派生文件按写入者标记判定归属"]),
        ("2026-10-30", ["- `20:00` 更早的一条教训：空派生会删文件，要用 known 守卫"]),
    ]
    write_lessons(tmp_path, generated_lessons_text(groups))

    result = read_lessons(tmp_path, max_chars=300)

    assert result["truncated"] is True
    assert "### 2026-11-22" in result["excerpt"]
    assert "### 2026-11-07" in result["excerpt"], "the older lesson was packed out"
    assert "### 2026-10-30" in result["excerpt"], "the oldest lesson was packed out"
    assert result["count"] >= 3


def test_the_nearest_days_win_when_the_budget_cannot_cover_every_day(tmp_path: Path):
    """One line each must go to the *newest* days first, not the oldest.

    The first attempt at fair sharing swept oldest-first, so when a busy newest
    day's lines had already spent most of the budget, the days a session opens
    needing (yesterday, last week) were the ones dropped while 10-26..10-31 got
    a line. Real checklist: the project's own 9-day record kept 10-26..10-30 and
    lost 12-01/11-22/11-07.
    """
    days = ["2026-11-1" + str(i) for i in range(6)]
    for position, day in enumerate(days):
        # Older days hold short lines, the newest day long ones: the shape that
        # makes an oldest-first sweep look "fair" while starving the recent days.
        size = 200 if day == days[-1] else 20
        entries = [f"- `{10 + i:02d}:00` {day} 第 {i} 条：".ljust(size, "记") for i in range(3)]
        write_memory_file(tmp_path, generated_memory_text(day, entries=entries), day)

    result = read_project_memory(tmp_path, max_chars=400)
    headings = [line for line in result["excerpt"].splitlines() if line.startswith("## ")]

    assert result["truncated"] is True
    # The newest day always leads; when not every day fits, the recent ones stay.
    assert headings[0] == f"## {days[-1]}"
    assert f"## {days[-2]}" in headings
    assert f"## {days[0]}" not in headings, f"an ancient day outlived a recent one: {headings}"


def test_a_legacy_single_file_is_read_until_it_is_converted(tmp_path: Path):
    legacy = single_file_memory_path(tmp_path)
    legacy.parent.mkdir(parents=True, exist_ok=True)
    legacy.write_text(generated_memory_text("2026-11-01"), encoding="utf-8")

    result = read_project_memory(tmp_path)

    assert result["exists"] is True
    assert result["legacy"] is True
    assert result["path"] == str(legacy)
    assert result["days"] == []
    assert result["chars"] == len(generated_memory_text("2026-11-01"))
    assert result["excerpt"].startswith("## 2026-11-01")


# ── writing the day records ─────────────────────────────────────────────


def test_render_memory_day_has_the_expected_shape(tmp_path: Path):
    text = generated_memory_text(
        "2026-11-07",
        updated="2026-11-07 10:00:00",
        entries=["- `10:00` （note）记录"],
    )

    assert text.startswith(PROJECT_SUMMARY_MARKER + "\n")
    assert "# 项目工作摘要：Project A · 2026-11-07" in text
    assert "> 项目 ID：`proj-a` · 由 dsh-memory 自动维护 · 更新于 2026-11-07 10:00:00" in text
    # The header names the split the layout makes: work here, lessons there.
    assert "经验教训在 `.agents/memory/LESSONS.md`" in text
    assert "## 2026-11-07" in text
    assert "- `10:00` （note）记录" in text
    assert text.endswith("\n")
    assert "\r" not in text


def test_write_memory_files_is_atomic_lf_and_skips_unchanged(tmp_path: Path):
    days = {
        "2026-11-07": generated_memory_text("2026-11-07"),
        "2026-11-06": generated_memory_text("2026-11-06"),
    }
    written = write_memory_files(tmp_path, days)
    assert sorted(Path(p).name for p in written) == ["2026-11-06.md", "2026-11-07.md"]

    path = day_memory_path(tmp_path, "2026-11-07")
    raw = path.read_bytes()
    assert b"\r\n" not in raw
    assert raw.decode("utf-8") == days["2026-11-07"]
    # No scratch file is left behind by the atomic replace.
    assert not list(memory_dir(tmp_path).glob("*.tmp"))

    # Nothing changed: no file is rewritten (the mtime stays put).
    stat = path.stat()
    assert write_memory_files(tmp_path, days) == []
    assert path.stat().st_mtime_ns == stat.st_mtime_ns

    changed = dict(days)
    changed["2026-11-07"] = generated_memory_text(
        "2026-11-07", entries=["- `11:00` （fix）新增"]
    )
    assert write_memory_files(tmp_path, changed) == [str(path)]
    assert "新增" in path.read_text(encoding="utf-8")


def test_a_day_without_active_records_is_deleted_only_when_known(tmp_path: Path):
    write_memory_file(tmp_path, generated_memory_text("2026-11-01"), "2026-11-01")
    write_memory_file(tmp_path, generated_memory_text("2026-11-02"), "2026-11-02")
    write_memory_file(tmp_path, generated_memory_text("2026-10-01"), "2026-10-01")
    (memory_dir(tmp_path) / "2026-10-02.md").write_text("# 手写\n", encoding="utf-8")

    written = write_memory_files(
        tmp_path,
        {"2026-11-02": generated_memory_text("2026-11-02")},
        known_days={"2026-11-01", "2026-11-02"},
    )

    assert written == []
    # 11-01 was a known day with no active records any more -> deleted.
    assert not day_memory_path(tmp_path, "2026-11-01").exists()
    assert day_memory_path(tmp_path, "2026-11-02").exists()
    # A date the project never knew (another project id sharing the checkout)
    # and a hand-written file both survive.
    assert day_memory_path(tmp_path, "2026-10-01").exists()
    assert (memory_dir(tmp_path) / "2026-10-02.md").exists()


def test_write_memory_files_removes_both_legacy_layouts_when_marked(tmp_path: Path):
    single = single_file_memory_path(tmp_path)
    single.parent.mkdir(parents=True, exist_ok=True)
    single.write_text(generated_memory_text("2026-11-01"), encoding="utf-8")
    root_legacy = legacy_memory_path(tmp_path)
    root_legacy.write_text(
        f"{PROJECT_SUMMARY_MARKER}\n# 项目摘要：旧位置\n\n- `09:00` 旧工作\n",
        encoding="utf-8",
    )

    write_memory_files(tmp_path, {"2026-11-07": generated_memory_text("2026-11-07")})

    assert day_memory_path(tmp_path, "2026-11-07").is_file()
    assert not single.exists()
    assert not root_legacy.exists()


def test_a_hand_written_legacy_file_survives_the_write(tmp_path: Path):
    single = single_file_memory_path(tmp_path)
    single.parent.mkdir(parents=True, exist_ok=True)
    handwritten_single = "# 我自己的笔记\n- 不是生成的文件\n"
    single.write_text(handwritten_single, encoding="utf-8")
    root_legacy = legacy_memory_path(tmp_path)
    handwritten_root = "# 我的根笔记\n- 不能删除\n"
    root_legacy.write_text(handwritten_root, encoding="utf-8")

    write_memory_files(tmp_path, {"2026-11-07": generated_memory_text("2026-11-07")})

    assert single.read_text(encoding="utf-8") == handwritten_single
    assert root_legacy.read_text(encoding="utf-8") == handwritten_root


# ── the undated lessons file ────────────────────────────────────────────


def generated_lessons_text(
    groups: list[tuple[str, list[str]]] | None = None,
    *,
    updated: str = "2026-11-22 13:00:00",
) -> str:
    """A lessons file in the exact shape ``summary._project_lessons`` produces."""
    if groups is None:
        groups = [
            ("2026-11-22", ["- `13:00` 日文件名取 UTC 日期，本地凌晨的记录会落到前一天"]),
            ("2026-11-07", ["- `09:10` 摘要预算按整行丢弃，不能切词"]),
        ]
    return render_lessons(
        project_id="proj-a",
        display_name="Project A",
        updated=updated,
        groups=groups,
    )


def write_lessons(root: Path, text: str) -> Path:
    path = lessons_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_lessons_file_lives_beside_the_day_files(tmp_path: Path):
    assert LESSONS_FILE == "LESSONS.md"
    assert lessons_path(tmp_path) == tmp_path / ".agents" / "memory" / "LESSONS.md"
    # Same directory, but a name no day file can collide with.
    assert lessons_path(tmp_path).parent == memory_dir(tmp_path)
    assert day_memory_path(tmp_path, "2026-11-07") != lessons_path(tmp_path)


def test_lessons_file_is_never_read_as_a_day_record(tmp_path: Path):
    """The day scan matches ``YYYY-MM-DD.md`` only, so lessons stay out of it."""
    write_lessons(tmp_path, generated_lessons_text())

    assert list_memory_files(tmp_path) == []
    memory = read_project_memory(tmp_path)
    assert memory["exists"] is False
    assert memory["days"] == []


def test_read_lessons_keeps_its_group_headings(tmp_path: Path):
    write_lessons(tmp_path, generated_lessons_text())

    result = read_lessons(tmp_path)

    assert result["exists"] is True
    assert result["path"] == str(lessons_path(tmp_path))
    assert result["count"] == 2
    assert result["updated"] == "2026-11-22 13:00:00"
    assert result["chars"] == len(generated_lessons_text())
    # The day grouping is what lets a reader tell last week's lesson from last
    # quarter's; the work excerpt drops headings, this one keeps the nested ones.
    assert "### 2026-11-22" in result["excerpt"]
    assert "### 2026-11-07" in result["excerpt"]
    assert result["excerpt"].index("### 2026-11-22") < result["excerpt"].index("### 2026-11-07")
    assert "日文件名取 UTC 日期" in result["excerpt"]
    # Chrome for a human opening the file, not prompt content.
    assert PROJECT_SUMMARY_MARKER not in result["excerpt"]
    assert "# 经验教训" not in result["excerpt"]
    assert "项目 ID" not in result["excerpt"]
    assert result["truncated"] is False


def test_read_lessons_is_inert_for_a_missing_or_handwritten_file(tmp_path: Path):
    assert read_lessons(tmp_path)["exists"] is False

    handwritten = "# 我自己的坑\n\n- 手写的一条，不该被当成生成物\n"
    write_lessons(tmp_path, handwritten)
    body = read_lessons(tmp_path)
    # No marker means not ours: never read back as a generated record (the
    # writer would otherwise be free to overwrite it).
    assert body["exists"] is False
    assert body["excerpt"] == ""


def test_lessons_excerpt_is_capped_on_a_lesson_boundary(tmp_path: Path):
    entries = [f"- `{10 + i:02d}:00` 第 {i} 条教训：先读代码再断言" for i in range(6)]
    text = generated_lessons_text([("2026-11-22", entries)])
    write_lessons(tmp_path, text)

    for cap in range(1, len(text) + 1):
        result = read_lessons(tmp_path, max_chars=cap)
        excerpt = result["excerpt"]
        assert len(excerpt) <= cap
        for line in excerpt.splitlines():
            if line.startswith("- "):
                assert line in entries, f"cap {cap} produced a partial lesson: {line!r}"
        # A heading whose lessons were all cut away would date an empty group.
        # The single exception is a cap too small for even the first lesson:
        # then the heading itself is the whole (truncated) excerpt.
        if excerpt != "### 2026-11-22":
            assert not excerpt.rstrip().endswith(("### 2026-11-22", "2026-11-22"))


def test_write_lessons_file_is_atomic_and_skips_unchanged(tmp_path: Path):
    text = generated_lessons_text()
    assert write_lessons_file(tmp_path, text) == [str(lessons_path(tmp_path))]
    raw = lessons_path(tmp_path).read_bytes()
    assert b"\r\n" not in raw
    # The writer trims the caller's trailing whitespace and writes LF, so the
    # file is exactly the rendered text minus that one newline.
    assert raw.decode("utf-8") == text.rstrip()
    assert raw.decode("utf-8").endswith("摘要预算按整行丢弃，不能切词")
    assert not list(memory_dir(tmp_path).glob("*.tmp"))

    stat = lessons_path(tmp_path).stat()
    assert write_lessons_file(tmp_path, text) == []
    assert lessons_path(tmp_path).stat().st_mtime_ns == stat.st_mtime_ns


def test_write_lessons_file_never_clobbers_a_handwritten_file(tmp_path: Path):
    """A lessons file without the marker is a human's file: leave it alone."""
    handwritten = "# 我自己的坑\n\n- 手写的一条\n"
    write_lessons(tmp_path, handwritten)

    assert write_lessons_file(tmp_path, generated_lessons_text()) == []
    assert lessons_path(tmp_path).read_text(encoding="utf-8") == handwritten
    # ... and an empty derivation does not delete it either.
    assert write_lessons_file(tmp_path, "") == []
    assert lessons_path(tmp_path).read_text(encoding="utf-8") == handwritten


def test_write_lessons_file_removes_its_own_file_when_no_lesson_remains(tmp_path: Path):
    write_lessons_file(tmp_path, generated_lessons_text())
    assert lessons_path(tmp_path).is_file()

    assert write_lessons_file(tmp_path, "") == [str(lessons_path(tmp_path))]
    assert not lessons_path(tmp_path).exists()


def test_an_unrelated_project_id_cannot_delete_the_lessons_file(tmp_path: Path):
    """Two project ids share one checkout; the silent one must not win.

    A commit reconciles *every* registered project. A path-derived id and a
    git-remote-derived id both resolve to the same root, so the id that never
    recorded a ``postmortem`` used to walk in with an empty derivation and
    delete the lessons file the other id had just written.
    """
    write_lessons_file(tmp_path, generated_lessons_text())
    before = lessons_path(tmp_path).read_text(encoding="utf-8")

    # `known_lessons=False` is what the caller passes for a project with no
    # lesson record at all.
    assert write_lessons_file(tmp_path, "", known_lessons=False) == []
    assert lessons_path(tmp_path).read_text(encoding="utf-8") == before

    # The owning project may still withdraw its last lesson.
    assert write_lessons_file(tmp_path, "", known_lessons=True) == [str(lessons_path(tmp_path))]
    assert not lessons_path(tmp_path).exists()


# ── project rules ───────────────────────────────────────────────────────


def test_read_rules_sorts_by_file_name_and_strips_the_chrome(tmp_path: Path):
    # Written out of alphabetical order on purpose: the injected order must be
    # stable, so it is the file name (not creation time) that decides.
    zeta = write_rule_file(
        tmp_path,
        "zeta.md",
        name="zeta-rule",
        title="乙规则",
        description="乙规则的说明",
        content="乙规则正文。\n\n- 第二条",
        created_at="2026-11-07T10:00:00+00:00",
    )
    alpha = write_rule_file(
        tmp_path,
        "alpha.md",
        name="alpha-rule",
        title="甲规则",
        description="甲规则的说明",
        content="甲规则正文。",
        created_at="2026-11-06T09:00:00+00:00",
    )
    # Things that are not rules: a non-Markdown file, a hidden draft and a
    # retired bundle directory are all ignored by the scan.
    (rules_dir(tmp_path) / "notes.txt").write_text("not a rule", encoding="utf-8")
    (rules_dir(tmp_path) / ".draft.md").write_text(
        "---\nname: draft\n---\n\n# 草稿\n\n正文", encoding="utf-8"
    )
    retired = rules_dir(tmp_path) / "old.retired"
    retired.mkdir()
    (retired / "retired.md").write_text(
        "---\nname: retired\n---\n\n# 旧规则\n\n正文", encoding="utf-8"
    )

    rules, truncated = read_rules(tmp_path)

    assert truncated is False
    assert [rule["name"] for rule in rules] == ["alpha-rule", "zeta-rule"]
    assert [rule["path"] for rule in rules] == [str(alpha), str(zeta)]
    first = rules[0]
    assert first["title"] == "甲规则"  # metadata.title, not the H1 fallback
    assert first["description"] == "甲规则的说明"
    # No frontmatter and no duplicated `# title` heading in the body.
    assert first["content"] == "甲规则正文。"
    assert first["chars"] == len("甲规则正文。")
    assert rules[1]["content"] == "乙规则正文。\n\n- 第二条"


def test_read_rules_reports_budget_truncation(tmp_path: Path):
    for index, filename in enumerate(("a.md", "b.md", "c.md")):
        write_rule_file(
            tmp_path,
            filename,
            name=f"rule-{index}",
            title=f"规则{index}",
            description="说明",
            content=f"正文{index}",
        )

    capped, truncated = read_rules(tmp_path, max_rules=2)
    assert [rule["name"] for rule in capped] == ["rule-0", "rule-1"]
    assert truncated is True

    # A budget too small for even one rule's heading/name overhead reports the
    # loss instead of silently returning nothing.
    squeezed, squeezed_truncated = read_rules(tmp_path, max_chars=10)
    assert squeezed == []
    assert squeezed_truncated is True


def test_a_rule_longer_than_the_budget_is_marked_with_a_pointer(tmp_path: Path):
    body = "很长的规则正文。" * 60
    path = write_rule_file(
        tmp_path,
        "long-rule.md",
        name="long-rule",
        title="超长规则",
        description="说明",
        content=body,
    )

    rules, truncated = read_rules(tmp_path, max_chars=300)

    assert truncated is True
    assert len(rules) == 1
    rule = rules[0]
    assert rule["content"].startswith("很长的规则正文。")
    # The model gets a readable prefix plus the file it can read for the rest,
    # never a silently partial rule, and the other rules keep their budget.
    assert "（规则过长，完整内容见 " in rule["content"]
    assert str(path) in rule["content"]
    assert len(rule["content"]) < len(body)
    assert rule["chars"] == len(rule["content"])


# ── creating a rule ─────────────────────────────────────────────────────


def test_create_rule_writes_frontmatter_and_body_atomically(tmp_path: Path):
    path = create_rule(
        tmp_path,
        name="comments-in-chinese",
        title="注释使用中文",
        description="代码注释必须用中文写",
        content="所有注释使用中文，标识符保留英文。\n",
        created_at="2026-11-07T09:00:00+00:00",
    )

    assert path == rules_dir(tmp_path) / "comments-in-chinese.md"
    assert path.is_file()
    # The temporary file used for the atomic rename is never left behind.
    assert [entry.name for entry in rules_dir(tmp_path).iterdir()] == [
        "comments-in-chinese.md"
    ]

    rules, truncated = read_rules(tmp_path)
    assert truncated is False
    assert len(rules) == 1
    rule = rules[0]
    assert rule["name"] == "comments-in-chinese"
    assert rule["title"] == "注释使用中文"
    assert rule["description"] == "代码注释必须用中文写"
    # The trailing newline from the caller is stripped; the body round-trips.
    assert rule["content"] == "所有注释使用中文，标识符保留英文。"
    assert rule["path"] == str(path)
    raw = path.read_text(encoding="utf-8")
    assert raw.startswith("---\n")
    assert "created-at: 2026-11-07T09:00:00+00:00" in raw


def test_create_rule_refuses_duplicates_without_touching_the_original(tmp_path: Path):
    original = create_rule(
        tmp_path,
        name="no-force-push",
        title="禁止强推",
        description="保护共享分支",
        content="不得对共享分支执行 git push --force。",
        created_at="2026-11-07T09:00:00+00:00",
    )
    before = original.read_text(encoding="utf-8")

    with pytest.raises(ConflictError):
        create_rule(
            tmp_path,
            name="no-force-push",
            title="另一个标题",
            description="另一段说明",
            content="另一段正文",
        )

    # No overwrite happened and no half-written file was left behind.
    assert original.read_text(encoding="utf-8") == before
    rules, _ = read_rules(tmp_path)
    assert len(rules) == 1
    assert rules[0]["content"] == "不得对共享分支执行 git push --force。"


@pytest.mark.parametrize("name", ["Bad Name", "", "  ", "../escape", "UPPER", "under_score"])
def test_create_rule_rejects_a_bad_name(tmp_path: Path, name: str):
    with pytest.raises(ValidationError):
        create_rule(tmp_path, name=name, title="标题", description="说明", content="正文")
    # Validation happens before any directory/file is created.
    assert not rules_dir(tmp_path).exists()


# ── duplicating AGENTS.md ───────────────────────────────────────────────


def test_create_rule_refuses_a_rule_agents_md_already_states(tmp_path: Path):
    # The layout the `animation` checkout actually carries: a lowercase
    # `agents.md` whose table already names every directory.
    (tmp_path / "agents.md").write_text(
        "# animation\n\n## 约定\n\n"
        "- 中间产物只进 `Temp/`；`Output/` 只放成品，不放脚本与缓存。\n"
        "- `Input/` 与 `References/` 为只读素材，不覆盖、不改名、不删除。\n",
        encoding="utf-8",
    )

    with pytest.raises(ConflictError) as raised:
        create_rule(
            tmp_path,
            name="temp-only",
            title="中间产物归 Temp",
            description="规定中间产物放在哪",
            content=(
                "中间产物只进 `Temp/`；`Output/` 只放成品，不放脚本与缓存。\n"
                "`Input/` 与 `References/` 为只读素材，不覆盖、不改名、不删除。"
            ),
        )

    # The refusal names the file that already says it, and nothing was written.
    assert "agents.md" in str(raised.value)
    assert not rules_dir(tmp_path).exists()


def test_create_rule_accepts_a_rule_agents_md_does_not_state(tmp_path: Path):
    (tmp_path / "AGENTS.md").write_text(
        "# project\n\n- 中间产物只进 `Temp/`。\n", encoding="utf-8"
    )

    path = create_rule(
        tmp_path,
        name="pdf-archive",
        title="PDF 归档格式",
        description="规定导出 PDF 的格式",
        content="所有 PDF 必须导出为 PDF/A-2b。\n交付前用 veraPDF 验一遍合规性。",
        created_at="2026-11-07T09:00:00+00:00",
    )

    assert path.is_file()
    # Only the rule file was created: AGENTS.md belongs to the user and is only
    # ever read, never rewritten by the memory system.
    assert (tmp_path / "AGENTS.md").read_text(encoding="utf-8") == (
        "# project\n\n- 中间产物只进 `Temp/`。\n"
    )


def test_agents_duplicate_ignores_fenced_examples(tmp_path: Path):
    # A command sample is an example of the instruction, not the instruction
    # itself, so a rule about that command is not a duplicate of it.
    (tmp_path / "AGENTS.md").write_text(
        "# project\n\n- 发布前先跑检查。\n\n```powershell\nnpm run verify:all\nnpm run lint\n```\n",
        encoding="utf-8",
    )

    assert agents_duplicate(tmp_path, "npm run verify:all\nnpm run lint") is None


def test_agents_duplicate_ignores_the_rules_own_title_heading(tmp_path: Path):
    # render_rule() repeats the title in the body as a `# title` heading. That
    # heading names the rule, so it must not be counted as a clause only the
    # rule carries -- otherwise a rule whose body is *entirely* in AGENTS.md
    # still scores below the threshold and gets written anyway.
    (tmp_path / "AGENTS.md").write_text(
        "# project\n\n- 中间产物只进 `Temp/`；`Output/` 只放成品。\n", encoding="utf-8"
    )
    body = "# 中间产物归 Temp\n\n中间产物只进 `Temp/`；`Output/` 只放成品。"

    found = agents_duplicate(tmp_path, body, title="中间产物归 Temp")

    assert found is not None
    assert found[1] == 1.0


def test_agents_duplicate_is_inert_without_an_instruction_file(tmp_path: Path):
    assert agents_duplicate(tmp_path, "中间产物只进 `Temp/`；`Output/` 只放成品。") is None
    # ... and the write still succeeds there.
    assert create_rule(
        tmp_path,
        name="temp-only",
        title="中间产物",
        description="说明",
        content="中间产物只进 `Temp/`；`Output/` 只放成品。",
    ).is_file()


@pytest.mark.parametrize(
    "overrides",
    [{"title": "  "}, {"description": "\n"}, {"content": "   "}],
)
def test_create_rule_rejects_empty_fields(tmp_path: Path, overrides: dict[str, str]):
    payload = {"name": "valid-name", "title": "标题", "description": "说明", "content": "正文"}
    with pytest.raises(ValidationError):
        create_rule(tmp_path, **{**payload, **overrides})
    assert not rules_dir(tmp_path).exists()


def test_validate_rule_name_trims_and_keeps_kebab_case():
    assert validate_rule_name("  memory-file-location  ") == "memory-file-location"
    assert validate_rule_name("r2") == "r2"
    with pytest.raises(ValidationError):
        validate_rule_name("有中文的名字")


def test_create_rule_failure_leaves_no_partial_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A failed atomic replace must not leave a visible or scratch file."""

    def refuse(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(project_files.os, "replace", refuse)
    with pytest.raises(ValidationError):
        create_rule(
            tmp_path,
            name="crash-rule",
            title="崩溃规则",
            description="说明",
            content="正文",
        )
    assert not (rules_dir(tmp_path) / "crash-rule.md").exists()
    assert list(rules_dir(tmp_path).glob("*.tmp")) == []


# ── legacy layout migration ─────────────────────────────────────────────


def test_write_summaries_removes_a_generated_legacy_root_file(
    tmp_path: Path, memory, project: str
):
    """The old root file was a generated artifact; the new write owns cleanup."""
    root = tmp_path / "repo"
    root.mkdir()
    legacy = root / LEGACY_PROJECT_SUMMARY_FILE
    legacy.write_text(
        f"{PROJECT_SUMMARY_MARKER}\n# 项目摘要：旧位置\n\n- `09:00` 旧工作\n",
        encoding="utf-8",
    )
    memory.ensure_project(project, display_name="Project A", root_path=str(root))
    memory.remember(project_id=project, summary="迁移到 .agents 目录", event_type="fix")

    written = write_project_summaries(memory)

    files = list_memory_files(root)
    assert len(files) == 1
    assert files[0].parent == memory_dir(root)
    assert files[0].suffix == ".md" and len(files[0].stem) == 10
    assert written == [str(files[0])]
    assert "迁移到 .agents 目录" in files[0].read_text(encoding="utf-8")
    assert not legacy.exists()

    # The rewritten file is readable by the same excerpt path the host uses.
    info = read_project_memory(root)
    assert info["exists"] is True
    assert info["excerpt"].startswith("## ")
    assert "迁移到 .agents 目录" in info["excerpt"]
    assert PROJECT_SUMMARY_MARKER not in info["excerpt"]


def test_write_summaries_converts_the_single_file_layout(
    tmp_path: Path, memory, project: str
):
    """The previous ``.agents/memory/MEMORY.md`` is replaced by day files."""
    root = tmp_path / "repo"
    root.mkdir()
    legacy = single_file_memory_path(root)
    legacy.parent.mkdir(parents=True, exist_ok=True)
    legacy.write_text(generated_memory_text("2026-11-01"), encoding="utf-8")
    memory.ensure_project(project, display_name="Project A", root_path=str(root))
    memory.remember(project_id=project, summary="新布局的第一条记录", event_type="fix")

    write_project_summaries(memory)

    assert not legacy.exists()
    files = list_memory_files(root)
    assert len(files) == 1
    assert "新布局的第一条记录" in files[0].read_text(encoding="utf-8")
    assert read_project_memory(root)["legacy"] is False


def test_a_hand_written_root_file_survives_the_migration(
    tmp_path: Path, memory, project: str
):
    """Only a file carrying the writer's marker is provably ours to delete."""
    root = tmp_path / "repo"
    root.mkdir()
    legacy = root / LEGACY_PROJECT_SUMMARY_FILE
    handwritten = "# 我自己的笔记\n- 这条不是生成的文件，不能删除\n"
    legacy.write_text(handwritten, encoding="utf-8")
    memory.ensure_project(project, display_name="Project A", root_path=str(root))
    memory.remember(project_id=project, summary="新位置的工作", event_type="fix")

    write_project_summaries(memory)

    files = list_memory_files(root)
    assert files and "新位置的工作" in files[0].read_text(encoding="utf-8")
    assert legacy.read_text(encoding="utf-8") == handwritten
