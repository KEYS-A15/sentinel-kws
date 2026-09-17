"""`sentinel report`: rendering committed records into README.md, and `--check`.

Every README here is a throwaway in `tmp_path` and every records directory is empty.
The command renders only what records state, so with no records the only thing it
can write is PENDING -- which is what these tests pin. Nothing here touches the
repository's README or `results/`; the committed pair is checked in
`test_reporting.py`.

No torch: `report` measures nothing, so it must run where the training stack is not
installed, and these tests must not skip there.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from sentinel_kws import cli, reporting
from sentinel_kws.config import load_config
from sentinel_kws.reporting import PENDING


def _tables() -> dict[str, str]:
    return reporting.readme_tables([], load_config().eval.snr_db_sweep)


@pytest.fixture(scope="module")
def sections() -> tuple[str, ...]:
    return tuple(_tables())


def _readme(names: tuple[str, ...]) -> str:
    """A README with hand-written prose before, between and after each marker pair."""
    parts = ["# Title\n\nIntro prose that must survive.\n"]
    for name in names:
        begin, end = reporting.section_markers(name)
        parts.append(
            f"\n## {name}\n\nProse above {name}.\n\n"
            f"{begin}\nstale {name} content\n{end}\n\nProse below {name}.\n"
        )
    parts.append("\nClosing prose.\n")
    return "".join(parts)


def _inside(text: str, name: str) -> str:
    begin, end = reporting.section_markers(name)
    return text.split(begin, 1)[1].split(end, 1)[0]


def _outside(text: str, names: tuple[str, ...]) -> str:
    for name in names:
        text = text.replace(_inside(text, name), "")
    return text


def _cells(table: str) -> list[str]:
    cells: list[str] = []
    for line in table.strip().splitlines()[2:]:
        cells += [c.strip() for c in line.strip().strip("|").split("|")][1:]
    return cells


@pytest.fixture
def workspace(tmp_path, sections) -> tuple[Path, Path]:
    readme = tmp_path / "README.md"
    readme.write_bytes(_readme(sections).encode("utf-8"))
    records = tmp_path / "results"
    records.mkdir()
    return readme, records


def _report(readme: Path, records: Path, *extra: str) -> int:
    return cli.main(
        ["report", "--readme", str(readme), "--results-dir", str(records), *extra]
    )


# --- splicing -----------------------------------------------------------------


def test_rendering_replaces_only_the_region_between_markers(sections):
    text = _readme(sections)
    tables = _tables()
    spliced = reporting.splice_tables(text, tables)

    assert _outside(spliced, sections) == _outside(text, sections)
    for name in sections:
        assert _inside(spliced, name) == f"\n{tables[name]}\n"
        assert f"stale {name} content" not in spliced


def test_rendering_twice_changes_nothing_the_second_time(sections):
    once = reporting.splice_tables(_readme(sections), _tables())
    assert reporting.splice_tables(once, _tables()) == once


@pytest.mark.parametrize("which", [0, 1], ids=["begin", "end"])
def test_a_missing_marker_raises_naming_the_section(sections, which):
    """Skipping the section would leave a table that silently stops regenerating."""
    for name in sections:
        text = _readme(sections).replace(reporting.section_markers(name)[which], "")
        with pytest.raises(reporting.ReadmeSectionError, match=re.escape(repr(name))):
            reporting.splice_tables(text, _tables())


def test_a_missing_marker_fails_the_command_and_leaves_the_readme_alone(
    workspace, sections
):
    readme, records = workspace
    begin, _ = reporting.section_markers(sections[0])
    readme.write_bytes(readme.read_bytes().replace(begin.encode("utf-8"), b""))
    before = readme.read_bytes()
    with pytest.raises(reporting.ReadmeSectionError, match=sections[0]):
        _report(readme, records)
    assert readme.read_bytes() == before


def test_a_duplicated_marker_raises(sections):
    begin, end = reporting.section_markers(sections[0])
    text = _readme(sections) + f"\n{begin}\n{end}\n"
    with pytest.raises(reporting.ReadmeSectionError, match=sections[0]):
        reporting.splice_tables(text, _tables())


def test_reversed_markers_raise(sections):
    begin, end = reporting.section_markers(sections[0])
    swap = "SWAP-PLACEHOLDER"
    text = _readme(sections).replace(begin, swap).replace(end, begin).replace(swap, end)
    with pytest.raises(reporting.ReadmeSectionError, match=sections[0]):
        reporting.splice_tables(text, _tables())


def test_a_marker_for_a_section_nothing_renders_raises(sections):
    """A renamed section left behind in the README is a table nobody regenerates."""
    text = _readme((*sections, "retired_table"))
    with pytest.raises(reporting.ReadmeSectionError, match="retired_table"):
        reporting.splice_tables(text, _tables())


# --- the command --------------------------------------------------------------


def test_report_is_wired():
    assert cli.build_parser().parse_args(["report"]).handler is cli._cmd_report


def test_check_passes_on_a_freshly_rendered_readme(workspace):
    readme, records = workspace
    assert _report(readme, records) == 0
    assert _report(readme, records, "--check") == 0


def test_check_fails_after_an_edit_and_prints_the_diff(workspace, capsys):
    readme, records = workspace
    assert _report(readme, records) == 0
    edited = readme.read_bytes().replace(PENDING.encode(), b"HAND-TYPED", 1)
    readme.write_bytes(edited)
    capsys.readouterr()

    assert _report(readme, records, "--check") == 1
    lines = capsys.readouterr().out.splitlines()
    assert any(line.startswith("-") and "HAND-TYPED" in line for line in lines)
    assert any(line.startswith("+") and PENDING in line for line in lines)
    # --check reports; it never repairs.
    assert readme.read_bytes() == edited


def test_check_fails_on_a_readme_that_was_never_rendered(workspace):
    readme, records = workspace
    assert _report(readme, records, "--check") == 1


def test_an_empty_records_directory_renders_every_cell_pending(workspace, sections):
    readme, records = workspace
    assert _report(readme, records) == 0
    text = readme.read_bytes().decode("utf-8")
    for name in sections:
        rendered = _inside(text, name).strip()
        if not rendered.startswith("|"):
            # A prose section says PENDING in words; it has no cells to check.
            assert PENDING in rendered, f"{name} does not report itself unmeasured"
            continue
        cells = _cells(rendered)
        assert cells, f"{name} rendered no cells"
        assert set(cells) == {PENDING}, f"{name} has a non-PENDING cell"


def test_report_writes_no_record(workspace):
    readme, records = workspace
    assert _report(readme, records) == 0
    assert list(records.iterdir()) == []


def test_a_missing_results_directory_is_refused_rather_than_rendered_as_pending(
    workspace, tmp_path
):
    """A typo in --results-dir must not blank every measured cell back to PENDING."""
    readme, _ = workspace
    before = readme.read_bytes()
    assert _report(readme, tmp_path / "no-such-results") == 2
    assert readme.read_bytes() == before


def test_crlf_line_endings_survive_a_render_and_pass_check(workspace):
    readme, records = workspace
    readme.write_bytes(readme.read_bytes().replace(b"\n", b"\r\n"))
    assert _report(readme, records) == 0
    raw = readme.read_bytes()
    assert b"\r\n" in raw
    assert b"\n" not in raw.replace(b"\r\n", b"")
    assert _report(readme, records, "--check") == 0
