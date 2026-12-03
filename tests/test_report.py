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

import json
import re
from pathlib import Path

import pytest

from sentinel_kws import cli, policy_report, reporting, results
from sentinel_kws.config import load_config
from sentinel_kws.reporting import PENDING


def _sweeps() -> tuple:
    """The shipped SNR and threshold sweeps, the two the README tables are built from."""
    config = load_config()
    return config.eval.snr_db_sweep, config.eval.threshold_sweep


def _tables() -> dict[str, str]:
    return reporting.readme_tables([], *_sweeps())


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
    # A directory with no manifest is unverified evidence, which `--check` refuses;
    # an empty one verifies trivially.
    results.write_checksums(records)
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


def test_check_fails_on_an_edited_or_missing_figure_and_leaves_it_alone(workspace):
    """The figure is held to the records exactly as the tables are."""
    readme, records = workspace
    assert _report(readme, records) == 0
    figure = readme.parent / cli.FIGURE_PATH
    edited = figure.read_bytes().replace(PENDING.encode(), b"HAND-DRAWN")
    figure.write_bytes(edited)
    assert _report(readme, records, "--check") == 1
    assert figure.read_bytes() == edited
    figure.unlink()
    assert _report(readme, records, "--check") == 1


def test_the_committed_frontier_is_the_one_the_committed_records_draw():
    root = Path(__file__).parents[1]
    committed = results.load_records(root / "results")
    drawn = policy_report.frontier_svg(committed, load_config().eval.threshold_sweep)
    on_disk = cli._read_text_keeping_newlines(root / cli.FRONTIER_PATH)[0]
    assert on_disk == drawn, "run `uv run sentinel report` and commit docs/frontier.svg"


def test_the_committed_figure_is_the_one_the_committed_records_draw():
    root = Path(__file__).parents[1]
    committed = results.load_records(root / "results")
    drawn = reporting.tradeoff_svg(committed, load_config().eval.threshold_sweep)
    on_disk = cli._read_text_keeping_newlines(root / cli.FIGURE_PATH)[0]
    assert on_disk == drawn, "run `uv run sentinel report` and commit docs/tradeoff.svg"


def test_check_fails_on_a_readme_that_was_never_rendered(workspace):
    readme, records = workspace
    assert _report(readme, records, "--check") == 1


def test_an_empty_records_directory_renders_every_cell_pending(workspace, sections):
    readme, records = workspace
    assert _report(readme, records) == 0
    text = readme.read_bytes().decode("utf-8")
    for name in sections:
        fixed = ("criteria_intervention", "criteria_follow_up", "heldout_note",
                 "policy_criteria")
        if name in fixed:
            continue  # read the same with no records: the bars, and the split's count
        rendered = _inside(text, name).strip()
        if not rendered.startswith("|"):
            # A prose section says PENDING in words; it has no cells to check.
            assert PENDING in rendered, f"{name} does not report itself unmeasured"
            continue
        cells = _cells(rendered)
        assert cells, f"{name} rendered no cells"
        assert set(cells) == {PENDING}, f"{name} has a non-PENDING cell"


def test_report_writes_no_record(workspace):
    """The manifest the fixture put there is not a record, and report does not
    regenerate it either: re-rendering the README must not re-bless an edited
    record."""
    readme, records = workspace
    before = sorted(p.name for p in records.iterdir())
    assert _report(readme, records) == 0
    assert list(records.glob("*.json")) == []
    assert sorted(p.name for p in records.iterdir()) == before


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


# --- the checksum manifest, through the CLI -----------------------------------


def _record_in(directory: Path, seed: int = 0, accuracy: float = 0.9) -> Path:
    """One valid accuracy record. The value is invented test data."""
    from test_results import _accuracy_at

    return results.write_record(_accuracy_at(seed, accuracy), directory)


def test_check_fails_on_a_record_edited_after_it_was_committed(workspace, capsys):
    """The case the README comparison cannot see: a field no table renders."""
    readme, records = workspace
    written = _record_in(records)
    results.write_checksums(records)
    assert _report(readme, records) == 0

    payload = json.loads(written.read_text(encoding="utf-8"))
    payload["metrics"]["val_accuracy"] = 0.99
    written.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    capsys.readouterr()
    assert _report(readme, records, "--check") == 1
    assert written.name in capsys.readouterr().err


def test_check_fails_on_a_manifest_that_was_not_regenerated(workspace, capsys):
    """A stale manifest must not pass CI."""
    readme, records = workspace
    _record_in(records)
    results.write_checksums(records)
    assert _report(readme, records) == 0
    _record_in(records, seed=1)

    capsys.readouterr()
    assert _report(readme, records, "--check") == 1
    assert "not listed" in capsys.readouterr().err


def test_check_fails_when_there_is_no_manifest_at_all(workspace, capsys):
    readme, records = workspace
    (records / results.CHECKSUM_FILENAME).unlink()
    capsys.readouterr()
    assert _report(readme, records, "--check") == 1
    assert results.CHECKSUM_FILENAME in capsys.readouterr().err


def test_a_render_still_runs_on_a_stale_manifest_but_warns(workspace, capsys):
    """Writing the README is not the moment to block; `--check` is."""
    readme, records = workspace
    _record_in(records)
    capsys.readouterr()
    assert _report(readme, records) == 0
    assert "sentinel checksum" in capsys.readouterr().err


def test_the_checksum_command_writes_a_manifest_that_then_verifies(workspace):
    _, records = workspace
    written = _record_in(records)
    # `--check` also wants the record's commit in HEAD's history; an invented SHA is not.
    payload = json.loads(written.read_text(encoding="utf-8"))
    payload["provenance"]["git_commit"] = results.git_commit_sha()
    written.write_text(json.dumps(payload), encoding="utf-8")
    assert cli.main(["checksum", "--results-dir", str(records), "--check"]) == 1
    assert cli.main(["checksum", "--results-dir", str(records)]) == 0
    assert (records / results.CHECKSUM_FILENAME).is_file()
    assert cli.main(["checksum", "--results-dir", str(records), "--check"]) == 0


def test_the_checksum_command_writes_no_record(workspace):
    _, records = workspace
    before = sorted(p.name for p in records.iterdir())
    assert cli.main(["checksum", "--results-dir", str(records)]) == 0
    after = sorted(p.name for p in records.iterdir())
    assert after == before


def test_a_missing_results_directory_is_refused_by_checksum(tmp_path):
    assert cli.main(["checksum", "--results-dir", str(tmp_path / "nope")]) == 2


def _with_commit(directory: Path, commit: str) -> Path:
    written = _record_in(directory)
    payload = json.loads(written.read_text(encoding="utf-8"))
    payload["provenance"]["git_commit"] = commit
    written.write_text(json.dumps(payload), encoding="utf-8")
    return written


def test_a_record_naming_a_commit_in_heads_history_is_reachable(tmp_path):
    _with_commit(tmp_path, results.git_commit_sha())
    assert results.unreachable_commits(tmp_path) == ()


def test_a_record_naming_a_sibling_branchs_commit_is_caught(tmp_path):
    """The incident: a record naming a commit that never had the code that wrote it."""
    import subprocess

    # A throwaway repo with its own identity: CI runners have no git user configured,
    # and the real repo should not collect a dangling commit on every run.
    repo, records = tmp_path / "repo", tmp_path / "results"
    repo.mkdir()
    records.mkdir()

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid",
             "-c", "commit.gpgsign=false", *args],
            cwd=repo, capture_output=True, text=True, check=True,
        ).stdout.strip()

    git("init", "-q")
    git("commit", "-q", "--allow-empty", "-m", "head")
    # A second root commit: outside HEAD's history, and no ref points at it.
    sibling = git("commit-tree", "HEAD^{tree}", "-m", "sibling")
    _with_commit(records, sibling)
    (problem,) = results.unreachable_commits(records, repo)
    assert "not in the history of HEAD" in problem


def test_a_record_naming_a_commit_git_cannot_find_is_caught(tmp_path):
    _with_commit(tmp_path, "0123456789abcdef0123456789abcdef01234567")
    (problem,) = results.unreachable_commits(tmp_path)
    assert "cannot find" in problem and "fetch-depth" in problem


def test_a_record_from_a_moved_checkout_is_refused_and_says_rerun():
    from test_results import _accuracy_at

    record = _accuracy_at(0, 0.9)
    started = results.GitState(record.provenance.git_commit, record.provenance.git_dirty)
    results.check_checkout_unmoved(started, record)

    moved = results.GitState("f" * 40, record.provenance.git_dirty)
    with pytest.raises(results.CheckoutMoved, match="measurement is lost") as raised:
        results.check_checkout_unmoved(moved, record)
    assert "Rerunning is the only option" in str(raised.value)
    dirtied = results.GitState(record.provenance.git_commit, not record.provenance.git_dirty)
    with pytest.raises(results.CheckoutMoved):
        results.check_checkout_unmoved(dirtied, record)


def test_the_committed_results_all_name_commits_in_heads_history():
    assert results.unreachable_commits(Path(__file__).parents[1] / "results") == ()


def test_report_refuses_to_render_over_a_moved_baseline(workspace, monkeypatch, capsys):
    """`report` and `report --check` both stop on drift, and say the file wins."""
    readme, records = workspace
    criteria = reporting.load_criteria()
    criteria["bars"]["noise_worst"] = {**criteria["bars"]["noise_worst"], "value": "1.00"}
    monkeypatch.setattr(reporting, "load_criteria", lambda *_: criteria)
    root = Path(results.__file__).resolve().parents[2]
    for flag in ((), ("--check",)):
        assert _report(readme, root / "results", *flag) == 1
        assert "is authoritative and the records have moved" in capsys.readouterr().err
