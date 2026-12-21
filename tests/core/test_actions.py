"""Tests for ActionLedger and deterministic oscillation/thrashing detection."""

from pathlib import Path

from agent.core.actions import ActionLedger


def test_single_revert_to_initial_state_is_not_flagged_as_oscillation(tmp_path: Path) -> None:
    target = tmp_path / "app.py"
    target.write_text("x = 1\n", encoding="utf-8")
    ledger = ActionLedger(project_root=tmp_path)

    # Turn 1: add debug print (H0 -> H1)
    ledger.capture_initial_state("write_file", {"path": "app.py"})
    target.write_text("print('debug')\nx = 1\n", encoding="utf-8")
    _, fb1 = ledger.record(
        turn=1, tool_name="write_file", args={"path": "app.py"}, output="Wrote app.py", is_error=False
    )
    assert fb1.warning == ""
    assert not fb1.should_abort

    # Turn 2: remove debug print cleanly back to initial H0 (H1 -> H0)
    target.write_text("x = 1\n", encoding="utf-8")
    entry2, fb2 = ledger.record(
        turn=2, tool_name="edit_file", args={"path": "app.py"}, output="Updated app.py", is_error=False
    )
    assert entry2.reverted_to_turn == 0
    assert fb2.warning == ""
    assert not fb2.should_abort


def test_do_undo_redo_oscillation_warns_then_aborts(tmp_path: Path) -> None:
    target = tmp_path / "app.py"
    target.write_text("x = 1\n", encoding="utf-8")
    ledger = ActionLedger(project_root=tmp_path)

    # H0 -> H1
    ledger.capture_initial_state("write_file", {"path": "app.py"})
    target.write_text("x = 2\n", encoding="utf-8")
    _, fb1 = ledger.record(
        turn=1, tool_name="write_file", args={"path": "app.py"}, output="ok", is_error=False
    )
    assert not fb1.warning

    # H1 -> H0 (first single revert to H0: allowed)
    target.write_text("x = 1\n", encoding="utf-8")
    _, fb2 = ledger.record(
        turn=2, tool_name="replace_lines", args={"path": "app.py"}, output="ok", is_error=False
    )
    assert not fb2.warning

    # H0 -> H1 (true do->undo->redo cycle -> warn!)
    target.write_text("x = 2\n", encoding="utf-8")
    entry3, fb3 = ledger.record(
        turn=3, tool_name="edit_file", args={"path": "app.py"}, output="ok", is_error=False
    )
    assert entry3.reverted_to_turn == 1
    assert "do -> undo -> redo" in fb3.warning
    assert not fb3.should_abort

    # H1 -> H0 again (repeat oscillation -> abort!)
    target.write_text("x = 1\n", encoding="utf-8")
    _, fb4 = ledger.record(
        turn=4, tool_name="write_file", args={"path": "app.py"}, output="ok", is_error=False
    )
    assert fb4.should_abort is True
    assert "oscillation" in fb4.abort_reason


def test_repeated_command_failures_warn_then_abort_and_reset_on_success(tmp_path: Path) -> None:
    target = tmp_path / "app.py"
    target.write_text("x = 0\n", encoding="utf-8")
    ledger = ActionLedger(project_root=tmp_path)
    out = "Exit code: 1\nFAILED test_a.py::test_x - AssertionError in 0.12s"
    out_diff_time = "Exit code: 1\nFAILED test_a.py::test_x - AssertionError in 0.45s"

    # Interleave distinct edits so exact A->A repeat does not trigger; command thrash should.
    for idx, cmd_out in enumerate((out, out_diff_time, out), start=1):
        target.write_text(f"x = {idx}\n", encoding="utf-8")
        ledger.record(
            turn=idx * 2 - 1,
            tool_name="write_file",
            args={"path": "app.py", "content": f"x = {idx}\n"},
            output="ok",
            is_error=False,
        )
        _, fb = ledger.record(
            turn=idx * 2,
            tool_name="execute_command",
            args={"command": "pytest"},
            output=cmd_out,
            is_error=True,
        )
        if idx < 3:
            assert fb.warning == ""
            assert not fb.should_abort
        else:
            assert "failed 3 times" in fb.warning
            assert not fb.should_abort

    # Fix code then passing command resets thrash counter
    target.write_text("x = 99\n", encoding="utf-8")
    ledger.record(
        turn=7,
        tool_name="write_file",
        args={"path": "app.py", "content": "x = 99\n"},
        output="ok",
        is_error=False,
    )
    _, fb_ok = ledger.record(
        turn=8,
        tool_name="execute_command",
        args={"command": "pytest"},
        output="Exit code: 0\n1 passed",
        is_error=False,
    )
    assert fb_ok.warning == ""
    assert not fb_ok.should_abort

    # 4 consecutive identical failures (interleaved with edits) -> abort
    for idx in range(1, 5):
        target.write_text(f"x = {10 + idx}\n", encoding="utf-8")
        ledger.record(
            turn=8 + idx * 2 - 1,
            tool_name="write_file",
            args={"path": "app.py", "content": f"x = {10 + idx}\n"},
            output="ok",
            is_error=False,
        )
        _, fb = ledger.record(
            turn=8 + idx * 2,
            tool_name="execute_command",
            args={"command": "pytest"},
            output=out,
            is_error=True,
        )
        if idx < 4:
            assert not fb.should_abort
        else:
            assert fb.should_abort is True
            assert "failed 4 times" in fb.abort_reason


def test_compact_ledger_renders_hashes_and_reverts(tmp_path: Path) -> None:
    target = tmp_path / "f.py"
    target.write_text("a = 1\n", encoding="utf-8")
    ledger = ActionLedger(project_root=tmp_path)
    ledger.capture_initial_state("write_file", {"path": "f.py"})
    target.write_text("a = 2\n", encoding="utf-8")
    ledger.record(turn=1, tool_name="write_file", args={"path": "f.py"}, output="ok", is_error=False)
    target.write_text("a = 1\n", encoding="utf-8")
    ledger.record(turn=2, tool_name="write_file", args={"path": "f.py"}, output="ok", is_error=False)

    summary = ledger.format_compact_ledger()
    assert len(summary) == 2
    assert "turn 1: write_file(f.py) -> ok [hash=" in summary[0]
    assert "turn 2: write_file(f.py) -> ok [reverted to turn 0]" in summary[1]
