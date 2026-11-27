"""Replays of whole prompt-turns through the plugin's hooks: the loop guard calls a turn stuck when
it stops making progress, not when it runs long.

`fixtures/loopguard/design_pass.json` is synthetic, shaped after a real 132-call design pass (the
same tools in the same order, the same calls failing with the same kinds of error, the same calls
repeated; no real path, command or output): it writes files, uploads assets, publishes versions
and fixes render problems, with a few repeated failures on the way. The judge here calls every
turn it is shown stuck, at 0.80 -- what the real one answered on that pass -- so only the guard's
own reading of the turn can spare it.
"""
import json
import os

from test_live_hooks import call, env, repo, store_for  # noqa: F401  (pytest fixtures)

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "loopguard")

BUILD_FAIL = ("Exit code 2\nsrc/app.ts(14,5): error TS2322: Type 'string' is not assignable to "
              "type 'number'.")
# A short turn that keeps failing the same way: the same build, the same error, six times.
STUCK_LOOP = [
    ("Read", {"file_path": "/r/src/app.ts"}, "1\texport const total = '0'", False),
    ("Edit", {"file_path": "/r/src/app.ts", "old_string": "a", "new_string": "b"},
     "The file /r/src/app.ts has been updated successfully.", False),
] + [("Bash", {"command": "npm run build"}, BUILD_FAIL, True)] * 6


def design_pass():
    with open(os.path.join(FIXTURES, "design_pass.json"), encoding="utf-8") as fh:
        return [(s["tool"], s["input"], s["result"], s["failed"]) for s in json.load(fh)]


def judge_says_stuck(monkeypatch, confidence=0.80):
    from tokeneconomizer.loopguard import judge
    monkeypatch.setattr(judge, "llm_stuck_judge", lambda digest, runner, model="agent": {
        "stuck": True, "confidence": confidence, "reason": "long turn", "_tokens": 1.0})
    monkeypatch.setattr(judge, "llm_nudge_writer", lambda digest, runner, model="agent": {
        "text": "Try something else.", "_tokens": 1.0})


def learned(env, repo, turns=45):
    """The repository's envelope, as the design pass's repository had learned it (~57 calls)."""
    store_for(env, repo).write("envelope.json", {"level": "default", "resolved_snaps": [],
                                                 "resolved_turns": [turns] * 5})


def replay(env, repo, calls, key="t", prompt="go"):
    """One prompt-turn: UserPromptSubmit, then each call as Claude Code reports it (a failed one
    on PostToolUseFailure), then Stop. Returns each call's hook output."""
    base = {"session_id": "s", "transcript_path": "", "cwd": repo, "prompt_id": key}
    call(env, dict(base, hook_event_name="UserPromptSubmit", prompt=prompt))
    outs = []
    for name, args, result, failed in calls:
        if failed:
            p = dict(base, hook_event_name="PostToolUseFailure", error=result)
        else:
            resp = {"stdout": result, "stderr": "", "interrupted": False} if name in (
                "Bash", "PowerShell") else result
            p = dict(base, hook_event_name="PostToolUse", tool_response=resp)
        outs.append(call(env, dict(p, tool_name=name, tool_input=args)))
    call(env, dict(base, hook_event_name="Stop", stop_hook_active=False))
    return outs


def warnings(outs):
    """(call number, kind) for each redirect to the model and each notice to the person."""
    found = []
    for i, o in enumerate(outs, 1):
        if "nudged" in (o.get("systemMessage") or ""):
            found.append((i, "nudge"))
        elif "still looks stuck" in (o.get("systemMessage") or ""):
            found.append((i, "notice"))
    return found


def test_a_long_design_pass_that_keeps_making_progress_is_never_called_stuck(
        env, repo, monkeypatch):
    learned(env, repo)
    judge_says_stuck(monkeypatch)
    outs = replay(env, repo, design_pass())
    assert len(outs) == 132
    assert warnings(outs) == []


def test_the_same_failing_build_six_times_is_called_stuck(env, repo, monkeypatch):
    learned(env, repo)
    judge_says_stuck(monkeypatch)
    found = warnings(replay(env, repo, STUCK_LOOP))
    assert found and found[0][1] == "nudge" and found[0][0] <= len(STUCK_LOOP)


def test_the_loop_is_called_stuck_before_the_repository_is_learned(env, repo):
    """No envelope and no judge: the guard's own reading of the turn decides."""
    found = warnings(replay(env, repo, STUCK_LOOP))
    assert found and found[0][1] == "nudge"


def test_a_long_task_opts_out_by_environment_or_by_a_marker_in_the_prompt(env, repo):
    assert warnings(replay(dict(env, TOKENECONOMIZER_LONG_TASK="1"), repo, STUCK_LOOP)) == []
    assert warnings(replay(env, repo, STUCK_LOOP, key="m",
                           prompt="Port the whole module. [long-task]")) == []
    assert warnings(replay(env, repo, STUCK_LOOP, key="n"))     # the next turn is guarded again


def test_one_nudge_per_episode_and_a_notice_only_after_new_failures(env, repo):
    reread = ("Read", {"file_path": "/r/src/app.ts"}, "1\texport const total = '0'", False)
    # The nudge comes at the fourth failing build (call 6). Re-reading the same unchanged file
    # after it raises the score again, but is no new failure.
    calls = STUCK_LOOP[:6] + [reread] * 20
    assert [k for _, k in warnings(replay(env, repo, calls, key="a"))] == ["nudge"]
    # The same build failing again after the nudge: one notice to the person, then silence.
    calls = STUCK_LOOP + [STUCK_LOOP[-1]] * 12
    assert [k for _, k in warnings(replay(env, repo, calls, key="b"))] == ["nudge", "notice"]


def test_progress_ends_an_episode_and_a_later_one_starts_over(env, repo):
    """A file written ends the episode: a second loop later in the same turn is a new episode,
    and gets its own redirect, not the notice that it is 'still' stuck."""
    write = ("Write", {"file_path": "/r/src/new.ts", "content": "x"},
             "File created successfully at: /r/src/new.ts", False)
    calls = STUCK_LOOP + [write] + [STUCK_LOOP[-1]] * 5
    assert [k for _, k in warnings(replay(env, repo, calls))] == ["nudge", "nudge"]


def test_a_turn_saved_by_another_version_starts_its_count_over():
    from tokeneconomizer.loopguard.progress import ProgressTracker
    p = ProgressTracker({"fail_sigs": ["bash:abc"], "seen": "?", "files": None, "points": 2})
    p.update("Bash", {"command": "npm run build"}, BUILD_FAIL, True)
    assert p.fail_sigs and p.seen and p.points == 2.0


def test_raw_length_only_counts_as_a_high_soft_cap(env, repo):
    """250 calls are no sign of trouble while progress continues; a turn that long whose last 30
    calls made none is."""
    reads = [("Read", {"file_path": f"/r/m{k}.py"}, "1\tx", False) for k in range(240)]
    assert warnings(replay(env, repo, reads, key="busy")) == []
    # Then forty different commands, each failing its own way: no repeat, and no progress.
    idle = [("Bash", {"command": f"./try_{k}.sh"},
             f"Exit code 127\ntry_{chr(97 + k % 26)}{chr(97 + k // 26)}: command not found", True)
            for k in range(40)]
    found = warnings(replay(env, repo, reads + idle, key="idle"))
    assert len(found) == 1 and found[0][1] == "nudge" and found[0][0] >= 270  # once, not again
