"""Progress versus no progress, one completed call at a time: what the live guard calls stuck.

A turn is stuck when it stops making progress, not when it runs long. Each call is read for

  * progress -- a file created (strong) or changed (weak); a commit, a publish or upload, a
    passing test or build (strong); a successful call to a target not seen before in the turn,
    or a repeated call that answers something new (weak);
  * stuck signs -- a failure that repeats one seen before, unless the agent moved on to other
    work in between (an edit is not moving on: an edit followed by the same failure is the
    loop); the same failing call failing the same way with no file changed since; a successful
    call answering exactly as before with no progress at all since (half weight, also for a
    read-only call over a target already read).

`points` rises with stuck signs and falls with weak progress; strong progress clears it and ends
the episode. The tool-call count is never a signal on its own: only `no_progress_cap` uses it, as
a soft and high cap (a very long turn whose last `no_progress_window` calls show no progress).
"""
import hashlib
import json
import re

from .state import _failure_sig, canon_tool

# Weights of one call's signs, in points; `stuck_score` points make a turn stuck.
REPEATED_FAILURE = 1.0   # a failure seen before in this turn
FAILED_RETRY = 1.0       # the same call failing again with nothing changed since its last run
SAME_RETRY = 0.5         # the same call answering the same again, nothing changed since
REREAD = 0.5             # a read-only call over a target already read, nothing changed since
WEAK_PROGRESS = 0.5      # a changed file, or a successful call to a new target

_READ_TOOLS = ("view", "grep", "glob")
# A line that reports a failure, at its start: what the output of a call whose exit status went
# unreported (`cmd | tail`) must show to count as failed. A grep hit or a page of HTML that only
# mentions an error does not (`state.ERR_RE` matches anywhere, and read both as failures).
_ERR_LINE_RE = re.compile(
    r"^\s*(?:Traceback \(most recent call last\)|[\w.]*(?:Error|Exception)\b|FAILED\b|FAIL\b|"
    r"ERROR\b|error(?:\[\w+\])?:|npm ERR!|fatal:|BUILD FAILED|\S+\(\d+,\d+\): error\b|"
    r"# fail [1-9]|not ok \d|test result: FAILED|Tests:.*\b[1-9]\d* failed)", re.MULTILINE)
_READ_CMD_RE = re.compile(r"^\s*(?:cat|head|tail|less|ls|dir|find|grep|rg|wc|stat|file|"
                          r"git\s+(?:status|diff|log|show|branch)|sed\s+-n)\b")
_COMMIT_RE = re.compile(r"\bgit\s+(?:commit|push|tag)\b|\bgh\s+(?:release|pr)\s+create\b|"
                        r"\b(?:npm|pnpm|yarn|cargo|twine|poetry)\s+publish\b")
_BUILD_RE = re.compile(r"(?i)(?:^|[\s;&|/])(?:gradlew?(?:\.bat)?|gb|mvnw?|make|cmake|ninja|tsc|"
                       r"go\s+build|cargo\s+(?:build|check)|dotnet\s+build|"
                       r"(?:npm|pnpm|yarn|bun)\s+(?:run\s+)?(?:build|lint|typecheck)|"
                       r"(?:uv\s+)?pip\s+install|python\d?\s+-m\s+(?:build|compileall))\b")
# A non-shell tool, or its `action`, that sends work somewhere (an artifact, a store, a server).
_PUBLISH_RE = re.compile(r"(?i)publish|upload|deploy|release|create_version|push")
_SHELL = ("bash",)
SEEN_CAP = 400           # targets remembered per turn
WINDOW_CAP = 64          # per-call marks kept for the no-progress window


def _h(text):
    return hashlib.md5(text.encode("utf-8", "replace")).hexdigest()[:12]


def _result_hash(text):
    """Two answers are the same when they differ only in numbers (times, counts, addresses)."""
    return _h(re.sub(r"\d+", "#", (text or "")[:4000]))


def _of(d, key, kind):
    """A saved field of the expected kind, or an empty one: a hook reading state written by
    another version must start over rather than fail."""
    v = d.get(key)
    return kind(v) if isinstance(v, kind) else kind()


def call_key(canon, args):
    """What a call acts on: a shell command, a file (with the edit itself for an edit), a
    search, else the whole argument set."""
    if canon in _SHELL:
        return "bash:" + re.sub(r"\s+", " ", str(args.get("command") or "")).strip()[:400]
    path = args.get("file_path") or args.get("path") or args.get("filePath") or ""
    if canon in ("edit", "create"):
        return f"{canon}:{path}:" + _h(json.dumps(args, sort_keys=True, default=str))
    if canon == "view":
        return f"view:{path}:{args.get('offset') or ''}:{args.get('limit') or ''}"
    if canon in ("grep", "glob"):
        return f"{canon}:{args.get('pattern') or ''}:{path}"
    return f"{canon}:" + _h(json.dumps(args, sort_keys=True, default=str))


class ProgressTracker:
    """The per-turn fold, persisted between hook calls with `to_dict` / `ProgressTracker(d)`."""

    def __init__(self, data=None):
        d = data if isinstance(data, dict) else {}
        self.calls = int(d.get("calls", 0))
        self.points = float(d.get("points", 0.0))
        self.seen = _of(d, "seen", dict)        # key -> [result hash, call index, exact hash]
        self.files = _of(d, "files", list)             # paths written or edited this turn
        self.fail_sigs = _of(d, "fail_sigs", dict)     # failure signature -> its last call
        self.last_change = int(d.get("last_change", 0))
        self.last_progress = int(d.get("last_progress", 0))
        self.last_moved_on = int(d.get("last_moved_on", 0))  # last progress but a file change
        self.marks = str(d.get("marks", ""))           # per call: p progress, s stuck, . neither
        self.episode = _of(d, "episode", dict)  # stuck signs since the last strong progress
        self.new_failures = int(d.get("new_failures", 0))  # failures since the last warning
        self.last_warned = int(d.get("last_warned", 0))

    def to_dict(self):
        sigs = sorted(self.fail_sigs.items(), key=lambda kv: kv[1])[-SEEN_CAP:]
        return {"calls": self.calls, "points": self.points, "seen": self.seen,
                "files": self.files[-SEEN_CAP:], "fail_sigs": dict(sigs),
                "last_change": self.last_change, "last_progress": self.last_progress,
                "last_moved_on": self.last_moved_on,
                "marks": self.marks[-WINDOW_CAP:], "episode": self.episode,
                "new_failures": self.new_failures, "last_warned": self.last_warned}

    # ---- one call ---------------------------------------------------------------------
    def update(self, name, args, result, failed, test_status=None, shell_edits=()):
        """Fold one completed call. `failed` is True / False / None (unknown: a shell's output
        decides); `test_status` is `turn.status_of_tests`'s answer for a shell command."""
        self.calls += 1
        n = self.calls
        canon = canon_tool(name)
        args = args if isinstance(args, dict) else {}
        result = result or ""
        if failed is None:                # unreported: a line that reports a failure decides
            failed = canon not in _READ_TOOLS and bool(_ERR_LINE_RE.search(result))
        key = call_key(canon, args)
        rh = _result_hash(result)                 # a failure's: times and counts left out
        eh = _h(result[:4000])                    # a success's: every figure counts
        before = self.seen.get(key)
        unchanged = before is not None and before[1] >= self.last_change
        stuck, strong, weak = 0.0, False, False
        if failed:
            self.new_failures += 1
            sig = canon + ":" + (_failure_sig(result) or rh)
            # The same failure again counts unless the agent moved on in between (anything but
            # an edit: an edit followed by the same failure is the loop itself).
            if self.fail_sigs.get(sig, -1) >= self.last_moved_on:
                stuck += REPEATED_FAILURE
                self._count("repeated failure")
            self.fail_sigs[sig] = n
            if unchanged and before[0] == rh:
                stuck += FAILED_RETRY
                self._count("unchanged retry")
        else:
            cmd = str(args.get("command") or "") if canon in _SHELL else ""
            path = args.get("file_path") or args.get("path") or args.get("filePath") or ""
            if canon in ("edit", "create") or shell_edits:
                if before is None:
                    targets = [path] if path else list(shell_edits)
                    strong = canon == "create" and path not in self.files
                    weak = not strong
                    self.files.extend(t for t in targets if t not in self.files)
            elif cmd and _COMMIT_RE.search(cmd):
                strong = True
            elif cmd and (test_status or _BUILD_RE.search(cmd)):
                strong = True                     # it ran and did not fail: a pass
            elif canon not in _SHELL and _PUBLISH_RE.search(
                    name + " " + str(args.get("action") or "")):
                strong = True
            if not (strong or weak):
                if before is None:
                    weak = True                   # a target not seen before in this turn
                elif before[2:] != [eh]:
                    weak = True                   # the same call, a new answer: a measurement
                elif before[1] >= self.last_progress:     # same answer, nothing gained since
                    read_only = canon in _READ_TOOLS or bool(_READ_CMD_RE.match(cmd))
                    stuck += REREAD if read_only else SAME_RETRY
                    self._count("re-read" if read_only else "unchanged retry")
        if strong or weak:
            self.last_progress = n
            edited = canon in ("edit", "create") or bool(shell_edits)
            if strong or edited:
                self.last_change = n
            if strong or not edited:
                self.last_moved_on = n
        if strong:
            self.points = 0.0
            self.episode = {}
        else:
            self.points = max(0.0, self.points + stuck - (WEAK_PROGRESS if weak else 0.0))
        self.seen[key] = [rh, n, eh]
        if len(self.seen) > SEEN_CAP:
            for k in sorted(self.seen, key=lambda k: self.seen[k][1])[:len(self.seen) - SEEN_CAP]:
                del self.seen[k]
        self.marks = (self.marks + ("p" if strong or weak else "s" if stuck else "."))[-WINDOW_CAP:]
        return strong

    def _count(self, kind):
        self.episode[kind] = self.episode.get(kind, 0) + 1

    # ---- what it adds up to -------------------------------------------------------------
    def calls_since_progress(self):
        return self.calls - self.last_progress

    def score(self, thr):
        """`points` over the stuck threshold: 1.0 or more is stuck."""
        return self.points / max(1e-9, float(thr.get("stuck_score", 6.0)))

    def capped(self, thr):
        """The soft cap: a very long turn with no progress at all in its last window (counted
        afresh from the last warning)."""
        window = int(thr.get("no_progress_window", 30))
        return (self.calls >= int(thr.get("no_progress_cap", 250))
                and self.calls - max(self.last_progress, self.last_warned) >= window)

    def summary(self):
        """`repeated failure x3, unchanged retry x2, no progress in the last 7 call(s)`."""
        parts = [f"{k} x{v}" for k, v in sorted(self.episode.items())]
        since = self.calls_since_progress()
        return ", ".join(parts + [f"no progress in the last {since} call(s)"])

    def mark_warned(self):
        """A warning was given: the score starts over, and only new failures may raise another."""
        self.points = 0.0
        self.new_failures = 0
        self.last_warned = self.calls
