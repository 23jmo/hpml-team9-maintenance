"""The sharded collector, against a fake cluster (no kubectl)."""
import json
import threading
import time
from collections import Counter

import pytest

from realcluster.collect import Collector, Item, Target, complete, make_plan, merge
from realcluster.faults import SUPPORTED

N = 4  # fault + recovery steps in the fake recordings


class FakeCluster:
    """Records instantly; targets named in `broken` always fail."""

    def __init__(self, broken=(), flaky=None):
        self.broken, self.flaky = set(broken), dict(flaky or {})
        self.lock = threading.Lock()
        self.calls, self.cleanups, self.load_changes = [], Counter(), Counter()
        self.users = {}

    def set_users(self, target, users, log):
        if self.users.get(target.name) != users:
            self.load_changes[target.name] += 1
            self.users[target.name] = users

    def record(self, target, item, dest, logfile):
        time.sleep(0.02)          # long enough that every worker gets items
        with self.lock:
            self.calls.append((target.name, item.key))
            if self.flaky.get(item.key, 0) > 0:     # fail this item this many times
                self.flaky[item.key] -= 1
                return False
        if target.name in self.broken:
            dest.write_text('{"run": "healthy", "t": 0}\n{"run": "torn')
            return False
        lines = [{"run": "healthy", "fault": None, "target": None, "t": 0, "phase": "healthy"}]
        lines += [{"run": f"{item.fault}:{item.target}", "fault": item.fault,
                   "target": item.target, "t": t, "phase": "fault"} for t in range(N)]
        dest.write_text("".join(json.dumps(x) + "\n" for x in lines))
        return complete(dest, item, N)

    def cleanup(self, target, log):
        with self.lock:
            self.cleanups[target.name] += 1


def targets(*names):
    return [Target.parse(n) for n in names]


def quiet(*_):
    pass


def test_target_parse():
    t = Target.parse("gke_a/boutique2@http://localhost:9091")
    assert (t.context, t.namespace, t.prometheus) == ("gke_a", "boutique2", "http://localhost:9091")
    assert t.name == "gke_a/boutique2"
    t = Target.parse("boutique")
    assert (t.context, t.namespace, t.prometheus) == (None, "boutique", "http://localhost:9090")


def test_plan_is_balanced_and_nested():
    plan = make_plan("online_boutique", 8, [40, 20, 80])
    faults = SUPPORTED["online_boutique"]
    assert len(plan) == 8 * len(faults)
    assert len({it.key for it in plan}) == len(plan)
    for fault in faults:
        mine = [it for it in plan if it.fault == fault]
        assert [it.repeat for it in mine] == list(range(8))
        assert len({it.target for it in mine}) >= 4          # services vary
        assert set(Counter(it.users for it in mine)) == {20, 40, 80}
    # ordered by repeat: the first k * len(faults) items are repeats 0..k-1 of every fault
    k = 2
    head = plan[:k * len(faults)]
    assert Counter(it.fault for it in head) == Counter({f: k for f in faults})


def test_collects_everything_and_merges(tmp_path):
    plan = make_plan("online_boutique", 2, [40, 20])
    fake = FakeCluster()
    failed = Collector(targets("a", "b", "c"), plan, tmp_path, fake, log=quiet).run()
    assert failed == []
    assert len(fake.calls) == len(plan)
    assert len(list((tmp_path / "shards").glob("*.jsonl"))) == len(plan)
    assert not list((tmp_path / "shards").glob("*.partial"))
    assert {name for name, _ in fake.calls} == {"a", "b", "c"}   # all targets worked

    dest = merge(tmp_path, plan, "ctx", "abc123")
    rows = [json.loads(x) for x in dest.read_text().splitlines()]
    runs = Counter(r["run"] for r in rows)
    assert sum(1 for r in runs if r.startswith("healthy#")) == len(plan)
    fault_runs = [r for r in runs if not r.startswith("healthy#")]
    assert len(fault_runs) == len(plan)                # unique per item, even same fault:target
    assert all(runs[r] == N for r in fault_runs)
    assert all(r["namespace"] in ("a", "b", "c") and r["commit"] == "abc123" for r in rows)
    assert {r["users"] for r in rows} == {20, 40}


def test_failed_items_move_to_another_target(tmp_path):
    plan = make_plan("online_boutique", 1, [40])
    fake = FakeCluster(broken={"bad"})
    failed = Collector(targets("bad", "good"), plan, tmp_path, fake, log=quiet).run()
    assert failed == []
    assert len(list((tmp_path / "shards").glob("*.jsonl"))) == len(plan)
    # everything that failed on "bad" was done on "good", and "bad" got cleaned each time
    bad_items = [k for name, k in fake.calls if name == "bad"]
    assert fake.cleanups["bad"] == len(bad_items) > 0
    good_items = {k for name, k in fake.calls if name == "good"}
    assert set(bad_items) <= good_items
    manifest = [json.loads(x) for x in (tmp_path / "manifest.jsonl").read_text().splitlines()]
    assert sum(not r["ok"] for r in manifest) == len(bad_items)
    assert all(r["on"] == "good" for r in manifest if r["ok"])


def test_gives_up_after_max_attempts(tmp_path):
    plan = make_plan("online_boutique", 1, [40])[:3]
    fake = FakeCluster(flaky={plan[0].key: 99})
    failed = Collector(targets("a", "b"), plan, tmp_path, fake, max_attempts=3,
                       log=quiet).run()
    assert [it.key for it in failed] == [plan[0].key]
    assert sum(1 for _, k in fake.calls if k == plan[0].key) == 3
    assert len(list((tmp_path / "shards").glob("*.jsonl"))) == 2


def test_retry_on_the_only_target(tmp_path):
    plan = make_plan("online_boutique", 1, [40])[:2]
    fake = FakeCluster(flaky={plan[1].key: 1})
    failed = Collector(targets("solo"), plan, tmp_path, fake, log=quiet).run()
    assert failed == []
    assert len(list((tmp_path / "shards").glob("*.jsonl"))) == 2


def test_resume_skips_done_items(tmp_path):
    plan = make_plan("online_boutique", 2, [40])
    Collector(targets("a"), plan[:5], tmp_path, FakeCluster(), log=quiet).run()
    fake = FakeCluster()
    c = Collector(targets("a", "b"), plan, tmp_path, fake, log=quiet)
    assert c.skipped == 5
    c.run()
    assert {k for _, k in fake.calls} == {it.key for it in plan[5:]}


def test_prefers_items_at_the_current_load(tmp_path):
    plan = make_plan("online_boutique", 6, [40, 20, 80])
    fake = FakeCluster()
    Collector(targets("a", "b"), plan, tmp_path, fake, log=quiet).run()
    # without the preference, nearly every item would change the load
    assert sum(fake.load_changes.values()) < len(plan) / 3


def test_complete_rejects_partial_recordings(tmp_path):
    it = Item("pod_kill", "cartservice", 0, 40)
    p = tmp_path / "r.jsonl"
    p.write_text("".join(json.dumps({"run": "pod_kill:cartservice", "t": t}) + "\n"
                         for t in range(N - 1)))
    assert not complete(p, it, N)
    p.write_text(p.read_text() + json.dumps({"run": "pod_kill:cartservice", "t": N - 1}) + "\n")
    assert complete(p, it, N)
    p.write_text(p.read_text() + '{"run": "pod_k')
    assert not complete(p, it, N)
    assert not complete(tmp_path / "missing.jsonl", it, N)


@pytest.mark.parametrize("users", [[40], [40, 20, 80]])
def test_plan_uses_only_injectable_targets(users):
    from realcluster.faults import can_inject
    for it in make_plan("online_boutique", 5, users):
        assert can_inject("online_boutique", it.fault, it.target)


def test_a_broken_target_is_retired(tmp_path):
    plan = make_plan("online_boutique", 2, [40])
    fake = FakeCluster(broken={"bad"})
    failed = Collector(targets("bad", "good"), plan, tmp_path, fake, retire_after=3,
                       log=quiet).run()
    assert failed == []
    assert sum(1 for name, _ in fake.calls if name == "bad") == 3
    assert len(list((tmp_path / "shards").glob("*.jsonl"))) == len(plan)


def _script(tmp_path, body):
    import sys
    f = tmp_path / "rec.py"
    f.write_text(body)
    return [sys.executable, str(f)]


def test_wait_or_stop_stops_a_stalled_recorder(tmp_path):
    import subprocess
    import time
    from realcluster.collect import wait_or_stop
    out = tmp_path / "out.txt"
    # writes once, then hangs; on SIGINT it "clears its fault" and exits
    cmd = _script(tmp_path, f"""
import signal, sys, time
open({str(out)!r}, "w").write("x")
def stop(*_):
    open({str(out)!r} + ".cleared", "w").write("ok"); sys.exit(1)
signal.signal(signal.SIGINT, stop)
time.sleep(60)
""")
    p = subprocess.Popen(cmd)
    t0 = time.time()
    rc = wait_or_stop(p, [out], timeout_s=30, stall_s=1.0, poll_s=0.2)
    assert rc is None and time.time() - t0 < 10
    assert (tmp_path / "out.txt.cleared").exists()      # SIGINT, not SIGKILL


def test_wait_or_stop_lets_a_working_recorder_finish(tmp_path):
    import subprocess
    from realcluster.collect import wait_or_stop
    out = tmp_path / "out.txt"
    cmd = _script(tmp_path, f"""
import time
for i in range(6):
    open({str(out)!r}, "a").write("x"); time.sleep(0.3)
""")
    p = subprocess.Popen(cmd)
    assert wait_or_stop(p, [out], timeout_s=30, stall_s=1.0, poll_s=0.1) == 0
