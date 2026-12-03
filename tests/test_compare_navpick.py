"""scripts/compare_navpick.py: join on episode_id, per-episode differences, end reasons from the job log."""

import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "compare_navpick", Path(__file__).resolve().parents[1] / "scripts" / "compare_navpick.py")
cmp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cmp)

HEADER = "episode,episode_id,scene,start_dist_m,sim_fault,success,steps,return\n"
ROWS = ["0,13589,s02,2.88,0,1,87,9.6\n", "1,48863,s04,4.29,0,0,300,-1.5\n", "2,35555,s11,5.22,1,0,2,-0.01\n"]


def end(t, success, force, holding):  # same format as habitat_navpick.run_episode's last line
    return (f"  end t={t}: pick_success={success} force_terminate={force} articulated_agent_force={{'accum': 47.9,"
            f" 'instant': 32.3}} robot_collisions={{'total_collisions': 0, 'robot_obj_colls': 0}}"
            f" did_violate_hold_constraint=False holding={holding}\n")


def episode(i, eid):
    return f"episode {i:3d}: {{'episode': {i}, 'episode_id': '{eid}', 'scene': 's', 'sim_fault': 0}}\n"


def section():
    return (end(87, True, False, True) + episode(0, "13589") + end(300, False, False, True) + episode(1, "48863")
            + end(2, False, True, False) + episode(2, "35555"))


def write(tmp_path, name, rows):
    path = tmp_path / name
    path.write_text(HEADER + "".join(rows))
    return str(path)


def run(monkeypatch, capsys, *argv):
    monkeypatch.setattr(sys, "argv", ["compare_navpick.py", *argv])
    cmp.main()
    return capsys.readouterr().out


def test_identical_files_and_log(tmp_path, monkeypatch, capsys):
    log = tmp_path / "job.out"
    log.write_text("== check: navmesh\n" + end(30, True, False, True) + episode(0, "13589")  # check: ignored
                   + "== scripted options (upper bound, no LLM)\n" + section()
                   + "== Qwen3-8B teacher acting alone\n" + section())
    out = run(monkeypatch, capsys, write(tmp_path, "a.csv", ROWS), write(tmp_path, "b.csv", ROWS), "--log", str(log))
    assert "3 in both; only in one file: none" in out and "differences in start_dist_m" in out
    assert "per-episode differences in end reason: 0" in out
    assert "end reasons, scripted: {'success': 1, 'timed out holding the object': 1, 'force_terminate': 1}" in out
    assert "VERDICT: IDENTICAL per-episode results on 3 episodes" in out


def test_differences_are_listed_by_episode(tmp_path, monkeypatch, capsys):
    changed = [ROWS[0], "1,48863,s04,4.29,0,1,140,8.0\n"]  # second episode differs; third missing
    out = run(monkeypatch, capsys, write(tmp_path, "a.csv", ROWS), write(tmp_path, "b.csv", changed))
    assert "only in one file: ['35555']" in out
    assert "48863: success 0 vs 1" in out and "48863: steps 300 vs 140" in out
    assert "VERDICT: DIFFERENT" in out and "end reasons not compared" in out
