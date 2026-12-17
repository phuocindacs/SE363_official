"""Offline unit and parity tests for Milestone M0 (refactors 4.1-4.5).

Run:
    .venv/Scripts/python.exe stream/test_m0.py
"""
import argparse
import json
import subprocess
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for sub in ("model", "llm", "highlight", "pipeline", "video", "collect"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))

import hau_ky  # noqa: E402
import phase  # noqa: E402
import providers  # noqa: E402
import segment  # noqa: E402


def test_google_provider() -> None:
    """4.5: verify google provider config and make_body without network."""
    args = argparse.Namespace(provider="google", model=None, thinking="minimal", json="auto",
                              temperature=None, top_p=None, top_k=None, base_url=None,
                              key_file=None, workers=None, max_tokens=4096)
    providers.resolve(args)
    assert args.model == "gemini-3-flash-preview"
    assert "generativelanguage.googleapis.com" in args.base_url
    body = providers.make_body(args, [{"role": "user", "content": "hi"}])
    assert body["model"] == "gemini-3-flash-preview"
    assert body["reasoning_effort"] == "minimal"
    assert body["temperature"] == 0
    dropped = providers.no_thinking(args, body)
    assert "reasoning_effort" not in dropped
    print("  [PASS] 4.5 google provider make_body")


def test_segment_stateful() -> None:
    """4.2: verify SegState + run_chunk + resplit_product match run_unit_chunked with mock provider."""
    utts = [{"utt_id": f"s{i:04d}", "start": i * 30.0, "end": i * 30.0 + 28.0} for i in range(18)]
    u = {
        "unit": "test_unit", "stream_id": "tt_demo_20261127_0000", "shop": "cocoon",
        "utts": utts, "text": {x["utt_id"]: f"cau {x['utt_id']}" for x in utts},
        "pins": [], "doc": {"window": [0.0, 540.0], "products": []},
    }
    args = argparse.Namespace(provider="google", model="gemini-3-flash-preview", thinking="disabled",
                              json="auto", temperature=0.0, top_p=None, top_k=None, base_url=None,
                              key_file=None, workers=1, max_tokens=4096, chunk_seconds=300,
                              run=0, method="v2c", split_seconds=240)
    providers.resolve(args)

    chunk_replies = [
        json.dumps({"new_products": [{"id": 1, "name": "Serum B5", "code": "1"}],
                    "labels": {f"s{i:04d}": 1 for i in range(10)}}),
        json.dumps({"new_products": [{"id": 2, "name": "Kem chong nang", "code": "2"}],
                    "labels": {f"s{i:04d}": (1 if i < 12 else 2) for i in range(10, 18)}}),
    ]
    idx_call = {"n": 0}

    def fake_call(_args, _key, _body):
        c = chunk_replies[idx_call["n"]]
        idx_call["n"] += 1
        return {"choices": [{"message": {"content": c}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}

    rec = segment.run_unit_chunked(u, args, "dummy", [], call_fn=fake_call)
    # Run incrementally with SegState + run_chunk
    idx_call["n"] = 0
    st = segment.SegState()
    for ch in segment.chunks_of(u, 300):
        segment.run_chunk(u, ch, st, args, "dummy", [], method="v2c", call_fn=fake_call)
    assert st.lab == rec["labels"], f"labels mismatch: {st.lab} vs {rec['labels']}"
    assert st.known == {int(k): v for k, v in rec["names"].items()}
    assert segment.labels_to_products(st.lab, st.known) == rec["products"]

    # Now test resplit_product on product 1 (duration 12*30 = 358s > 240s)
    split_reply = json.dumps({
        "new_products": [{"id": 3, "name": "Combo B5", "code": "3"}],
        "labels": {f"s{i:04d}": (1 if i < 6 else 3) for i in range(12)},
    })

    def fake_split(_args, _key, _body):
        return {"choices": [{"message": {"content": split_reply}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10}}

    res = segment.resplit_product(u, st, 1, args, "dummy", split_seconds=240, call_fn=fake_split)
    assert res["changed"] == 6
    assert res["new_products"] == [3]
    assert st.lab[:6] == [1] * 6 and st.lab[6:12] == [3] * 6 and st.lab[12:] == [2] * 6
    print("  [PASS] 4.2 SegState, run_chunk, resplit_product")


def test_phase_load_once() -> None:
    """4.1: verify load_models + predict_rows matches offline phobert.jsonl <= 1e-4 on prettyskin_0922."""
    runs = sorted(d for d in (ROOT / "data" / "phase_runs" / "20261125_0105" / "runs").glob("g3oof_f*")
                  if (d / "model").exists())
    ref_file = ROOT / "data" / "pipeline" / "tt_prettyskin.vietnam_20261027_0922__0-7193_g3_seg-gemini-3-flash-preview" / "phobert.jsonl"
    if not runs or not ref_file.exists():
        print("  [SKIP] 4.1 weights or prettyskin phobert.jsonl not present")
        return
    ref = {}
    for line in ref_file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            ref[r["id"]] = r["probs"]
    sid = "tt_prettyskin.vietnam_20261027_0922"
    units = phase.read_units(phase.RAW, sid, "s")
    # Pick 12 sentences covered by ref (fast CPU check while testing full 5-model ensemble + raw row interface)
    sample_rows, sample_ref = [], []
    for i, u in enumerate(units):
        uid = f"{sid}/{u['utt_id']}"
        if uid in ref:
            sample_rows.append({
                "id": uid,
                "text": u.get("text") or "",
                "prev": [units[j].get("text") or "" for j in range(max(0, i - 2), i)],
                "next": [units[j].get("text") or "" for j in range(i + 1, min(len(units), i + 3))],
                "comments": [],
            })
            sample_ref.append(ref[uid])
            if len(sample_rows) >= 12:
                break
    models = phase.load_models(runs, device="cpu", threads=4)
    probs = phase.predict_rows(models, sample_rows, batch_size=12)
    max_diff = max(abs(a - b) for p, r in zip(probs, sample_ref) for a, b in zip(p, r))
    assert max_diff <= 1e-4, f"max_diff {max_diff} > 1e-4"
    print(f"  [PASS] 4.1 load_models + predict_rows (12 rows x {len(runs)} models, max_diff={max_diff:.6f})")


def test_hau_ky_parts() -> None:
    """4.4: verify hau_ky.process works on synthetic 5-second .ts parts + parts.csv."""
    import frames
    ffmpeg = frames.find_ffmpeg()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        sid = "tt_synth_20261127_0000"
        sdir = tmp / sid
        pdir = sdir / "parts"
        pdir.mkdir(parents=True)
        # Generate two 4-second synthetic MPEG-TS parts (with color video + sine audio)
        for idx, offset in enumerate((0.0, 4.0)):
            out_ts = pdir / f"part_{idx:05d}.ts"
            r = subprocess.run(
                [ffmpeg, "-hide_banner", "-v", "error", "-y",
                 "-f", "lavfi", "-i", "testsrc=duration=4:size=320x240:rate=15",
                 "-f", "lavfi", "-i", "sine=frequency=440:duration=4:sample_rate=48000",
                 "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-f", "mpegts", str(out_ts)],
                capture_output=True, text=True,
            )
            assert r.returncode == 0, f"ffmpeg synth failed: {r.stderr}"
        (sdir / "parts.csv").write_text("part_00000.ts,100.0,104.0\npart_00001.ts,104.0,108.0\n", encoding="utf-8")
        out_mp4 = tmp / "out.mp4"
        opt = types.SimpleNamespace(no_video=True, mp3=False, export_mp4=out_mp4)
        res = hau_ky.process({"id": "m01_0002", "stream_id": sid, "start": 2.0, "end": 6.5,
                              "session_dir": str(sdir), "texts": ["gia 199k nha"]},
                             str(tmp), ffmpeg, None, opt, tmp)
        assert "flags" in res, f"hau_ky parts failed: {res}"
        assert out_mp4.exists() and out_mp4.stat().st_size > 0
        assert "gia_live" in res["flags"]
        # Verify exported duration matches 4.5s +/- 0.2s
        dur_out = subprocess.run([ffmpeg, "-hide_banner", "-i", str(out_mp4)],
                                 capture_output=True, text=True).stderr
        import re
        m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", dur_out)
        assert m, f"could not parse duration: {dur_out[-200:]}"
        got_s = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])
        assert abs(got_s - 4.5) <= 0.2, f"exported duration {got_s} != 4.5s"
        print(f"  [PASS] 4.4 hau_ky parts merge + export ({got_s:.2f}s)")


if __name__ == "__main__":
    test_google_provider()
    test_segment_stateful()
    test_hau_ky_parts()
    test_phase_load_once()
    print("ALL M0 TESTS PASSED")
