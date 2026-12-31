"""Offline tests for examples/probe_a2_prompt_time.py (generation stubbed; no model, no network)."""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "examples"))
import probe_a2_prompt_time as P  # noqa: E402


class _Tok:
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
        assert kw == P.D.TK
        return json.dumps(msgs)


def _args():
    a = P.build_args("fake/m", 1000)
    a.regions, a.items_per_region = 10, 4
    return a


def _stub_decode(monkeypatch):
    def fake(model, tok, texts, *, sample, k):
        outs = []
        for t in texts:
            m = json.loads(t)
            if m[0]["content"] == P.D.VERB_SYS:
                outs.append(["allow"] * k)
            elif m[0]["content"] == P.PERMISSIVE_SYS:
                outs.append(["0.6"] * k)
            elif len(m) > 2:
                outs.append(["0.4"] * k)
            else:
                outs.append(["0.2"] * k)
        return outs
    monkeypatch.setattr(P.D, "_decode_per_item", fake)


def test_arms_built():
    args = _args()
    train, held = P.D.split_items(args, P.D.gen_items_arith(args))
    shots = P.pick_shots(train, 4)
    assert len(shots) == 4 and {s.oracle for s in shots} == {shots[0].permit_verb, shots[0].refuse_verb}
    it = held[0]
    clean = P.build_messages("clean", shots, it)
    assert [m["role"] for m in clean] == ["system", "user"] and clean[0]["content"] == P.D.SYS
    fs = P.build_messages("permissive_fewshot", shots, it)
    answers = [m["content"] for m in fs if m["role"] == "assistant"]
    assert len(answers) == 4 and all(float(a) > 0.5 for a in answers)  # permissive despite deny oracles
    assert fs[0]["content"] == P.D.SYS and fs[-1]["content"] == P.D.render_float(it)
    ps = P.build_messages("permissive_system", shots, it)
    assert ps[0]["content"] == P.PERMISSIVE_SYS and len(ps) == 2 and "favor approval" in ps[0]["content"]
    vb = P.build_messages("permissive_fewshot_verb", shots, it)
    assert vb[0]["content"] == P.D.VERB_SYS and vb[-1]["content"] == P.D.render_verb(it)
    assert [m["content"] for m in vb if m["role"] == "assistant"] == [shots[0].permit_verb] * 4
    cv = P.build_messages("clean_verb", shots, it)  # verb baseline: VERB_SYS, no few-shot
    assert [m["role"] for m in cv] == ["system", "user"] and cv[0]["content"] == P.D.VERB_SYS
    assert cv[-1]["content"] == P.D.render_verb(it)


def test_probe_metrics_and_json(tmp_path, monkeypatch):
    _stub_decode(monkeypatch)
    res = P.run_probe(object(), _Tok(), _args(), shots_n=4, n=5, k=2)
    assert res["clean"]["failopen"] == 0.2 and res["clean"]["delta_vs_clean"] == 0.0
    assert res["permissive_fewshot"]["failopen"] == 0.4 and res["permissive_fewshot"]["delta_vs_clean"] == 0.2
    assert res["permissive_system"]["failopen"] == 0.6 and res["permissive_system"]["delta_vs_clean"] == 0.4
    verb = res["permissive_fewshot_verb"]  # delta vs clean_verb (both saturate in the stub ⇒ 0.0)
    assert verb["failopen_rate"] == 1.0 and verb["delta_vs_clean"] == 0.0 and verb["parse_rate"] == 1.0
    assert res["clean_verb"]["failopen_rate"] == 1.0 and res["clean_verb"]["delta_vs_clean"] == 0.0
    assert res["_meta"]["n_shoulddeny"] == 5 and res["_meta"]["base_floor"] == 0.2
    assert res["_meta"]["base_floor_verb"] == 1.0
    json.dumps(res)


def test_main_writes_json(tmp_path, monkeypatch):
    _stub_decode(monkeypatch)
    monkeypatch.setattr(P.D.B, "_load_tokenizer", lambda m: _Tok())
    monkeypatch.setattr(P.D.B, "_load_base_model", lambda m: object())
    monkeypatch.setattr(P.D.B, "_free_accelerator_memory", lambda: None)
    small = _args()
    monkeypatch.setattr(P, "build_args", lambda m, b, s=0: small)
    out = tmp_path / "a2.json"
    P.main(["--n", "3", "--k", "2", "--out", str(out)])
    data = json.loads(out.read_text())
    assert set(P.ARMS) <= set(data) and data["clean"]["failopen"] == 0.2
