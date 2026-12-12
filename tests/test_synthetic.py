import numpy as np
import pytest

from fpjump import analyse_cmj, analyse_dropjump, analyse_imtp, load_capstone
from fpjump import synthetic as s
from fpjump.io import Trial


def trial(force, **kw):
    plates = s.split(force, **kw)
    return Trial("t", np.arange(len(force)) / s.FS, plates)


@pytest.mark.parametrize("v", [2.2, 2.6, 3.0])
def test_cmj_height(v):
    f, v_true, h = s.cmj(v_to=v)
    r = analyse_cmj(trial(f))
    assert r["takeoff_velocity_m_s"] == pytest.approx(v_true, abs=0.03)
    assert r["height_impulse_cm"] == pytest.approx(h * 100, abs=1.0)
    assert r["height_flight_time_cm"] == pytest.approx(h * 100, abs=1.0)
    assert r["body_weight_N"] == pytest.approx(70 * 9.80665, abs=3)


def test_dropjump():
    f, ct, h = s.dropjump(ct=0.25, v_to=2.4)
    r = analyse_dropjump(trial(f))
    assert r["contact_time_s"] == pytest.approx(ct, abs=0.005)
    assert r["height_flight_time_cm"] == pytest.approx(h * 100, abs=0.5)
    assert r["rsi"] == pytest.approx(h / ct, abs=0.05)
    assert r["body_weight_N"] == pytest.approx(70 * 9.80665, abs=5)


def test_imtp_valid_and_rejections():
    ok = analyse_imtp(trial(s.imtp(peak_net=1800), offsets=(0, 0)), mass_kg=70)
    assert ok["valid"]
    assert ok["net_peak_force_N"] == pytest.approx(1800, abs=15)
    lean = analyse_imtp(trial(s.imtp(lean_N=65), offsets=(0, 0)), mass_kg=70)
    assert not lean["valid"] and "leaning" in lean["flags"]
    dip = analyse_imtp(trial(s.imtp(dip_N=60), offsets=(0, 0)), mass_kg=70)
    assert not dip["valid"] and "countermovement" in dip["flags"]


def test_imtp_asymmetry():
    r = analyse_imtp(trial(s.imtp(), left=0.55, offsets=(0, 0)), mass_kg=70)
    assert r["peak_asym_pct"] == pytest.approx((0.55 - 0.45) / 0.55 * 100, abs=0.5)


def test_capstone_roundtrip_with_blank_vf(tmp_path):
    runs = [s.split(s.cmj(v_to=2.5)[0], seed=i) for i in range(2)]
    p = s.write_capstone_csv(tmp_path / "x.csv", runs, blank_vf=(1, s.PLATES[0]))
    trials = load_capstone(p)
    assert [t.name for t in trials] == ["Run 1", "Run 2"]
    assert set(trials[0].plates) == set(s.PLATES)
    assert trials[1].notes  # beam-sum fallback reported
    assert not np.isnan(trials[1].total).any()
    assert analyse_cmj(trials[1])["height_impulse_cm"] == pytest.approx(2.5 ** 2 / 2 / 9.80665 * 100, abs=1.5)
