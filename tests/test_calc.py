"""Stage 6a: calculate (arithmetic, unit conversion) and engineering formulas against worked examples."""
import threading

import pytest

import app


def _ctx():
    return app.LoopContext(stop=threading.Event())


@pytest.mark.parametrize("v,src,dst,want", [
    (30, "Nm", "lb-ft", 22.1269), (100, "lb-ft", "Nm", 135.582), (1, "bar", "psi", 14.5038),
    (20, "psi", "kPa", 137.895), (100, "C", "F", 212), (-40, "°F", "°C", -40), (0, "c", "k", 273.15),
    (1, "in", "mm", 25.4), (1, "qt", "L", 0.946353), (1, "lb/min", "g/s", 7.55987), (1000, "cc/min", "l/h", 60),
    (100, "kW", "hp", 134.102), (100, "PS", "kW", 73.5499), (100, "km/h", "mph", 62.1371), (36, "kg/h", "g/s", 10),
])
def test_unit_conversions(v, src, dst, want):
    assert app.convert_units(v, src, dst) == pytest.approx(want, rel=1e-4)


def test_unit_errors():
    with pytest.raises(ValueError, match="Unknown unit"):
        app.convert_units(1, "furlong", "m")
    with pytest.raises(ValueError, match="Can't convert"):
        app.convert_units(1, "bar", "Nm")


def test_safe_eval_allows_maths_only():
    assert app.safe_eval("2.0 * 6000 / 120 * 0.95") == pytest.approx(95)
    assert app.safe_eval("sqrt(16) + 2^3 - abs(-1)") == 11
    assert app.safe_eval("sin(30)") == pytest.approx(0.5)
    assert app.safe_eval("pi * 82.5**2 / 4") == pytest.approx(5345.616, rel=1e-5)
    for bad in ("__import__('os')", "open('x')", "(1).__class__", "9**9999", "x + 1", "[1,2]"):
        with pytest.raises((ValueError, SyntaxError)):
            app.safe_eval(bad)


def test_pressure_ratio_worked_example():
    out = app.run_formula("pressure_ratio", {"boost_bar": 1.5})
    assert out["result"]["pressure ratio"][0] == pytest.approx((1.5e5 + 101325) / 101325, rel=1e-6)
    hi = app.run_formula("pressure_ratio", {"boost_bar": 1.5, "altitude_m": 1500})
    assert hi["result"]["ambient pressure"][0] == pytest.approx(0.8455, rel=2e-3)  # ISA at 1,500 m
    assert hi["result"]["pressure ratio"][0] > out["result"]["pressure ratio"][0]


def test_airflow_and_power_chain():
    air = app.run_formula("engine_airflow", {"displacement_l": 2.0, "rpm": 6000, "ve": 0.95, "boost_bar": 1.5,
                                             "iat_c": 40})
    gs = air["result"]["airflow"][0]
    assert gs == pytest.approx(0.002 * 50 * 0.95 * 251325 / (287.05 * 313.15) * 1000, rel=1e-6)
    assert air["result"]["airflow (lb/min)"][0] == pytest.approx(gs / 7.55987, rel=1e-4)
    pw = app.run_formula("power_from_airflow", {"airflow_gs": gs, "afr": 12, "bsfc_g_kwh": 310})
    assert pw["result"]["power"][0] == pytest.approx(gs / 12 * 3600 / 310, rel=1e-6)


def test_injector_duty_warns_over_85():
    out = app.run_formula("injector_duty", {"power_kw": 250, "bsfc_g_kwh": 320, "cylinders": 4, "injector_cc_min": 440})
    need = 250 * 320 / 60 / 4 / 0.745
    assert out["result"]["fuel per injector"][0] == pytest.approx(need, rel=1e-6)
    assert out["result"]["duty cycle"][0] > 85 and any("limit" in w for w in out["warnings"])


def test_temperatures_torque_gearing_compression():
    assert app.run_formula("intercooler_outlet", {"t_in_c": 150, "ambient_c": 20, "efficiency": 0.7}
                           )["result"]["intercooler outlet"][0] == pytest.approx(59)
    t2 = app.run_formula("compressor_outlet", {"t_in_c": 25, "pressure_ratio": 2.5, "efficiency": 0.72})
    assert t2["result"]["compressor outlet"][0] == pytest.approx(298.15 * (1 + (2.5 ** (0.4 / 1.4) - 1) / 0.72) - 273.15)
    assert app.run_formula("torque_to_power", {"torque_nm": 350, "rpm": 4000})["result"]["power"][0] == \
        pytest.approx(146.6, rel=1e-3)
    assert app.run_formula("power_to_torque", {"power_kw": 147, "rpm": 6000})["result"]["torque"][0] == \
        pytest.approx(233.96, rel=1e-3)
    rs = app.run_formula("road_speed", {"rpm": 3000, "gear_ratio": 0.84, "final_drive": 3.65, "tyre": "235/45R17"})
    assert rs["inputs"]["tyre_diameter_mm"][0] == pytest.approx(17 * 25.4 + 2 * 235 * 0.45)
    assert rs["result"]["road speed"][0] == pytest.approx(118.65, rel=1e-3)
    cr = app.run_formula("compression_ratio", {"bore_mm": 82.5, "stroke_mm": 92.8, "chamber_cc": 40,
                                                "gasket_bore_mm": 84, "gasket_thickness_mm": 0.9})
    assert cr["result"]["compression ratio"][0] == pytest.approx(12.027, rel=1e-3)


def test_out_of_range_inputs_warn_and_units_convert():
    out = app.run_formula("engine_airflow", {"displacement_l": 2.0, "rpm": 15000, "boost_bar": "21.75 psi"})
    assert any("rpm" in w and "outside" in w for w in out["warnings"])
    assert out["inputs"]["boost_bar"][0] == pytest.approx(1.4996, rel=1e-3)
    with pytest.raises(ValueError, match="needs rpm"):
        app.run_formula("engine_airflow", {"displacement_l": 2.0})
    with pytest.raises(ValueError, match="No formula"):
        app.run_formula("warp_drive", {})


def test_tools_record_calls_for_rerun():
    book = app.VisionBook()
    t = {x.name: x for x in app.calc_tools(book)}
    assert "22.1269" in t["calculate"].run({"value": 30, "from": "Nm", "to": "lb-ft"}, _ctx()).text
    assert "= 95" in t["calculate"].run({"expression": "2*6000/120*0.95"}, _ctx()).text
    r = t["engineering"].run({"formula": "torque_to_power", "inputs": {"torque_nm": 350, "rpm": 4000}}, _ctx())
    assert "Formula:" in r.text and "(calculation)" in r.text
    assert "pressure_ratio" in t["engineering"].run({"formula": "list"}, _ctx()).text
    assert [c["tool"] for c in book.calcs] == ["calculate", "calculate", "engineering"]
    again = app.run_formula(book.calcs[2]["args"]["formula"], book.calcs[2]["args"]["inputs"])  # re-run: same result
    assert again["result"] == book.calcs[2]["result"]["result"]
    assert app._marks_data(book)["calcs"] == book.calcs
