import importlib.util
import os

spec = importlib.util.spec_from_file_location(
    "fill", os.path.join(os.path.dirname(__file__), "..", "scripts", "fill_manuscript.py"))
fill = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fill)


def test_lookup_and_format():
    R = {"table5": {"cancer": {"dice": 94.8213}}, "table11": {"unet->full": {"ci": [-1.234, 2.5],
                                                                               "p": 3.1e-56}}, "n": 5055}
    assert fill.fmt(fill.lookup(R, "table5.cancer.dice"), ".2f") == "94.82"
    assert fill.fmt(fill.lookup(R, "table11.unet->full.ci.0"), "+.2f") == "−1.23"
    assert fill.fmt(fill.lookup(R, "table11.unet->full.p"), "p") == "3.10e−56"
    assert fill.fmt(fill.lookup(R, "n"), ",d") == "5,055"
    assert fill.lookup(R, "missing.key") is None


def test_fill_xml_marks_filled_runs_and_keeps_missing():
    xml = ('<w:r><w:rPr><w:highlight w:val="cyan"/></w:rPr><w:t>{{a.b:.1f}}</w:t></w:r>'
           '<w:r><w:rPr><w:highlight w:val="cyan"/></w:rPr><w:t>{{a.c:.1f}}</w:t></w:r>')
    missing = []
    out = fill.fill_xml(xml, {"a": {"b": 1.25}}, missing)
    assert "1.2" in out and 'w:val="yellow"' in out and "{{a.c:.1f}}" in out and len(missing) == 1
