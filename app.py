"""Dry Bean Variety Identification System (Streamlit).
Run: streamlit run app.py   (after running train.py)
"""
import json
import math
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL = Path(__file__).resolve().parent / "model"
st.set_page_config(page_title="Dry Bean Identifier", page_icon="🫘", layout="wide")

# The six measurements the user types. Sizes are in pixels of the study's camera images.
INPUTS = {
    "Area": ("Area (pixels)", "How much surface the bean covers in the image."),
    "Perimeter": ("Perimeter (pixels)", "The distance around the bean's edge."),
    "MajorAxisLength": ("Length (pixels)", "The longest line across the bean (major axis)."),
    "MinorAxisLength": ("Width (pixels)", "The widest line at right angles to the length (minor axis)."),
    "ConvexArea": ("Convex area (pixels)", "Area inside a tight band stretched around the bean. "
                   "It is never smaller than the area."),
    "Extent": ("Extent", "The share of the bean's bounding box that the bean fills."),
}
# Calculated from the inputs: name, plain explanation, inputs used.
DERIVED = {
    "AspectRation": ("Aspect ratio", "Length divided by width; 1 is as wide as long",
                     ["MajorAxisLength", "MinorAxisLength"]),
    "Eccentricity": ("Eccentricity", "How stretched the oval is; 0 is a circle",
                     ["MajorAxisLength", "MinorAxisLength"]),
    "EquivDiameter": ("Equivalent diameter", "Width of a circle with the same area", ["Area"]),
    "Solidity": ("Solidity", "How free of dents the edge is; 1 has none", ["Area", "ConvexArea"]),
    "roundness": ("Roundness", "How close the outline is to a circle", ["Area", "Perimeter"]),
    "Compactness": ("Compactness", "Equivalent diameter divided by length",
                    ["Area", "MajorAxisLength"]),
    "ShapeFactor1": ("Shape factor 1", "Length divided by area", ["Area", "MajorAxisLength"]),
    "ShapeFactor2": ("Shape factor 2", "Area divided by length cubed", ["Area", "MajorAxisLength"]),
    "ShapeFactor3": ("Shape factor 3", "Compactness squared", ["Area", "MajorAxisLength"]),
    "ShapeFactor4": ("Shape factor 4", "How closely the area matches a perfect oval",
                     ["Area", "MajorAxisLength", "MinorAxisLength"]),
}
# Based on the typical (median) size and shape of each variety in the dataset.
ABOUT = {
    "BARBUNYA": "A large, oval bean, about one and a half times as long as it is wide.",
    "BOMBAY": "By far the largest of the seven, more than twice the area of most others.",
    "CALI": "A large bean, more elongated than Barbunya.",
    "DERMASON": "The smallest of the seven, with a moderately oval shape.",
    "HOROZ": "The most elongated: about twice as long as it is wide.",
    "SEKER": "A small bean and the roundest of the seven.",
    "SIRA": "A small-to-medium oval bean, a little larger than Dermason.",
}
NONE = "Choose a sample…"


@st.cache_resource
def load():
    feature_ranges = json.loads((MODEL / "feature_ranges.json").read_text(encoding="utf-8"))
    samples = json.loads((MODEL / "samples.json").read_text(encoding="utf-8"))
    return (joblib.load(MODEL / "mlp_model.pkl"), joblib.load(MODEL / "scaler.pkl"),
            joblib.load(MODEL / "label_encoder.pkl"), feature_ranges, samples)


model, scaler, le, meta, samples = load()
features, ranges = meta["features"], meta["ranges"]


def limits(f):
    """Accepted range: the training range plus a margin, kept physically possible."""
    lo, hi = ranges[f]["min"], ranges[f]["max"]
    margin = 0.2 * (hi - lo)
    low, high = max(lo - margin, 0.8 * lo), hi + margin
    if f in {"Eccentricity", "Extent", "Solidity", "roundness", "Compactness",
             "ShapeFactor3", "ShapeFactor4"}:
        high = min(high, 1.0)
    if f == "AspectRation":
        low = max(low, 1.0)
    return low, high


def derive(v):
    """The other ten features, using the definitions behind the dataset."""
    area, length, width = v["Area"], v["MajorAxisLength"], v["MinorAxisLength"]
    diameter = math.sqrt(4 * area / math.pi)
    return {
        "AspectRation": length / width,
        "Eccentricity": math.sqrt(max(0.0, 1 - (width / length) ** 2)),
        "EquivDiameter": diameter,
        "Solidity": area / v["ConvexArea"],
        "roundness": 4 * math.pi * area / v["Perimeter"] ** 2,
        "Compactness": diameter / length,
        "ShapeFactor1": length / area,
        "ShapeFactor2": area / length ** 3,
        "ShapeFactor3": (diameter / length) ** 2,
        "ShapeFactor4": area / (math.pi * length * width / 4),
    }


def validate(raw):
    """Return (all 16 values or None, errors, number of empty inputs)."""
    values, errors, empty = {}, [], 0
    for f, (name, _) in INPUTS.items():
        text = raw[f].strip()
        if not text:
            empty += 1
            continue
        try:
            v = float(text)
            if not math.isfinite(v):
                raise ValueError
        except ValueError:
            errors.append(f"{name} must be a number (digits and a decimal point only).")
            continue
        low, high = limits(f)
        if not low <= v <= high:
            errors.append(f"{name} must be between {low:.4g} and {high:.4g}.")
            continue
        values[f] = v
    for small, big in [("Area", "ConvexArea"), ("MinorAxisLength", "MajorAxisLength")]:
        if small in values and big in values and values[small] > values[big]:
            errors.append(f"{INPUTS[small][0]} cannot be larger than {INPUTS[big][0]}.")
    if errors or empty:
        return None, errors, empty
    values.update(derive(values))
    for f, (name, _, used) in DERIVED.items():
        low, high = limits(f)
        if not low <= values[f] <= high:
            sources = ", ".join(INPUTS[u][0].split(" (")[0].lower() for u in used)
            errors.append(f"These numbers don't fit one bean: {name.lower()} works out to "
                          f"{fmt(values[f])} (expected {fmt(low)} to {fmt(high)}). Check {sources}.")
    return (None if errors else values), errors, 0


def fmt(x):
    return f"{x:,.1f}" if x >= 100 else f"{x:.3g}"


def percent(p):
    if p < 0.001:
        return "<0.1%"
    if p > 0.999:
        return ">99.9%"
    return f"{p:.1%}"


def size_chart(values, typical, name):
    """Both beans as ovals on one grid: yours solid, the typical one dashed."""
    length = max(values["MajorAxisLength"], typical["MajorAxisLength"])
    width = max(values["MinorAxisLength"], typical["MinorAxisLength"])
    scale = min(320 / length, 170 / width)
    cx, cy, step = 200, 120, 50 * scale  # one grid square is 50 image pixels
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 280" '
             'font-family="sans-serif" font-size="14" fill="#333">'
             '<rect x="0.5" y="0.5" width="399" height="279" rx="6" fill="#fff"/>']
    for i in range(-int(190 / step), int(190 / step) + 1):
        x = cx + i * step
        parts.append(f'<path d="M{x:.1f} 10V230" stroke="#e6e6e6"/>')
    for i in range(-int(110 / step), int(110 / step) + 1):
        y = cy + i * step
        parts.append(f'<path d="M10 {y:.1f}H390" stroke="#e6e6e6"/>')
    parts.append(f'<path d="M20 {cy}H380M{cx} 18V222" stroke="#999" stroke-dasharray="8 3 2 3"/>')
    for bean, style in ((typical, 'stroke="#777" stroke-dasharray="5 4"'),
                        (values, 'stroke="#111"')):
        parts.append(f'<ellipse cx="{cx}" cy="{cy}" rx="{bean["MajorAxisLength"] * scale / 2:.1f}" '
                     f'ry="{bean["MinorAxisLength"] * scale / 2:.1f}" fill="none" '
                     f'stroke-width="1.8" {style}/>')
    parts.append(
        '<path d="M20 248H48" stroke="#111" stroke-width="1.8"/>'
        f'<text x="56" y="252">Your bean: {values["MajorAxisLength"]:.0f} × '
        f'{values["MinorAxisLength"]:.0f} px</text>'
        '<path d="M20 266H48" stroke="#777" stroke-width="1.8" stroke-dasharray="5 4"/>'
        f'<text x="56" y="270">Typical {name}: {typical["MajorAxisLength"]:.0f} × '
        f'{typical["MinorAxisLength"]:.0f} px</text>'
        '<text x="380" y="270" text-anchor="end" fill="#777">Grid: 50 px</text></svg>')
    return "".join(parts)


def load_sample():
    choice = st.session_state.sample_choice
    if choice == NONE:
        reset()
        return
    for f in INPUTS:
        digits = 4 if f == "Extent" else 2
        st.session_state[f"in_{f}"] = f"{round(samples[choice][f], digits):.10g}"


def edited():
    st.session_state.sample_choice = NONE


def reset():
    for f in INPUTS:
        st.session_state[f"in_{f}"] = ""
    st.session_state.sample_choice = NONE


for f in INPUTS:
    st.session_state.setdefault(f"in_{f}", "")

# Cap the page width and trim the top gap, so everything fits on one screen.
st.html("<style>[data-testid='stMainBlockContainer']"
        "{max-width:1200px;padding-top:3.5rem;padding-bottom:1rem}"
        ".st-key-header h1{font-size:2rem;padding:0}"
        # no box around the measurements column
        "[data-testid='stColumn']:has(.st-key-measure_title),"
        "[data-testid='stColumn']:has(.st-key-measure_title)>[data-testid='stVerticalBlock']"
        "{border-color:transparent}"
        # boxes keep their own height when a section opens in another column
        "@media (min-width:640px){"
        "[data-testid='stColumn']:has(.st-key-result_panel),"
        "[data-testid='stColumn']:has(.st-key-drawing_panel)"
        "{align-self:flex-start;min-height:30.5rem}}</style>")
# Opening a collapsed section scrolls the page so its contents are visible.
st.html("""<script>
if (!window.beanScroll) {
  window.beanScroll = true;
  document.addEventListener("click", (event) => {
    const header = event.target.closest("summary");
    if (!header) return;
    // follow the section frame by frame while it opens, so there is no wait
    const section = header.parentElement, start = performance.now();
    const follow = () => {
      if (section.open) {
        // also show any text under the section, such as the recorded variety
        const column = section.closest('[data-testid="stColumn"]');
        const blocks = column.querySelectorAll('[data-testid="stElementContainer"]');
        const last = blocks[blocks.length - 1];
        const bottom = Math.max(last.getBoundingClientRect().bottom,
                                section.getBoundingClientRect().bottom);
        // too tall to fit: keep the header at the top instead
        if (bottom - section.getBoundingClientRect().top > window.innerHeight - 100) {
          section.style.scrollMarginTop = "70px";
          section.scrollIntoView({block: "start"});
        } else {
          const target = bottom > section.getBoundingClientRect().bottom ? last : section;
          target.style.scrollMarginBottom = "24px";
          target.scrollIntoView({block: "nearest"});
        }
      }
      if (performance.now() - start < 600) requestAnimationFrame(follow);
    };
    requestAnimationFrame(follow);
  });
}
</script>""", unsafe_allow_javascript=True)
with st.container(key="header"):
    brand, pick, clear = st.columns([5, 3, 1], vertical_alignment="bottom")
    with brand:
        st.title("🫘 Dry Bean Identifier")
        st.caption("Pick a sample bean, or type six measurements and press Enter.")
    pick.selectbox("Sample bean", [NONE] + list(samples), key="sample_choice",
                   on_change=load_sample)
    clear.button("Reset", key="reset", on_click=reset, width="stretch")

# Inputs, result and size drawing sit side by side; they stack on narrow screens.
inputs, output, drawing = st.columns([5, 4, 4], gap="small", border=True)

with inputs:
    with st.container(key="measure_title"):
        st.subheader("Measurements")
    for i, (f, (label, explanation)) in enumerate(INPUTS.items()):
        # one row per st.columns call keeps the reading order on narrow screens
        if i % 2 == 0:
            cols = st.columns(2)
        low, high = limits(f)
        cols[i % 2].text_input(label, key=f"in_{f}", on_change=edited,
                               help=f"{explanation} Accepted: {low:.4g} to {high:.4g}.")
    st.caption("Pixel values come from the camera setup used to build the dataset, "
               "so measurements from your own photos will not match.")

values, errors, empty = validate({f: st.session_state[f"in_{f}"] for f in INPUTS})

with inputs:
    with st.expander("Ten values calculated for you"):
        if values is None:
            st.write("These appear once all six measurements are valid.")
        else:
            st.table(pd.DataFrame(
                [(name, fmt(values[f]) if values[f] >= 0.1 else f"{values[f]:.5f}", meaning)
                 for f, (name, meaning, _) in DERIVED.items()],
                columns=["Value", "Result", "What it means"]).set_index("Value"))

with output, st.container(key="result_panel"):
    st.subheader("Result")
    if errors:
        st.error("\n".join(f"- {e}" for e in errors))
    elif values is None:
        st.info(f"Enter {empty} more measurement{'s' if empty > 1 else ''} to see a result.")
    else:
        X = scaler.transform(pd.DataFrame([values])[features])
        ranked = sorted(zip(le.classes_, model.predict_proba(X)[0]), key=lambda x: -x[1])
        label, confidence = ranked[0]
        with st.container():
            st.metric("Predicted variety", label.title())
            if confidence >= 0.9:
                st.markdown(":green-badge[High confidence]")
            elif confidence >= 0.6:
                st.markdown(f":blue-badge[Moderate confidence] Next closest: {ranked[1][0].title()}.")
            else:
                st.markdown(f":orange-badge[Low confidence] Also close to {ranked[1][0].title()}. "
                            "Check this bean by eye.")
        for name, p in ranked[:3]:
            st.progress(float(p), text=f"{name.title()}: {percent(p)}")
        with st.expander("All seven varieties"):
            for name, p in ranked:
                st.progress(float(p), text=f"{name.title()}: {percent(p)}")
        choice = st.session_state.sample_choice
        if choice != NONE:
            st.caption(f"Recorded variety of this sample: {samples[choice]['Class'].title()}")

        with drawing, st.container(key="drawing_panel"):
            st.subheader("Size comparison")
            st.image(size_chart(values, samples[label.title()], label.title()), width="stretch")
            st.caption("Length × width drawn as ovals, not photos.")
            st.markdown(f"**About {label.title()}**")
            st.write(ABOUT[label])
