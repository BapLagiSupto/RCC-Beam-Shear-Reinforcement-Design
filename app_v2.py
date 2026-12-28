import math
from io import BytesIO

import matplotlib
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from matplotlib.backends.backend_pdf import PdfPages

matplotlib.use("Agg")


THEMES = {
    "Light": {
        "mode": "light",
        "page": "radial-gradient(circle at top left, #ffffff 0%, #edf3fb 40%, #dbe8f5 100%)",
        "sidebar": "#10253f",
        "surface": "rgba(255,255,255,0.88)",
        "surface_2": "#eef4fb",
        "text": "#1b2b3a",
        "muted": "#5a6d80",
        "border": "#c7d5e5",
        "accent": "#1464c0",
        "accent_2": "#0f3d73",
        "good": "#13795b",
        "warn": "#c2691d",
        "bad": "#c0392b",
        "plot_bg": "#f8fbff",
        "plot_grid": "#dce8f5",
        "plot_edge": "#b8cade",
        "beam": "#dceafb",
        "pos": "#57a0ff",
        "neg": "#ef8b7f",
    },
    "Dark": {
        "mode": "dark",
        "page": "radial-gradient(circle at top left, #274869 0%, #1a3350 48%, #112439 100%)",
        "sidebar": "#04152B",
        "surface": "rgba(18,32,48,0.84)",
        "surface_2": "#1a3046",
        "text": "#f3f7fb",
        "muted": "#818181",
        "border": "#29445d",
        "accent": "#66b2ff",
        "accent_2": "#2e7fd6",
        "good": "#3acb8a",
        "warn": "#f2b760",
        "bad": "#ff8175",
        "plot_bg": "#102030",
        "plot_grid": "#244159",
        "plot_edge": "#3c5d79",
        "beam": "#173550",
        "pos": "#66b2ff",
        "neg": "#ff988d",
    },
}


UNIT_SYSTEMS = {
    "Imperial": {
        "label": "Imperial (kip, ft, psi, in)",
        "force": "kip",
        "length": "ft",
        "spacing": "in",
        "defaults": dict(L=20.0, fc=4000.0, bw=16.0, d=22.0, phi=0.75, Av=0.40, fy=60000.0, smax=12.0, smin=4.0, P=12.0, w=9.4),
    },
    "SI": {
        "label": "SI (kN, m, MPa, mm)",
        "force": "kN",
        "length": "m",
        "spacing": "mm",
        "defaults": dict(L=6.0, fc=28.0, bw=400.0, d=550.0, phi=0.75, Av=200.0, fy=420.0, smax=300.0, smin=100.0, P=50.0, w=20.0),
    },
}


def seed_default_model_state(unit, overwrite=False):
    defaults = UNIT_SYSTEMS[unit]["defaults"]
    default_length = float(defaults["L"])
    values = {
        "beam_length": default_length,
        "rel_e": 1.0,
        "rel_i": 1.0,
        "support_count": 2,
        "point_count": 0,
        "udl_count": 1,
        "section_bw": float(defaults["bw"]),
        "section_fc": float(defaults["fc"]),
        "section_av": float(defaults["Av"]),
        "section_smax": float(defaults["smax"]),
        "section_d": float(defaults["d"]),
        "section_phi": float(defaults["phi"]),
        "section_fy": float(defaults["fy"]),
        "section_smin": float(defaults["smin"]),
        "sx_0": 0.0,
        "st_0": "pin",
        "sx_1": default_length,
        "st_1": "roller",
        "pm_0": 5.0,
        "px_0": default_length / 2.0,
        "uw_0": float(defaults["w"]),
        "ua_0": 0.0,
        "ub_0": default_length,
    }
    for key, value in values.items():
        if overwrite or key not in st.session_state:
            st.session_state[key] = value
        widget_name = widget_key(key)
        if overwrite or widget_name not in st.session_state:
            st.session_state[widget_name] = value
    st.session_state["model_unit"] = unit


def widget_key(name):
    return f"widget_{name}"


def sync_widget_to_state(name, cast=None):
    value = st.session_state.get(widget_key(name))
    st.session_state[name] = cast(value) if cast else value


def apply_plot_style(theme):
    plt.rcParams.update(
        {
            "figure.facecolor": theme["plot_bg"],
            "axes.facecolor": theme["plot_bg"],
            "axes.edgecolor": theme["plot_edge"],
            "axes.labelcolor": theme["text"],
            "axes.titlecolor": theme["text"],
            "axes.grid": True,
            "grid.color": theme["plot_grid"],
            "grid.linewidth": 0.8,
            "xtick.color": theme["text"],
            "ytick.color": theme["text"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.family": ["Lato", "DejaVu Sans", "sans-serif"],
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.titleweight": "semibold",
            "axes.labelsize": 10,
            "axes.labelweight": "medium",
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "mathtext.fontset": "custom",
            "mathtext.default": "regular",
            "mathtext.rm": "Lato",
            "mathtext.it": "Lato:italic",
            "mathtext.bf": "Lato:bold",
            "figure.dpi": 180,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.18,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def compute_phi_vc(unit_system, phi, fc, bw, d_eff):
    # ACI simplified Vc: 2 sqrt(fc) bw d in lb, psi and in; 0.17 sqrt(fc) bw d in N, MPa and mm
    factor = 2.0 if unit_system == "Imperial" else 0.17
    return factor * phi * math.sqrt(fc) * bw * d_eff / 1000.0


def d_to_length(unit_system, d_eff):
    return d_eff / 12.0 if unit_system == "Imperial" else d_eff / 1000.0


def spacing_to_length(unit_system, spacing):
    return spacing / 12.0 if unit_system == "Imperial" else spacing / 1000.0


def compute_spacing(av, fy, d_eff, vs_required, smax, smin):
    if vs_required <= 1e-9:
        return smax
    return max(smin, min(smax, (av * fy * d_eff) / (1000.0 * vs_required)))


def first_crossing(x_vals, v_vals, target, x_start=0.0):
    x_vals = np.asarray(x_vals, dtype=float)
    v_vals = np.abs(np.asarray(v_vals, dtype=float))
    mask = x_vals >= float(x_start)
    xs, vs = x_vals[mask], v_vals[mask]
    if xs.size < 2:
        return None
    diff = vs - float(target)
    for idx in range(1, len(xs)):
        if diff[idx] <= 0.0 < diff[idx - 1]:
            x0, x1 = xs[idx - 1], xs[idx]
            d0, d1 = diff[idx - 1], diff[idx]
            return float(x1 if abs(d1 - d0) < 1e-12 else x0 + d0 / (d0 - d1) * (x1 - x0))
    return float(xs[0]) if diff[0] <= 0.0 else None


def sanitize_loads(loads):
    cleaned, warnings = [], []
    for load in loads:
        if load["type"] == "point":
            if abs(load["P"]) <= 1e-9:
                warnings.append("A zero point load was ignored.")
                continue
            cleaned.append(load)
        else:
            if load["b"] - load["a"] <= 1e-9:
                warnings.append("A zero-length UDL was ignored.")
                continue
            if abs(load["w"]) <= 1e-9:
                warnings.append("A zero UDL was ignored.")
                continue
            cleaned.append(load)
    return cleaned, warnings


def is_stable(supports):
    fixed_count = sum(1 for support in supports if support["type"] == "fixed")
    vertical_count = sum(1 for support in supports if support["type"] in {"roller", "pin", "fixed"})
    unique_positions = {round(float(support["x"]), 10) for support in supports}
    return fixed_count >= 1 or (vertical_count >= 2 and len(unique_positions) >= 2)


def validate(data):
    errors, warnings = [], []
    if data["L"] <= 0 or data["E"] <= 0 or data["I"] <= 0:
        errors.append("Span length, E, and I must all be greater than zero.")
    if not 0 < data["phi"] <= 1:
        errors.append("phi must stay between 0 and 1.")
    if min(data["bw"], data["d"], data["fc"], data["Av"], data["fy"], data["smax"], data["smin"]) <= 0:
        errors.append("Concrete and stirrup inputs must be greater than zero.")
    if data["smin"] > data["smax"]:
        errors.append("Minimum spacing cannot be larger than maximum spacing.")
    if len({round(float(s["x"]), 10) for s in data["supports"]}) != len(data["supports"]):
        errors.append("Two supports share the same position.")
    if not is_stable(data["supports"]):
        errors.append("Support layout is unstable. Use one fixed support or two supports at different positions.")
    for idx, support in enumerate(data["supports"], start=1):
        if not 0 <= support["x"] <= data["L"]:
            errors.append(f"Support {idx} is outside the beam span.")
    for idx, load in enumerate(data["loads"], start=1):
        if load["type"] == "point" and not 0 <= load["x"] <= data["L"]:
            errors.append(f"Point load {idx} is outside the beam span.")
        if load["type"] == "udl" and (load["a"] < 0 or load["b"] > data["L"]):
            errors.append(f"UDL {idx} is outside the beam span.")
    if not data["loads"]:
        warnings.append("No loads were entered, so results will be zero.")
    span_depth_units = data["L"] * (12.0 if data["unit"] == "Imperial" else 1000.0)
    if data["d"] > span_depth_units:
        warnings.append("Effective depth is larger than the span, so the d location will be clipped.")
    return errors, warnings


def solve_beam(length, elastic_modulus, inertia, supports, loads):
    # This is the main solver: it breaks the beam into nodes and elements,
    # assembles the stiffness matrix, solves for unknown displacements,
    # then back-calculates reactions and the shear-force diagram.
    nodes = [0.0, float(length)]
    for support in supports:
        nodes.append(float(support["x"]))
    for load in loads:
        if load["type"] == "point":
            nodes.append(float(load["x"]))
        else:
            nodes.extend([float(load["a"]), float(load["b"])])
    nodes = sorted(set(round(value, 10) for value in nodes))
    dof_count = len(nodes) * 2

    def dof(node_index):
        return [2 * node_index, 2 * node_index + 1]

    def beam_k(ei, le):
        return ei / le**3 * np.array([[12, 6 * le, -12, 6 * le], [6 * le, 4 * le**2, -6 * le, 2 * le**2], [-12, -6 * le, 12, -6 * le], [6 * le, 2 * le**2, -6 * le, 4 * le**2]], dtype=float)

    stiffness = np.zeros((dof_count, dof_count), dtype=float)
    force = np.zeros(dof_count, dtype=float)

    for idx in range(len(nodes) - 1):
        le = nodes[idx + 1] - nodes[idx]
        if le <= 0:
            continue
        k_local = beam_k(elastic_modulus * inertia, le)
        indices = dof(idx) + dof(idx + 1)
        for row in range(4):
            for col in range(4):
                stiffness[indices[row], indices[col]] += k_local[row, col]

    for load in loads:
        if load["type"] == "point":
            node = nodes.index(round(float(load["x"]), 10))
            force[2 * node] += float(load["P"])

    for load in loads:
        if load["type"] != "udl":
            continue
        for idx in range(len(nodes) - 1):
            x1, x2 = nodes[idx], nodes[idx + 1]
            if x1 >= load["a"] and x2 <= load["b"]:
                le = x2 - x1
                local = np.array([load["w"] * le / 2.0, load["w"] * le**2 / 12.0, load["w"] * le / 2.0, -load["w"] * le**2 / 12.0], dtype=float)
                force[dof(idx) + dof(idx + 1)] += local

    fixed = []
    for support in supports:
        node = nodes.index(round(float(support["x"]), 10))
        if support["type"] in {"pin", "roller"}:
            fixed.append(2 * node)
        elif support["type"] == "fixed":
            fixed.extend([2 * node, 2 * node + 1])
    fixed = sorted(set(fixed))
    free = [idx for idx in range(dof_count) if idx not in fixed]

    displacements = np.zeros(dof_count, dtype=float)
    if free:
        displacements[free] = np.linalg.solve(stiffness[np.ix_(free, free)], force[free])
    reactions_vector = stiffness @ displacements - force

    reactions = []
    for support in supports:
        node = nodes.index(round(float(support["x"]), 10))
        reactions.append({"x": float(support["x"]), "type": support["type"], "vertical": float(reactions_vector[2 * node])})

    events = {}
    for reaction in reactions:
        events[round(reaction["x"], 10)] = events.get(round(reaction["x"], 10), 0.0) + reaction["vertical"]
    for load in loads:
        if load["type"] == "point":
            events[round(float(load["x"]), 10)] = events.get(round(float(load["x"]), 10), 0.0) + float(load["P"])

    def add_udl(v0, xa, xb):
        return v0 + sum(float(load["w"]) * max(0.0, min(float(load["b"]), xb) - max(float(load["a"]), xa)) for load in loads if load["type"] == "udl")

    eps = max(1e-6, length * 1e-7)
    x_vals, v_vals, current_v, previous_x = [0.0], [0.0], 0.0, 0.0
    if 0.0 in events:
        current_v += events[0.0]
        x_vals.append(0.0)
        v_vals.append(current_v)
    for station in sorted([x for x in events if 0.0 < x < length] + [length]):
        if station > previous_x:
            for xv in np.linspace(previous_x + eps, station, 80):
                x_vals.append(float(xv))
                v_vals.append(float(add_udl(current_v, previous_x, xv)))
        current_v = add_udl(current_v, previous_x, station)
        previous_x = station
        if round(station, 10) in events:
            current_v += events[round(station, 10)]
            x_vals.append(float(station))
            v_vals.append(float(current_v))
    return np.array(x_vals), np.array(v_vals), reactions


def fig_base(theme, height):
    fig, ax = plt.subplots(figsize=(11, height))
    fig.patch.set_facecolor(theme["plot_bg"])
    ax.set_facecolor(theme["plot_bg"])
    for side in ["bottom", "left"]:
        ax.spines[side].set_color(theme["plot_edge"])
    return fig, ax


def draw_arrow(ax, x, y_top, y_tip, head_w, head_h, color, lw=2.0):
    head_base = y_tip + head_h
    ax.plot([x, x], [y_top, head_base], color=color, lw=lw, solid_capstyle="butt")
    ax.add_patch(patches.Polygon([[x, y_tip], [x - head_w / 2, head_base], [x + head_w / 2, head_base]], closed=True, facecolor=color, edgecolor=color))


def draw_grid(ax, x_min, x_max, y_min, y_max, x_minor, x_major, y_minor, y_major, major_color, minor_color):
    x_value = x_min
    while x_value <= x_max + 1e-9:
        is_major = abs((x_value - x_min) / x_major - round((x_value - x_min) / x_major)) < 1e-6
        ax.axvline(x_value, color=major_color if is_major else minor_color, lw=0.8 if is_major else 0.55, alpha=0.70 if is_major else 0.42, zorder=0)
        x_value += x_minor

    y_value = y_min
    while y_value <= y_max + 1e-9:
        is_major = abs((y_value - y_min) / y_major - round((y_value - y_min) / y_major)) < 1e-6
        ax.axhline(y_value, color=major_color if is_major else minor_color, lw=0.8 if is_major else 0.55, alpha=0.70 if is_major else 0.42, zorder=0)
        y_value += y_minor


def draw_support_symbol(ax, support_type, x_value, beam_bottom, scale_x, theme):
    line_color = theme["plot_edge"]
    support_y = beam_bottom - 0.16
    tri_half = 0.18 * scale_x

    if support_type == "fixed":
        # Keep the wall tight to the beam face so it clearly reads as fixed.
        wall_x = x_value - 0.025 * scale_x
        ax.plot(
            [wall_x, wall_x],
            [beam_bottom - 0.78, beam_bottom + 0.56],
            color=theme["accent_2"],
            lw=2.4,
            zorder=5,
            solid_capstyle="butt",
        )
        ax.plot(
            [wall_x + 0.018 * scale_x, wall_x + 0.018 * scale_x],
            [beam_bottom - 0.78, beam_bottom + 0.56],
            color=theme["text"],
            lw=0.65,
            alpha=0.45,
            zorder=6,
            solid_capstyle="butt",
        )
        return

    if support_type == "pin":
        triangle = patches.Polygon(
            [[x_value, support_y + 0.12], [x_value - tri_half, support_y], [x_value + tri_half, support_y]],
            closed=True,
            facecolor=theme["accent"],
            edgecolor=line_color,
            linewidth=1.0,
            zorder=5,
        )
        ax.add_patch(triangle)
        base_y = support_y - 0.015
        ax.plot([x_value - 0.20 * scale_x, x_value + 0.20 * scale_x], [base_y, base_y], color=line_color, lw=1.1, zorder=5)
        return

    if support_type == "roller":
        circle_center_y = support_y + 0.065
        ax.scatter([x_value], [circle_center_y], s=170, facecolors=theme["accent"], edgecolors=line_color, linewidths=1.0, zorder=6)
        base_y = support_y - 0.005
        ax.plot([x_value - 0.18 * scale_x, x_value + 0.18 * scale_x], [base_y, base_y], color=line_color, lw=1.1, zorder=5)
        return

    ax.plot([x_value - 0.20 * scale_x, x_value + 0.20 * scale_x], [support_y - 0.015, support_y - 0.015], color=line_color, lw=1.1, zorder=5)


def draw_bottom_axis(ax, length, x_min, beam_bottom, unit_label, event_points, theme):
    axis_y = beam_bottom - 1.02
    ax.annotate("", xy=(length + 0.30, axis_y), xytext=(0.0, axis_y), arrowprops=dict(arrowstyle="-|>", lw=1.2, color=theme["text"]))

    tick_pool = sorted({0.0, float(length), *[float(point) for point in event_points if 0.0 <= float(point) <= float(length)]})
    if len(tick_pool) > 8:
        tick_pool = sorted(set(np.linspace(0.0, float(length), 6).round(3)).union({0.0, float(length)}))

    for point in tick_pool:
        ax.plot([point, point], [axis_y - 0.06, axis_y + 0.06], color=theme["text"], lw=1.0, zorder=6)
        ax.text(point, axis_y - 0.10, f"{point:g}", ha="center", va="top", fontsize=8.5, color=theme["text"])

    ax.text(length + 0.36, axis_y + 0.01, f"x ({unit_label})", ha="left", va="center", fontsize=8.5, color=theme["text"], style="italic")


def fig_beam(length, supports, loads, unit, theme):
    fig, ax = plt.subplots(figsize=(11.2, 5.3))
    fig.patch.set_facecolor(theme["plot_bg"])
    ax.set_facecolor(theme["plot_bg"])
    ax.set_title("Beam layout", loc="left", fontsize=12.5, fontweight="bold", color=theme["text"], pad=8)

    pad = 0.12 * length
    x_min = -pad * 0.15
    x_max = length + pad * 0.55
    y_min, y_max = -1.8, 1.55
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    draw_grid(
        ax,
        x_min,
        x_max,
        y_min,
        y_max,
        x_minor=max(length / 40.0, 0.25),
        x_major=max(length / 10.0, 1.0),
        y_minor=0.12,
        y_major=0.36,
        major_color=theme["plot_grid"],
        minor_color=theme["border"],
    )

    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])

    beam_center_y = -0.05
    beam_depth = 0.18
    beam_bottom = beam_center_y - beam_depth / 2.0
    beam_fill = "#5f84ff"
    beam_edge = "#1f35c7"
    force_unit = "kip" if unit == "Imperial" else "kN"
    beam = patches.Rectangle((0.0, beam_bottom), length, beam_depth, facecolor=beam_fill, edgecolor=beam_edge, linewidth=1.6, zorder=3)
    ax.add_patch(beam)
    ax.plot([0.0, length], [beam_center_y + beam_depth / 2.0, beam_center_y + beam_depth / 2.0], color="#1427b2", lw=1.3, zorder=4)
    ax.plot([0.0, length], [beam_center_y - beam_depth / 2.0, beam_center_y - beam_depth / 2.0], color="#2243dc", lw=1.0, zorder=4)

    scale_x = max(length / 10.0, 1.0)
    for support in supports:
        draw_support_symbol(ax, support["type"], float(support["x"]), beam_bottom, scale_x, theme)

    for load in loads:
        if load["type"] == "point":
            x_value = float(load["x"])
            magnitude = abs(float(load["P"]))
            color = "#f05a58"
            y_top = 0.95
            y_tip = beam_center_y + beam_depth / 2.0 + 0.02
            head_h = 0.08
            head_w = 0.12 * scale_x
            ax.plot([x_value, x_value], [y_top, y_tip + head_h], color=color, lw=1.3, zorder=6)
            ax.add_patch(
                patches.Polygon(
                    [[x_value, y_tip], [x_value - head_w / 2.0, y_tip + head_h], [x_value + head_w / 2.0, y_tip + head_h]],
                    closed=True,
                    facecolor=color,
                    edgecolor=color,
                    zorder=6,
                )
            )
            ax.text(x_value, y_top + 0.12, f"{magnitude:.2f} {force_unit}", ha="center", va="bottom", fontsize=8.3, color=color, fontweight="medium")
        else:
            start_x = float(load["a"])
            end_x = float(load["b"])
            w_value = abs(float(load["w"]))
            color = "#efb84d"
            top_y = 0.88
            tip_y = beam_center_y + beam_depth / 2.0 + 0.02
            ax.plot([start_x, end_x], [top_y, top_y], color=color, lw=1.6, zorder=5)
            arrow_count = max(3, min(14, int((end_x - start_x) / max(length, 1.0) * 22) + 2))
            for x_value in np.linspace(start_x, end_x, arrow_count):
                ax.plot([x_value, x_value], [top_y, tip_y + 0.06], color=color, lw=1.0, zorder=5)
                ax.add_patch(
                    patches.Polygon(
                        [[x_value, tip_y], [x_value - 0.08 * scale_x, tip_y + 0.06], [x_value + 0.08 * scale_x, tip_y + 0.06]],
                        closed=True,
                        facecolor=color,
                        edgecolor=color,
                        zorder=5,
                    )
                )
            ax.text((start_x + end_x) / 2.0, top_y + 0.08, f"{w_value:.2f} {'kip/ft' if unit == 'Imperial' else 'kN/m'}", ha="center", va="bottom", fontsize=8.5, color=color, fontweight="medium")

    event_points = [support["x"] for support in supports]
    for load in loads:
        if load["type"] == "point":
            event_points.append(load["x"])
        else:
            event_points.extend([load["a"], load["b"]])
    draw_bottom_axis(ax, length, x_min, beam_bottom, UNIT_SYSTEMS[unit]["length"], event_points, theme)
    return fig


def activate_editor_from_element(kind, index=None):
    panel_map = {
        "beam": "beam",
        "support": "supports",
        "point": "point_loads",
        "udl": "distributed_loads",
    }
    if kind not in panel_map:
        return
    st.session_state["editor_panel"] = panel_map[kind]
    st.session_state["focused_element"] = {"kind": kind, "index": index}


def build_plotly_beam_figure(length, supports, loads, unit):
    beam_y = -0.02
    beam_h = 0.22
    beam_top = beam_y + beam_h / 2
    beam_bottom = beam_y - beam_h / 2
    scale_x = max(length / 10.0, 1.0)
    x_min = -max(0.6, 0.08 * length)
    x_max = length + max(0.9, 0.10 * length)
    y_min = -1.62
    y_max = 1.36
    force_unit = UNIT_SYSTEMS[unit]["force"]
    length_unit = UNIT_SYSTEMS[unit]["length"]
    axis_y = beam_bottom - 0.96

    canvas_bg = "#16293b"
    major_grid = "rgba(83, 128, 171, 0.42)"
    minor_grid = "rgba(61, 95, 127, 0.24)"
    beam_fill = "#6f8fff"
    beam_edge = "#1734c4"
    beam_edge_dark = "#102792"
    support_fill = "#77a8ff"
    support_line = "#e8f0fa"
    point_color = "#ff6966"
    udl_color = "#f3bf4f"
    axis_color = "#dde8f5"

    fig = go.Figure()

    fig.add_shape(
        type="rect",
        x0=0.0,
        x1=length,
        y0=beam_bottom,
        y1=beam_top,
        line=dict(color=beam_edge, width=2.8),
        fillcolor=beam_fill,
        layer="above",
    )
    fig.add_shape(
        type="line",
        x0=0.0,
        x1=length,
        y0=beam_top,
        y1=beam_top,
        line=dict(color=beam_edge_dark, width=2.0),
    )
    fig.add_shape(
        type="line",
        x0=0.0,
        x1=length,
        y0=beam_bottom,
        y1=beam_bottom,
        line=dict(color="#2947de", width=1.6),
    )

    beam_x = np.linspace(0.0, length, 90)
    fig.add_trace(
        go.Scatter(
            x=beam_x,
            y=np.full_like(beam_x, beam_y),
            mode="markers",
            marker=dict(size=18, color="rgba(255,255,255,0.01)"),
            customdata=[["beam", -1]] * len(beam_x),
            hovertemplate="Beam<extra></extra>",
            showlegend=False,
            name="beam",
        )
    )

    for support_index, support in enumerate(supports):
        sx = float(support["x"])
        support_type = support["type"]
        if support_type == "fixed":
            fixed_on_left = sx <= length / 2.0
            wall_x = sx - 0.005 * scale_x if fixed_on_left else sx + 0.005 * scale_x
            wall_y0 = beam_bottom - 0.34
            wall_y1 = beam_top + 0.22
            fig.add_shape(
                type="rect",
                x0=wall_x - 0.024 * scale_x if fixed_on_left else wall_x - 0.004 * scale_x,
                x1=wall_x + 0.004 * scale_x if fixed_on_left else wall_x + 0.024 * scale_x,
                y0=wall_y0,
                y1=wall_y1,
                line=dict(color="rgba(0,0,0,0)", width=0),
                fillcolor="rgba(8,18,32,0.35)",
            )
            fig.add_shape(
                type="line",
                x0=wall_x,
                x1=wall_x,
                y0=wall_y0,
                y1=wall_y1,
                line=dict(color=support_line, width=6.0),
            )
            fig.add_shape(
                type="line",
                x0=wall_x + 0.014 * scale_x if fixed_on_left else wall_x - 0.014 * scale_x,
                x1=wall_x + 0.014 * scale_x if fixed_on_left else wall_x - 0.014 * scale_x,
                y0=wall_y0,
                y1=wall_y1,
                line=dict(color="rgba(8,16,28,0.45)", width=1.3),
            )
            hatch_levels = np.linspace(wall_y0 + 0.08, wall_y1 - 0.08, 5)
            for hatch_y in hatch_levels:
                fig.add_shape(
                    type="line",
                    x0=wall_x - 0.045 * scale_x if fixed_on_left else wall_x + 0.010 * scale_x,
                    x1=wall_x - 0.008 * scale_x if fixed_on_left else wall_x + 0.045 * scale_x,
                    y0=hatch_y - 0.045 if fixed_on_left else hatch_y + 0.008,
                    y1=hatch_y + 0.008 if fixed_on_left else hatch_y - 0.045,
                    line=dict(color="rgba(232,240,250,0.62)", width=1.0),
                )
            fig.add_shape(
                type="line",
                x0=wall_x,
                x1=0.0 if fixed_on_left else length,
                y0=beam_top - 0.004,
                y1=beam_top - 0.004,
                line=dict(color="rgba(232,240,250,0.35)", width=1.0),
            )
            fig.add_shape(
                type="line",
                x0=wall_x,
                x1=0.0 if fixed_on_left else length,
                y0=beam_bottom + 0.004,
                y1=beam_bottom + 0.004,
                line=dict(color="rgba(8,16,28,0.35)", width=1.0),
            )
            fig.add_shape(
                type="line",
                x0=sx,
                x1=sx,
                y0=beam_bottom - 0.01,
                y1=beam_top + 0.01,
                line=dict(color=support_line, width=2.0),
            )
            hit_y = beam_y - 0.08
        elif support_type == "pin":
            tip_y = beam_bottom - 0.01
            base_y = beam_bottom - 0.135
            half_w = 0.18 * scale_x
            fig.add_shape(
                type="path",
                path=f"M {sx} {tip_y} L {sx-half_w} {base_y} L {sx+half_w} {base_y} Z",
                line=dict(color=support_line, width=1.8),
                fillcolor=support_fill,
            )
            fig.add_shape(
                type="line",
                x0=sx - 0.22 * scale_x,
                x1=sx + 0.22 * scale_x,
                y0=base_y - 0.02,
                y1=base_y - 0.02,
                line=dict(color=support_line, width=1.8),
            )
            hit_y = base_y + 0.02
        else:
            roller_radius_y = 0.08
            circle_y = beam_bottom - roller_radius_y
            fig.add_trace(
                go.Scatter(
                    x=[sx],
                    y=[circle_y],
                    mode="markers",
                    marker=dict(size=27, color=support_fill, line=dict(color=support_line, width=2)),
                    hoverinfo="skip",
                    showlegend=False,
                )
            
            )
            fig.add_shape(
                type="line",
                x0=sx - 0.20 * scale_x,
                x1=sx + 0.20 * scale_x,
                y0=circle_y - 0.105,
                y1=circle_y - 0.105,
                line=dict(color=support_line, width=1.8),
            )
            hit_y = circle_y + 0.05

        fig.add_trace(
            go.Scatter(
                x=[sx],
                y=[hit_y],
                mode="markers",
                marker=dict(size=34, color="rgba(255,255,255,0.01)"),
                customdata=[["support", support_index]],
                hovertemplate=f"{support_type.title()} support @ {sx:.2f} {length_unit}<extra></extra>",
                showlegend=False,
            )
        )

    point_level = {}
    point_index = 0
    udl_index = 0
    for load in loads:
        if load["type"] == "point":
            x_value = float(load["x"])
            magnitude = abs(float(load["P"]))
            key = round(x_value, 3)
            level = point_level.get(key, 0)
            point_level[key] = level + 1
            label_y = 1.02 + 0.16 * level
            fig.add_annotation(
                x=x_value,
                y=beam_top + 0.01,
                ax=x_value,
                ay=label_y - 0.03,
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                showarrow=True,
                arrowhead=2,
                arrowsize=1.1,
                arrowwidth=2.1,
                arrowcolor=point_color,
                text=f"{magnitude:.2f} {force_unit}",
                font=dict(color=point_color, size=13, family="Lato, sans-serif"),
            )
            fig.add_trace(
                go.Scatter(
                    x=[x_value],
                    y=[label_y],
                    mode="markers",
                    marker=dict(size=20, color="rgba(255,255,255,0.01)"),
                    customdata=[["point", point_index]],
                    hovertemplate=f"Point load {magnitude:.2f} {force_unit} @ {x_value:.2f} {length_unit}<extra></extra>",
                    showlegend=False,
                )
            )
            point_index += 1
        elif load["type"] == "udl":
            start_x = float(load["a"])
            end_x = float(load["b"])
            magnitude = abs(float(load["w"]))
            top_y = 0.70
            label_x = (start_x + end_x) / 2.0
            label_y = top_y + 0.08
            fig.add_shape(
                type="line",
                x0=start_x,
                x1=end_x,
                y0=top_y,
                y1=top_y,
                line=dict(color=udl_color, width=2.8),
            )
            arrow_count = max(4, min(14, int((end_x - start_x) / max(length, 1.0) * 20) + 3))
            arrow_xs = np.linspace(start_x, end_x, arrow_count)
            for arrow_x in arrow_xs:
                fig.add_annotation(
                    x=arrow_x,
                    y=beam_top + 0.01,
                    ax=arrow_x,
                    ay=top_y,
                    xref="x",
                    yref="y",
                    axref="x",
                    ayref="y",
                    showarrow=True,
                    arrowhead=2,
                    arrowsize=1.0,
                    arrowwidth=1.45,
                    arrowcolor=udl_color,
                    text="",
                )
            fig.add_annotation(
                x=label_x,
                y=label_y,
                text=f"{magnitude:.2f} {force_unit}/{length_unit}",
                showarrow=False,
                font=dict(color=udl_color, size=12.5, family="Lato, sans-serif"),
            )
            fig.add_trace(
                go.Scatter(
                    x=list(arrow_xs),
                    y=[top_y] * len(arrow_xs),
                    mode="markers",
                    marker=dict(size=18, color="rgba(255,255,255,0.01)"),
                    customdata=[["udl", udl_index]] * len(arrow_xs),
                    hovertemplate=f"UDL {magnitude:.2f} {force_unit}/{length_unit} from {start_x:.2f} to {end_x:.2f} {length_unit}<extra></extra>",
                    showlegend=False,
                )
            )
            udl_index += 1

    fig.add_shape(
        type="line",
        x0=0.0,
        x1=length,
        y0=axis_y,
        y1=axis_y,
        line=dict(color=axis_color, width=2.6),
    )
    fig.add_annotation(
        x=length + 0.40,
        y=axis_y,
        ax=length,
        ay=axis_y,
        xref="x",
        yref="y",
        axref="x",
        ayref="y",
        showarrow=True,
        arrowhead=2,
        arrowsize=1.1,
        arrowwidth=2.2,
        arrowcolor=axis_color,
        text="",
    )

    tick_pool = sorted({0.0, float(length), round(length / 2.0, 4)})
    for support in supports:
        tick_pool.append(float(support["x"]))
    for load in loads:
        if load["type"] == "point":
            tick_pool.append(float(load["x"]))
        elif load["type"] == "udl":
            tick_pool.extend([float(load["a"]), float(load["b"])])
    tick_pool = sorted({round(value, 4) for value in tick_pool if 0.0 <= value <= float(length)})
    if len(tick_pool) > 7:
        tick_pool = sorted({0.0, round(length / 2.0, 4), float(length)})

    for tick_x in tick_pool:
        fig.add_shape(
            type="line",
            x0=tick_x,
            x1=tick_x,
            y0=axis_y - 0.07,
            y1=axis_y + 0.07,
            line=dict(color=axis_color, width=1.8),
        )
        fig.add_annotation(
            x=tick_x,
            y=axis_y - 0.13,
            text=f"{tick_x:g}",
            showarrow=False,
            font=dict(color=axis_color, size=11.5, family="Lato, sans-serif"),
        )

    fig.add_annotation(
        x=length + 0.56,
        y=axis_y + 0.01,
        text=f"x ({length_unit})",
        showarrow=False,
        font=dict(color=axis_color, size=12.5, family="Lato, sans-serif"),
    )

    fig.update_layout(
        height=610,
        margin=dict(l=14, r=14, t=46, b=12),
        paper_bgcolor=canvas_bg,
        plot_bgcolor=canvas_bg,
        clickmode="event+select",
        dragmode=False,
        hoverlabel=dict(
            bgcolor="#122132",
            bordercolor="#3a5e80",
            font=dict(color="#eef6ff", family="Lato, sans-serif", size=11),
        ),
        title=dict(text="Beam Layout", x=0.01, xanchor="left", font=dict(size=17, color="#f2f7fb", family="Lato, sans-serif")),
        font=dict(color="#eaf1fb", family="Lato, sans-serif"),
    )
    fig.update_xaxes(
        range=[x_min, x_max],
        showgrid=True,
        gridcolor=major_grid,
        gridwidth=1.0,
        zeroline=False,
        showticklabels=False,
        showline=False,
        fixedrange=True,
        dtick=max(length / 10.0, 1.0),
        minor=dict(showgrid=True, gridcolor=minor_grid, gridwidth=0.55, dtick=max(length / 40.0, 0.25)),
    )
    fig.update_yaxes(
        range=[y_min, y_max],
        showgrid=True,
        gridcolor=major_grid,
        gridwidth=1.0,
        zeroline=False,
        showticklabels=False,
        showline=False,
        fixedrange=True,
        dtick=0.36,
        minor=dict(showgrid=True, gridcolor=minor_grid, gridwidth=0.55, dtick=0.12),
    )
    return fig


def render_plotly_beam_editor(length, supports, loads, unit, chart_key):
    fig = build_plotly_beam_figure(length, supports, loads, unit)
    event = st.plotly_chart(
        fig,
        use_container_width=True,
        key=chart_key,
        on_select="rerun",
        selection_mode="points",
        config={"displayModeBar": False},
    )

    selection = None
    if isinstance(event, dict):
        selection = event.get("selection")
    else:
        selection = getattr(event, "selection", None)

    points = []
    if isinstance(selection, dict):
        points = selection.get("points", [])
    elif selection is not None:
        points = getattr(selection, "points", [])

    if points:
        point = points[0]
        customdata = point.get("customdata") if isinstance(point, dict) else getattr(point, "customdata", None)
        if customdata:
            kind = customdata[0]
            index = None if int(customdata[1]) < 0 else int(customdata[1])
            current = st.session_state.get("focused_element", {})
            if current.get("kind") != kind or current.get("index") != index or st.session_state.get("editor_panel") == "menu":
                activate_editor_from_element(kind, index)
                st.rerun()


def color_with_alpha(color, alpha):
    if isinstance(color, str) and color.startswith("#") and len(color) == 7:
        r = int(color[1:3], 16)
        g = int(color[3:5], 16)
        b = int(color[5:7], 16)
        return f"rgba({r}, {g}, {b}, {alpha})"
    if isinstance(color, str) and color.startswith("rgb("):
        return color.replace("rgb(", "rgba(").replace(")", f", {alpha})")
    return color


def plotly_chart_style(fig, title, x_title, y_title, theme, height):
    fig.update_layout(
        height=height,
        margin=dict(l=18, r=18, t=54, b=16),
        paper_bgcolor=theme["plot_bg"],
        plot_bgcolor=theme["plot_bg"],
        title=dict(text=title, x=0.01, xanchor="left", font=dict(size=18, color=theme["text"], family="Lato, sans-serif")),
        font=dict(color=theme["text"], family="Lato, sans-serif"),
        hoverlabel=dict(
            bgcolor=theme["surface_2"],
            bordercolor=theme["border"],
            font=dict(color=theme["text"], family="Lato, sans-serif", size=11),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    fig.update_xaxes(
        title=x_title,
        showgrid=True,
        gridcolor=color_with_alpha(theme["plot_grid"], 0.55),
        gridwidth=1.0,
        zeroline=False,
        showline=True,
        linecolor=theme["plot_edge"],
        mirror=False,
        ticks="outside",
        tickcolor=theme["plot_edge"],
    )
    fig.update_yaxes(
        title=y_title,
        showgrid=True,
        gridcolor=color_with_alpha(theme["plot_grid"], 0.55),
        gridwidth=1.0,
        zeroline=True,
        zerolinecolor=color_with_alpha(theme["plot_edge"], 0.8),
        zerolinewidth=1.2,
        showline=True,
        linecolor=theme["plot_edge"],
        mirror=False,
        ticks="outside",
        tickcolor=theme["plot_edge"],
    )
    return fig


def show_plotly_figure(fig, key):
    st.plotly_chart(
        fig,
        use_container_width=True,
        key=key,
        config={
            "displaylogo": False,
            "responsive": True,
            "toImageButtonOptions": {"format": "svg", "filename": key, "scale": 2},
        },
    )


def build_plotly_sfd_figure(length, x_vals, v_vals, unit, theme):
    x = np.asarray(x_vals, dtype=float)
    v = np.asarray(v_vals, dtype=float)
    positive = np.maximum(v, 0.0)
    negative = np.minimum(v, 0.0)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=positive,
            mode="lines",
            line=dict(color=color_with_alpha(theme["pos"], 0.0), width=0),
            fill="tozeroy",
            fillcolor=color_with_alpha(theme["pos"], 0.22),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=negative,
            mode="lines",
            line=dict(color=color_with_alpha(theme["neg"], 0.0), width=0),
            fill="tozeroy",
            fillcolor=color_with_alpha(theme["neg"], 0.24),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=v,
            mode="lines",
            line=dict(color=theme["accent"], width=4, shape="linear"),
            name="Shear",
            hovertemplate=f"x=%{{x:.3f}} {UNIT_SYSTEMS[unit]['length']}<br>V=%{{y:.3f}} {UNIT_SYSTEMS[unit]['force']}<extra></extra>",
        )
    )
    fig.update_xaxes(range=[0, float(length)])
    plotly_chart_style(
        fig,
        "Shear force diagram",
        f"Position ({UNIT_SYSTEMS[unit]['length']})",
        f"Shear ({UNIT_SYSTEMS[unit]['force']})",
        theme,
        height=520,
    )
    return fig


def build_plotly_design_figure(length, x_vals, v_vals, d_len, phi_vc, unit, theme):
    x = np.asarray(x_vals, dtype=float)
    v = np.asarray(v_vals, dtype=float)
    x1 = max(0.0, min(length, d_len))
    x2 = first_crossing(x, v, phi_vc, x_start=x1)
    x3 = first_crossing(x, v, phi_vc / 2.0, x_start=x1)
    y_at = lambda xv: float(np.interp(xv, x, v))
    vu1 = abs(y_at(x1))
    vu2 = phi_vc
    vu3 = phi_vc / 2.0

    fig = build_plotly_sfd_figure(length, x, v, unit, theme)
    fig.update_layout(title=dict(text="Critical shear sections", x=0.01, xanchor="left", font=dict(size=18, color=theme["text"], family="Lato, sans-serif")))

    annotation_specs = [
        ("d", x1, y_at(x1), vu1, theme["bad"]),
        ("x2", x2, None if x2 is None else y_at(x2), vu2, theme["good"]),
        ("x3", x3, None if x3 is None else y_at(x3), vu3, theme["warn"]),
    ]
    for label, x_value, y_value, vu_value, color in annotation_specs:
        if x_value is None or y_value is None:
            continue
        fig.add_vline(x=float(x_value), line_width=2, line_dash="dash", line_color=color, opacity=0.9)
        fig.add_trace(
            go.Scatter(
                x=[x_value],
                y=[y_value],
                mode="markers",
                marker=dict(size=10, color=theme["plot_bg"], line=dict(color=color, width=2.5)),
                showlegend=False,
                hovertemplate=f"{label}: x=%{{x:.3f}} {UNIT_SYSTEMS[unit]['length']}<br>V=%{{y:.3f}} {UNIT_SYSTEMS[unit]['force']}<extra></extra>",
            )
        )
        fig.add_annotation(
            x=x_value,
            y=y_value,
            text=f"{label}: {vu_value:.2f}",
            showarrow=True,
            arrowhead=2,
            arrowsize=1.0,
            arrowwidth=1.8,
            arrowcolor=color,
            ax=55 if x_value < 0.68 * length else -70,
            ay=-50 if y_value >= 0 else 50,
            bgcolor=color_with_alpha(theme["plot_bg"], 0.85),
            bordercolor=color,
            borderwidth=1.2,
            font=dict(color=color, size=11, family="Lato, sans-serif"),
        )

    return fig, x1, x2, x3, vu1, vu2, vu3


def build_plotly_stirrups_figure(length, unit, x1, x2, x3, s_req, smax, theme):
    fig = go.Figure()
    x2e = length if x2 is None else x2
    x3e = length if x3 is None else x3
    beam_y0 = 0.22
    beam_y1 = 0.68
    axis_color = theme["text"]

    fig.add_shape(
        type="rect",
        x0=0.0,
        x1=length,
        y0=beam_y0,
        y1=beam_y1,
        line=dict(color=theme["accent_2"], width=2.2),
        fillcolor=theme["beam"],
        layer="below",
    )

    def add_zone(start, end, spacing, color, name):
        step = spacing_to_length(unit, spacing)
        if step <= 1e-9 or end <= start + 1e-9:
            return
        locs = []
        loc = start + 0.2 * step
        while loc < end - 1e-9:
            locs.append(float(loc))
            fig.add_shape(
                type="line",
                x0=loc,
                x1=loc,
                y0=beam_y0 + 0.05,
                y1=beam_y1 - 0.05,
                line=dict(color=color, width=3.0),
            )
            loc += step
        if locs:
            fig.add_trace(
                go.Scatter(
                    x=locs,
                    y=[beam_y1 + 0.06] * len(locs),
                    mode="markers",
                    marker=dict(size=10, color=color),
                    name=name,
                    hovertemplate=f"{name}<br>x=%{{x:.3f}} {UNIT_SYSTEMS[unit]['length']}<extra></extra>",
                )
            )

    add_zone(0.0, x2e, s_req, theme["bad"], f"s = {s_req:.1f} {UNIT_SYSTEMS[unit]['spacing']}")
    if x3e > x2e + 1e-9:
        add_zone(x2e, x3e, smax, theme["good"], f"s = {smax:.1f} {UNIT_SYSTEMS[unit]['spacing']}")

    for x_value, label, color in [(x1, "d", theme["bad"]), (x2, "x2", theme["good"]), (x3, "x3", theme["warn"])]:
        if x_value is None:
            continue
        fig.add_vline(x=float(x_value), line_width=2, line_dash="dash", line_color=color, opacity=0.9)
        fig.add_annotation(
            x=x_value,
            y=1.02,
            text=label,
            showarrow=False,
            font=dict(color=color, size=12, family="Lato, sans-serif"),
        )

    fig.update_xaxes(range=[-0.04 * length, 1.04 * length])
    fig.update_yaxes(range=[-0.05, 1.08], showticklabels=False)
    plotly_chart_style(
        fig,
        "Stirrup layout recommendation",
        f"Position ({UNIT_SYSTEMS[unit]['length']})",
        "",
        theme,
        height=360,
    )
    fig.update_yaxes(showgrid=False, zeroline=False, title="")
    fig.update_layout(showlegend=False)
    return fig

def fig_sfd(length, x_vals, v_vals, unit, theme):
    fig, ax = fig_base(theme, 3.2)
    v = np.asarray(v_vals, dtype=float)
    ax.set_title("Shear force diagram", loc="left", fontsize=11, fontweight="bold")
    ax.plot(x_vals, v, color=theme["accent"], lw=2.6)
    ax.axhline(0.0, color=theme["plot_edge"], lw=1.0, linestyle="--")
    if np.any(v > 0):
        ax.fill_between(x_vals, v, 0.0, where=v >= 0, color=theme["pos"], alpha=0.22)
    if np.any(v < 0):
        ax.fill_between(x_vals, v, 0.0, where=v <= 0, color=theme["neg"], alpha=0.25)
    ax.set_xlim(0, length)
    ax.set_xlabel(f"Position ({UNIT_SYSTEMS[unit]['length']})")
    ax.set_ylabel(f"Shear ({UNIT_SYSTEMS[unit]['force']})")
    return fig


def fig_design(length, x_vals, v_vals, d_len, phi_vc, unit, theme):
    fig, ax = plt.subplots(figsize=(10.0, 4.2))
    x = np.asarray(x_vals, dtype=float)
    v = np.asarray(v_vals, dtype=float)
    fig.patch.set_facecolor(theme["plot_bg"])
    ax.set_facecolor(theme["plot_bg"])
    ax.set_title("Shear design diagram", loc="left", fontsize=12, fontweight="bold", color=theme["text"])
    ax.plot(x, v, color=theme["text"], lw=1.55)
    ax.axhline(0.0, color=theme["plot_edge"], lw=0.9)
    ax.set_xlim(0, length)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.grid(True, color=theme["plot_grid"], linewidth=0.7, alpha=0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(theme["plot_edge"])
    ax.spines["bottom"].set_color(theme["plot_edge"])
    ax.tick_params(colors=theme["text"])
    x1 = max(0.0, min(length, d_len))
    x2 = first_crossing(x, v, phi_vc, x_start=x1)
    x3 = first_crossing(x, v, phi_vc / 2.0, x_start=(x2 if x2 is not None else x1))
    y_at = lambda xv: float(np.interp(xv, x, v))
    vu1 = abs(y_at(x1))
    vu2 = phi_vc
    vu3 = phi_vc / 2.0

    mark_blue = theme["accent"]
    circle_red = theme["bad"]
    guide_gray = theme["border"]
    label_fontsize = 11
    placed_bboxes = []

    def place_label(x_value, y_value, text, dx, dy):
        candidates = [(dx, dy), (dx, dy * 1.2), (dx * 1.2, dy), (dx * 1.3, dy * 1.15)]
        for trial_dx, trial_dy in candidates:
            ann = ax.annotate(
                text,
                xy=(x_value, y_value),
                xytext=(x_value + trial_dx, y_value + trial_dy),
                fontsize=label_fontsize,
                color=theme["text"],
                arrowprops=dict(arrowstyle="->", lw=1.4, color=theme["text"]),
            )
            fig.canvas.draw()
            bbox = ann.get_window_extent()
            if all(not bbox.overlaps(prev) for prev in placed_bboxes):
                placed_bboxes.append(bbox)
                return
            ann.remove()

        ann = ax.annotate(
            text,
            xy=(x_value, y_value),
            xytext=(x_value + dx, y_value + dy),
            fontsize=label_fontsize,
            color=theme["text"],
            arrowprops=dict(arrowstyle="->", lw=1.4, color=theme["text"]),
        )
        fig.canvas.draw()
        placed_bboxes.append(ann.get_window_extent())

    value_span = max(1.0, float(np.max(np.abs(v))))

    def draw_mark(x_value, value_text):
        if x_value is None:
            return
        y_value = y_at(x_value)
        ax.vlines(x_value, 0.0, y_value, color=mark_blue, lw=2.3)
        ax.plot(
            [x_value],
            [y_value],
            marker="o",
            ms=7.5,
            markerfacecolor="white",
            markeredgecolor=circle_red,
            markeredgewidth=1.6,
            zorder=6,
        )

        dx = 0.08 * length if x_value < 0.65 * length else -0.22 * length
        dy = 0.16 * value_span if y_value >= 0 else -0.16 * value_span
        place_label(x_value, y_value, value_text, dx, dy)

    draw_mark(x1, rf"$V_u$ = {vu1:.2f}")
    if x2 is not None:
        draw_mark(x2, rf"$V_{{u,2}} = \phi V_c = {vu2:.2f}$")
    if x3 is not None and (x2 is None or abs(x3 - x2) > 0.05 * length):
        draw_mark(x3, rf"$V_{{u,3}} = \frac{{\phi V_c}}{{2}} = {vu3:.2f}$")

    ymin, ymax = ax.get_ylim()
    yr = max(ymax - ymin, 1.0)
    ax.set_ylim(ymin - 0.48 * yr, ymax + 0.18 * yr)
    ymin, ymax = ax.get_ylim()
    yr = ymax - ymin
    y_dim1 = ymin + 0.45 * yr
    y_dim2 = ymin + 0.30 * yr
    y_dim3 = ymin + 0.15 * yr

    if unit == "Imperial":
        d_text = f'd = {d_len * 12.0:.0f}" = {x1:.2f}\''
        x2_text = None if x2 is None else rf"$x_2$ = {x2:.2f}'"
        x3_text = None if x3 is None else rf"$x_3$ = {x3:.2f}'"
    else:
        d_text = f"d = {x1:.2f} m"
        x2_text = None if x2 is None else rf"$x_2$ = {x2:.2f} m"
        x3_text = None if x3 is None else rf"$x_3$ = {x3:.2f} m"

    def draw_dim(xa, xb, y_value, text):
        ax.annotate(
            "",
            xy=(xa, y_value),
            xytext=(xb, y_value),
            arrowprops=dict(arrowstyle="<->", lw=1.6, color=theme["text"], shrinkA=0, shrinkB=0),
        )
        ax.text(
            (xa + xb) / 2.0,
            y_value - 0.03 * yr,
            text,
            ha="center",
            va="top",
            fontsize=10.5,
            color=theme["text"],
        )

    draw_dim(0.0, x1, y_dim1, d_text)
    if x2 is not None:
        draw_dim(0.0, x2, y_dim2, x2_text)
        ax.vlines(x2, y_dim2, ymax, color=guide_gray, lw=1.2, linestyle=(0, (4, 4)), alpha=0.9, zorder=0)
    if x3 is not None:
        draw_dim(0.0, x3, y_dim3, x3_text)
        ax.vlines(x3, y_dim3, ymax, color=guide_gray, lw=1.2, linestyle=(0, (4, 4)), alpha=0.9, zorder=0)
    ax.vlines(x1, y_dim1, ymax, color=guide_gray, lw=1.2, linestyle=(0, (4, 4)), alpha=0.9, zorder=0)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.90, bottom=0.16)

    return fig, x1, x2, x3, vu1, vu2, vu3


def fig_stirrups(length, unit, x1, x2, x3, s_req, smax, theme):
    fig, ax = fig_base(theme, 2.9)
    ax.set_title("Stirrup layout recommendation", loc="left", fontsize=11, fontweight="bold")
    ax.grid(False)
    ax.set_xlim(-0.06 * length, length * 1.06)
    ax.set_ylim(-0.18, 1.15)
    ax.set_yticks([])
    ax.set_xlabel(f"Position ({UNIT_SYSTEMS[unit]['length']})")
    ax.add_patch(patches.FancyBboxPatch((0, 0.2), length, 0.48, boxstyle="round,pad=0.01", linewidth=1.5, edgecolor=theme["accent_2"], facecolor=theme["beam"]))
    x2e, x3e = (length if x2 is None else x2), (length if x3 is None else x3)

    def draw_zone(start, end, spacing, color):
        step = spacing_to_length(unit, spacing)
        if step <= 1e-9:
            return
        loc = start + 0.2 * step
        while loc < end - 1e-9:
            ax.vlines(loc, 0.25, 0.63, color=color, lw=2.4)
            loc += step

    draw_zone(0.0, x2e, s_req, theme["bad"])
    if x3e > x2e + 1e-9:
        draw_zone(x2e, x3e, smax, theme["good"])
    for xv, label, color in [(x1, "d", theme["bad"]), (x2, r"x$_2$", theme["good"]), (x3, r"x$_3$", theme["warn"])]:
        if xv is not None:
            ax.vlines(xv, 0.02, 1.0, color=color, lw=1.3, linestyle=(0, (4, 4)), alpha=0.8)
            ax.text(xv, 1.03, label, ha="center", va="bottom", color=color, fontsize=9, fontweight="bold")
    return fig


def fig_report_summary(data, vmax, phi_vc, dcr, vs_req, s_req, reactions, x1, x2, x3, vu1, vu2, vu3, theme):
    fig, ax = plt.subplots(figsize=(8.27, 11.69))
    fig.patch.set_facecolor(theme["plot_bg"])
    ax.set_facecolor(theme["plot_bg"])
    ax.axis("off")

    force_unit = data["cfg"]["force"]
    length_unit = data["cfg"]["length"]
    spacing_unit = data["cfg"]["spacing"]
    lines = [
        ("Beam", f"L = {data['L']:.3f} {length_unit}"),
        ("Material", f"f'c = {data['fc']:.2f}, fy = {data['fy']:.2f}, phi = {data['phi']:.2f}"),
        ("Section", f"bw = {data['bw']:.2f}, d = {data['d']:.2f}, Av = {data['Av']:.2f}"),
        ("Peak shear", f"{vmax:.2f} {force_unit}"),
        ("phiVc", f"{phi_vc:.2f} {force_unit}"),
        ("Demand / capacity", f"{dcr:.3f}"),
        ("Vs required", f"{vs_req:.2f} {force_unit}"),
        ("Recommended spacing", f"{s_req:.1f} {spacing_unit}"),
        ("Critical at d", f"x = {x1:.3f} {length_unit}, Vu = {vu1:.2f} {force_unit}"),
        ("Critical at x2", "Not reached" if x2 is None else f"x = {x2:.3f} {length_unit}, Vu = {vu2:.2f} {force_unit}"),
        ("Critical at x3", "Not reached" if x3 is None else f"x = {x3:.3f} {length_unit}, Vu = {vu3:.2f} {force_unit}"),
    ]
    reaction_lines = [
        f"{reaction['type'].title()} at x = {reaction['x']:.3f} {length_unit}: {reaction['vertical']:.2f} {force_unit}"
        for reaction in reactions
    ] or ["No reactions available."]

    ax.text(0.06, 0.95, "RC Beam Shear Design Report", fontsize=20, fontweight="bold", color=theme["text"], ha="left", va="top")
    ax.text(0.06, 0.915, "Print-friendly PDF export generated from Matplotlib figures.", fontsize=10.5, color=theme["muted"], ha="left", va="top")
    ax.plot([0.06, 0.94], [0.89, 0.89], color=theme["border"], linewidth=1.2, transform=ax.transAxes)

    y = 0.85
    for label, value in lines:
        ax.text(0.07, y, label, fontsize=11, fontweight="bold", color=theme["accent_2"], ha="left", va="top")
        ax.text(0.31, y, value, fontsize=11, color=theme["text"], ha="left", va="top")
        y -= 0.055

    y -= 0.02
    ax.text(0.07, y, "Support reactions", fontsize=12, fontweight="bold", color=theme["accent_2"], ha="left", va="top")
    y -= 0.045
    for line in reaction_lines:
        ax.text(0.09, y, line, fontsize=10.5, color=theme["text"], ha="left", va="top")
        y -= 0.04

    return fig


def build_pdf_report(data, x_vals, v_vals, reactions, phi_vc, dcr, vs_req, s_req):
    export_theme = THEMES["Light"]
    d_len = d_to_length(data["unit"], data["d"])
    fig_design_page, x1, x2, x3, vu1, vu2, vu3 = fig_design(data["L"], x_vals, v_vals, d_len, phi_vc, data["unit"], export_theme)
    figures = [
        fig_report_summary(
            data,
            float(np.max(np.abs(v_vals))) if len(v_vals) else 0.0,
            phi_vc,
            dcr,
            vs_req,
            s_req,
            reactions,
            x1,
            x2,
            x3,
            vu1,
            vu2,
            vu3,
            export_theme,
        ),
        fig_beam(data["L"], data["supports"], data["loads"], data["unit"], export_theme),
        fig_sfd(data["L"], x_vals, v_vals, data["unit"], export_theme),
        fig_design_page,
        fig_stirrups(data["L"], data["unit"], x1, x2, x3, s_req, data["smax"], export_theme),
    ]

    buffer = BytesIO()
    with PdfPages(buffer) as pdf:
        metadata = pdf.infodict()
        metadata["Title"] = "RC Beam Shear Design Report"
        metadata["Creator"] = "RC Beam Shear Design"
        for fig in figures:
            pdf.savefig(fig)

    for fig in figures:
        plt.close(fig)

    buffer.seek(0)
    return buffer.getvalue()


def show_figure(fig):
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def show_svg_figure(fig, theme, file_stem="figure"):
    svg_buffer = BytesIO()
    fig.savefig(svg_buffer, format="svg", bbox_inches="tight")
    svg_bytes = svg_buffer.getvalue()
    svg = svg_bytes.decode("utf-8")
    svg_index = svg.find("<svg")
    if svg_index >= 0:
        svg = svg[svg_index:]
    if "<svg" in svg:
        svg = svg.replace(
            "<svg",
            '<svg style="width:100%; height:auto; display:block; margin:0;" preserveAspectRatio="xMidYMid meet"',
            1,
        )
    png_buffer = BytesIO()
    fig.savefig(png_buffer, format="png", dpi=300, bbox_inches="tight")
    controls_left, controls_right, controls_spacer = st.columns([1, 1, 3], gap="small")
    with controls_left:
        st.download_button(
            "Download SVG",
            data=svg_bytes,
            file_name=f"{file_stem}.svg",
            mime="image/svg+xml",
            use_container_width=True,
        )
    with controls_right:
        st.download_button(
            "Download PNG",
            data=png_buffer.getvalue(),
            file_name=f"{file_stem}.png",
            mime="image/png",
            use_container_width=True,
        )
    st.markdown(
        f'<div style="width:100%; background:{theme["plot_bg"]}; border:1px solid {theme["border"]}; border-radius:18px; padding:0.15rem; box-shadow:0 12px 28px rgba(0,0,0,0.12); line-height:0;">{svg}</div>',
        unsafe_allow_html=True,
    )
    plt.close(fig)


def sidebar_heading(text):
    st.markdown(f'<div class="sky-section-label">{text}</div>', unsafe_allow_html=True)


def build_css(theme):
    is_dark = theme.get("mode") == "dark"
    block_top = "3.6rem" if is_dark else "1.75rem"
    header_bg = "rgba(7, 13, 21, 0.58)" if is_dark else "rgba(255, 255, 255, 0.55)"
    header_border = "rgba(148, 188, 229, 0.14)" if is_dark else "rgba(15, 61, 115, 0.08)"
    sidebar_panel = "rgba(16, 32, 51, 0.92)" if is_dark else theme["surface"]
    sidebar_summary = "linear-gradient(180deg, rgba(255,255,255,0.06), rgba(255,255,255,0.025))" if is_dark else theme["surface_2"]
    sidebar_input_bg = "#fbfcfe" if is_dark else "#ffffff"
    sidebar_shadow = "0 14px 28px rgba(0, 0, 0, 0.18)" if is_dark else "0 10px 24px rgba(15, 61, 115, 0.08)"
    sidebar_text_dark = "#eef4fb" if is_dark else theme["text"]
    return f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Lato:wght@400;700;900&display=swap');
    html, body, .stApp, [data-testid="stAppViewContainer"] {{ background: {theme["page"]} !important; color: {theme["text"]} !important; }}
    [data-testid="stSidebar"], [data-testid="stSidebar"] > div {{ background: {theme["sidebar"]} !important; color: {sidebar_text_dark} !important; }}
    [data-testid="stHeader"] {{
        background: {header_bg} !important;
        backdrop-filter: blur(12px) !important;
        border-bottom: 1px solid {header_border} !important;
    }}
    .block-container {{ max-width: 1320px !important; padding-top: {block_top} !important; padding-bottom: 2.6rem !important; }}
    html, body, .stApp, button, input, select, textarea, label, p, li, td, th,
    h1, h2, h3, h4, h5, h6,
    [data-testid="stMarkdownContainer"],
    [data-testid="stText"],
    [data-testid="stMetricValue"],
    [data-testid="stMetricLabel"],
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] input,
    [data-testid="stSidebar"] select,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stText"] {{
        font-family:'Lato', 'Segoe UI', sans-serif !important;
    }}
    .material-icons,
    [class*="material-icon"],
    [data-testid="stExpanderToggleIcon"],
    [data-baseweb="icon"],
    button svg, summary svg,
    [data-testid="stHeader"] svg,
    [data-testid="stSidebar"] svg,
    [role="tab"] svg {{
        font-family: 'Material Icons', 'Material Icons Outlined' !important;
    }}
    .card {{ background: {theme["surface"]}; border: 1px solid {theme["border"]}; border-radius: 20px; padding: 1.15rem 1.25rem; box-shadow: 0 14px 35px rgba(0,0,0,0.08); margin-bottom: 1rem; }}
    .hero {{ background: linear-gradient(135deg, {theme["surface"]}, {theme["surface_2"]}); }}
    .badge {{ display:inline-block; padding:0.28rem 0.75rem; border-radius:999px; background:{theme["surface_2"]}; color:{theme["accent"]}; font-weight:700; font-size:0.72rem; margin-bottom:0.7rem; }}
    .title {{ font-size:2rem; font-weight:800; line-height:1.1; margin-bottom:0.35rem; }}
    .muted {{ color:{theme["muted"]}; line-height:1.6; }}
    .page-hero {{ padding-top: 0.55rem; margin-bottom: 1.35rem; }}
    .page-title {{ font-size:2.35rem; font-weight:900; line-height:1.05; margin:0 0 0.55rem 0; color:{theme["text"]}; letter-spacing:-0.02em; }}
    .page-subtitle {{ color:{theme["muted"]}; font-size:1rem; line-height:1.75; margin:0; max-width:900px; }}
    .pill {{ display:inline-block; padding:0.35rem 0.8rem; border-radius:999px; font-weight:700; font-size:0.78rem; }}
    .ok {{ background:rgba(19,121,91,0.12); color:{theme["good"]}; }}
    .review {{ background:rgba(194,105,29,0.14); color:{theme["warn"]}; }}
    [data-testid="stMetric"] {{
        background: linear-gradient(180deg, rgba(255,255,255,0.05), rgba(255,255,255,0.02)) !important;
        border: 1px solid rgba(125, 173, 226, 0.26) !important;
        border-radius: 18px !important;
        padding: 1.15rem 1.15rem 1rem 1.15rem !important;
        box-shadow: 0 18px 30px rgba(6, 14, 24, 0.26) !important;
        overflow: hidden !important;
        position: relative !important;
    }}
    [data-testid="stMetric"]::before {{
        content:"";
        position:absolute;
        inset:0 auto auto 0;
        width:100%;
        height:4px;
        background: linear-gradient(90deg, #5ea8ff 0%, #8fc1ff 45%, rgba(143,193,255,0.15) 100%);
    }}
    [data-testid="stMetric"]::after {{
        content:"";
        position:absolute;
        top:14px;
        right:14px;
        width:40px;
        height:40px;
        border-radius:999px;
        background: radial-gradient(circle, rgba(94,168,255,0.24) 0%, rgba(94,168,255,0.08) 55%, rgba(94,168,255,0.00) 72%);
        pointer-events:none;
    }}
    [data-testid="stMetricLabel"] {{
        color:#d6e6f7 !important;
        font-size:0.82rem !important;
        font-weight:700 !important;
        letter-spacing:0 !important;
        margin-bottom:0.55rem !important;
    }}
    [data-testid="stMetricValue"] {{
        color:#ffffff !important;
        font-size:2.05rem !important;
        font-weight:900 !important;
        line-height:1.05 !important;
    }}
    [data-testid="stMetricDelta"] {{
        color:#9ec8ff !important;
        font-size:0.82rem !important;
        font-weight:700 !important;
    }}
    .stButton > button {{ width:100%; border-radius:14px; border:1px solid {theme["accent"]}; background:linear-gradient(135deg, {theme["accent"]}, {theme["accent_2"]}); color:white; font-weight:800; }}
    .stTabs [data-baseweb="tab"] {{ font-weight:700; }}
    .stExpander {{ border:1px solid {theme["border"]} !important; border-radius:16px !important; background:{theme["surface"]} !important; }}
    div[data-baseweb="input"] > div, div[data-baseweb="select"] > div {{ border-radius:12px !important; border:1px solid {theme["border"]} !important; }}
    [data-testid="stSidebar"] .stExpander {{
        background: transparent !important;
        border: 1px solid rgba(255,255,255,0.10) !important;
        border-radius: 8px !important;
        box-shadow: none !important;
        overflow: hidden !important;
        margin-bottom: 0.9rem !important;
    }}
    [data-testid="stSidebar"] .stExpander summary {{
        background: rgba(255,255,255,0.02) !important;
        padding: 0.18rem 0.1rem !important;
        border-bottom: 1px solid rgba(255,255,255,0.08) !important;
    }}
    [data-testid="stSidebar"] .stExpander details > div {{
        background: transparent !important;
    }}
    [data-testid="stSidebar"] .stExpander summary p {{
        color: #ffffff !important;
        font-weight: 700 !important;
        font-size: 1.02rem !important;
    }}
    [data-testid="stSidebar"] div[data-baseweb="input"] > div,
    [data-testid="stSidebar"] div[data-baseweb="select"] > div {{
        background: {sidebar_input_bg} !important;
        border: 1px solid rgba(0,0,0,0.06) !important;
        border-radius: 4px !important;
        box-shadow: none !important;
    }}
    [data-testid="stSidebar"] div[data-baseweb="select"] span,
    [data-testid="stSidebar"] div[data-baseweb="select"] div,
    [data-testid="stSidebar"] div[data-baseweb="select"] input {{
        color: #182332 !important;
        -webkit-text-fill-color: #182332 !important;
        font-weight: 700 !important;
    }}
    [data-testid="stSidebar"] div[data-baseweb="select"] svg {{
        fill: #5f6f82 !important;
        color: #5f6f82 !important;
        opacity: 1 !important;
    }}
    [data-testid="stSidebar"] div[data-baseweb="input"] > div:focus-within,
    [data-testid="stSidebar"] div[data-baseweb="select"] > div:focus-within {{
        border-color: rgba(49, 152, 245, 0.9) !important;
        box-shadow: 0 0 0 1px rgba(49, 152, 245, 0.20) !important;
    }}
    [data-testid="stSidebar"] button[data-testid="stNumberInputStepUp"],
    [data-testid="stSidebar"] button[data-testid="stNumberInputStepDown"] {{
        background: rgba(255,255,255,0.14) !important;
        border-left: 1px solid rgba(255,255,255,0.10) !important;
        color: #dbe8f5 !important;
    }}
    [data-testid="stSidebar"] button[data-testid="stNumberInputStepUp"]:hover,
    [data-testid="stSidebar"] button[data-testid="stNumberInputStepDown"]:hover {{
        background: rgba(255,255,255,0.20) !important;
        color: #ffffff !important;
    }}
    [data-testid="stSidebar"] label {{
        color: #ffffff !important;
        font-size: 0.92rem !important;
        font-weight: 800 !important;
        margin-bottom: 0.28rem !important;
    }}
    [data-testid="stSidebar"] input {{
        color: #182332 !important;
        font-weight: 700 !important;
    }}
    [data-testid="stSidebar"] [data-baseweb="select"] input {{
        color: #182332 !important;
        font-weight: 700 !important;
    }}
    .sky-section-label {{
        color:#ffffff;
        font-size:1.02rem;
        font-weight:800;
        margin:0.65rem 0 0.45rem 0;
    }}
    [data-testid="stSidebar"] .stButton > button[kind="secondary"] {{
        width:100% !important;
        min-width:100% !important;
        height:37px !important;
        border-radius:4px !important;
        padding:0.35rem 0.9rem !important;
        border:1px solid rgba(177, 195, 216, 0.55) !important;
        background:rgba(255,255,255,0.02) !important;
        box-shadow:none !important;
        color:#ffffff !important;
        font-size:0.94rem !important;
        font-weight:600 !important;
        letter-spacing:0 !important;
        text-transform:none !important;
    }}
    [data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {{
        background:rgba(255,255,255,0.06) !important;
        border-color:rgba(177, 195, 216, 0.75) !important;
        transform:none !important;
    }}
    [data-testid="stSidebar"] .stButton > button[kind="primary"] {{
        width:auto !important;
        min-width:88px !important;
        height:32px !important;
        border-radius:4px !important;
        padding:0.2rem 0.9rem !important;
        border:none !important;
        background:#2c91e6 !important;
        box-shadow:none !important;
        font-size:0.94rem !important;
        font-weight:800 !important;
        letter-spacing:0 !important;
        text-transform:none !important;
    }}
    [data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {{
        background:#257fc9 !important;
        transform:none !important;
    }}
    .sky-nav-title {{
        color:#8ea2b9;
        text-align:center;
        font-size:0.9rem;
        margin:0.35rem 0 0.55rem 0;
        position:relative;
    }}
    .sky-nav-title:before,
    .sky-nav-title:after {{
        content:"";
        position:absolute;
        top:50%;
        width:34%;
        height:1px;
        background:rgba(177, 195, 216, 0.38);
    }}
    .sky-nav-title:before {{ left:0; }}
    .sky-nav-title:after {{ right:0; }}
    </style>
    """


def sidebar():
    theme = THEMES["Dark"]
    apply_plot_style(theme)
    st.markdown(build_css(theme), unsafe_allow_html=True)

    if "analysis_requested" not in st.session_state:
        st.session_state["analysis_requested"] = False
    if "model_started" not in st.session_state:
        st.session_state["model_started"] = False
    if "editor_panel" not in st.session_state:
        st.session_state["editor_panel"] = "menu"
    if "unit_system_select" not in st.session_state:
        st.session_state["unit_system_select"] = "Imperial"
    if "model_unit" not in st.session_state:
        st.session_state["model_unit"] = st.session_state["unit_system_select"]
    if "focused_element" not in st.session_state:
        st.session_state["focused_element"] = {"kind": "beam", "index": None}
    seed_default_model_state(st.session_state["unit_system_select"], overwrite=False)

    with st.sidebar:
        editor_panel = st.session_state["editor_panel"]
        model_started = st.session_state["model_started"]
        sidebar_heading("Unit system")
        st.selectbox(
            "Unit system",
            ["Imperial", "SI"],
            format_func=lambda key: UNIT_SYSTEMS[key]["label"],
            key="unit_system_select",
            label_visibility="collapsed",
        )
        if st.session_state["unit_system_select"] != st.session_state.get("model_unit"):
            seed_default_model_state(st.session_state["unit_system_select"], overwrite=True)
        unit = st.session_state["unit_system_select"]
        cfg = UNIT_SYSTEMS[unit]
        d = cfg["defaults"]
        st.markdown("<div style='height:0.3rem;'></div>", unsafe_allow_html=True)

        if not model_started:
            st.markdown('<div class="sky-nav-title">Model</div>', unsafe_allow_html=True)
            st.markdown('<div class="muted" style="font-size:0.95rem; line-height:1.7; margin:0.35rem 0 0.8rem 0;">Press <strong>Start</strong> on the main page to load the default beam model and unlock the editing tools.</div>', unsafe_allow_html=True)
        elif editor_panel == "menu":
            st.markdown('<div class="sky-nav-title">Model</div>', unsafe_allow_html=True)
            if st.button("Beam", key="nav_beam", use_container_width=True, type="secondary"):
                st.session_state["editor_panel"] = "beam"
                st.rerun()
            if st.button("Supports", key="nav_supports", use_container_width=True, type="secondary"):
                st.session_state["editor_panel"] = "supports"
                st.rerun()
            if st.button("Section", key="nav_section", use_container_width=True, type="secondary"):
                st.session_state["editor_panel"] = "section"
                st.rerun()
            if st.button("Hinges", key="nav_hinges", use_container_width=True, type="secondary"):
                st.session_state["editor_panel"] = "hinges"
                st.rerun()

            st.markdown('<div class="sky-nav-title">Loads</div>', unsafe_allow_html=True)
            if st.button("Point Loads", key="nav_points", use_container_width=True, type="secondary"):
                st.session_state["editor_panel"] = "point_loads"
                st.rerun()
            if st.button("Moments", key="nav_moments", use_container_width=True, type="secondary"):
                st.session_state["editor_panel"] = "moments"
                st.rerun()
            if st.button("Distributed Loads", key="nav_udl", use_container_width=True, type="secondary"):
                st.session_state["editor_panel"] = "distributed_loads"
                st.rerun()
            if st.button("Load Combinations", key="nav_combos", use_container_width=True, type="secondary"):
                st.session_state["editor_panel"] = "load_combinations"
                st.rerun()

        else:
            if st.button("←  Back", key="nav_back", use_container_width=False, type="secondary"):
                st.session_state["editor_panel"] = "menu"
                st.rerun()
            st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)

        L = float(st.session_state.get("beam_length", float(d["L"])))
        E = float(st.session_state.get("rel_e", 1.0))
        I = float(st.session_state.get("rel_i", 1.0))
        support_count = max(2, int(st.session_state.get("support_count", 2)))
        point_count = int(st.session_state.get("point_count", 1))
        udl_count = int(st.session_state.get("udl_count", 1))
        bw = float(st.session_state.get("section_bw", float(d["bw"])))
        fc = float(st.session_state.get("section_fc", float(d["fc"])))
        Av = float(st.session_state.get("section_av", float(d["Av"])))
        smax = float(st.session_state.get("section_smax", float(d["smax"])))
        depth = float(st.session_state.get("section_d", float(d["d"])))
        phi = float(st.session_state.get("section_phi", float(d["phi"])))
        fy = float(st.session_state.get("section_fy", float(d["fy"])))
        smin = float(st.session_state.get("section_smin", float(d["smin"])))

        if not model_started:
            pass
        elif editor_panel == "beam":
            L = st.number_input(f"Beam Length:", min_value=0.1, value=float(L), step=0.5, key="beam_length")
            with st.expander("Advanced:", expanded=False):
                c1, c2 = st.columns(2)
                with c1:
                    E = st.number_input("Relative E", min_value=0.0, value=float(E), step=1.0, key="rel_e")
                with c2:
                    I = st.number_input("Relative I", min_value=0.0, value=float(I), step=1.0, key="rel_i")
        elif editor_panel == "supports":
            sidebar_heading("Support Type:")
            support_count = int(st.number_input("Number of supports", 1, 10, support_count, 1, key="support_count"))
        elif editor_panel == "point_loads":
            sidebar_heading("Position:")
            point_count = int(st.number_input("Point loads", 0, 20, point_count, 1, key="point_count"))
        elif editor_panel == "distributed_loads":
            sidebar_heading("Direction:")
            udl_count = int(st.number_input("UDL loads", 0, 20, udl_count, 1, key="udl_count"))
        elif editor_panel == "section":
            sidebar_heading("Section:")
            k1, k2 = st.columns(2)
            with k1:
                bw = st.number_input(f"bw ({cfg['spacing']})", value=float(bw), step=1.0, key="section_bw")
                fc = st.number_input(f"fc' ({'psi' if unit == 'Imperial' else 'MPa'})", value=float(fc), step=100.0 if unit == "Imperial" else 1.0, key="section_fc")
                Av = st.number_input(f"Av ({cfg['spacing']}^2)", value=float(Av), step=0.05 if unit == "Imperial" else 10.0, key="section_av")
                smax = st.number_input(f"smax ({cfg['spacing']})", value=float(smax), step=1.0, key="section_smax")
            with k2:
                depth = st.number_input(f"d ({cfg['spacing']})", value=float(depth), step=1.0, key="section_d")
                phi = st.number_input("phi", min_value=0.0, max_value=1.0, value=float(phi), step=0.05, key="section_phi")
                fy = st.number_input(f"fy ({'psi' if unit == 'Imperial' else 'MPa'})", value=float(fy), step=10.0, key="section_fy")
                smin = st.number_input(f"smin ({cfg['spacing']})", value=float(smin), step=1.0, key="section_smin")
        elif editor_panel == "hinges":
            st.info("Hinges editor is not implemented yet in this version.")
        elif editor_panel == "moments":
            st.info("Moment editing is not implemented yet in this version.")
        elif editor_panel == "load_combinations":
            st.info("Load combinations are not implemented yet in this version.")

        supports = []
        focused = st.session_state.get("focused_element", {})

        if model_started and editor_panel == "supports":
            for idx in range(support_count):
                with st.expander(f"Support {idx + 1}", expanded=(focused.get("kind") == "support" and focused.get("index") == idx) or idx < 1):
                    x = st.number_input("Support Position", 0.0, float(L), float(st.session_state.get(f"sx_{idx}", min(L, L * idx / max(1, support_count - 1)))), 0.5, key=f"sx_{idx}")
                    support_type = st.selectbox("Support Type", ["roller", "pin", "fixed"], key=f"st_{idx}")
                    supports.append({"x": float(x), "type": support_type})
        else:
            for idx in range(support_count):
                supports.append(
                    {
                        "x": float(st.session_state.get(f"sx_{idx}", min(L, L * idx / max(1, support_count - 1)))),
                        "type": st.session_state.get(f"st_{idx}", "roller"),
                    }
                )

        points = []
        if model_started and editor_panel == "point_loads":
            for idx in range(point_count):
                with st.expander(f"Point load {idx + 1}", expanded=(focused.get("kind") == "point" and focused.get("index") == idx) or idx == 0):
                    p1, p2 = st.columns(2)
                    with p1:
                        magnitude = st.number_input(f"Magnitude ({cfg['force']})", value=float(st.session_state.get(f"pm_{idx}", d["P"])), step=1.0, key=f"pm_{idx}")
                    with p2:
                        x = st.number_input("Position", 0.0, float(L), float(st.session_state.get(f"px_{idx}", L / 2)), 0.5, key=f"px_{idx}")
                    points.append({"type": "point", "P": -abs(float(magnitude)), "x": float(x)})
        else:
            for idx in range(point_count):
                points.append(
                    {
                        "type": "point",
                        "P": -abs(float(st.session_state.get(f"pm_{idx}", d["P"]))),
                        "x": float(st.session_state.get(f"px_{idx}", L / 2)),
                    }
                )

        udls = []
        if model_started and editor_panel == "distributed_loads":
            for idx in range(udl_count):
                with st.expander(f"UDL {idx + 1}", expanded=(focused.get("kind") == "udl" and focused.get("index") == idx) or idx == 0):
                    magnitude = st.number_input(
                        f"Start Mag ({cfg['force']}/{cfg['length']})",
                        value=float(st.session_state.get(f"uw_{idx}", d["w"])),
                        step=0.5,
                        key=f"uw_{idx}",
                    )
                    pos1, pos2 = st.columns(2)
                    with pos1:
                        a = st.number_input(
                            "Start Pos",
                            0.0,
                            float(L),
                            float(st.session_state.get(f"ua_{idx}", 0.0)),
                            0.5,
                            key=f"ua_{idx}",
                        )
                    with pos2:
                        b = st.number_input(
                            "End Pos",
                            0.0,
                            float(L),
                            float(st.session_state.get(f"ub_{idx}", L)),
                            0.5,
                            key=f"ub_{idx}",
                        )
                    udls.append({"type": "udl", "w": -abs(float(magnitude)), "a": float(min(a, b)), "b": float(max(a, b))})
        else:
            for idx in range(udl_count):
                a = float(st.session_state.get(f"ua_{idx}", 0.0))
                b = float(st.session_state.get(f"ub_{idx}", L))
                udls.append(
                    {
                        "type": "udl",
                        "w": -abs(float(st.session_state.get(f"uw_{idx}", d["w"]))),
                        "a": float(min(a, b)),
                        "b": float(max(a, b)),
                    }
                )

        if model_started and editor_panel != "menu":
            st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)
        if model_started and st.button("Analyze", use_container_width=True, type="primary", key="analyze_button"):
            st.session_state["analysis_requested"] = True
        if model_started and st.button("Reset", use_container_width=True, type="primary", key="reset_button"):
            seed_default_model_state(unit, overwrite=True)
            st.session_state["analysis_requested"] = False
            st.session_state["editor_panel"] = "menu"
            st.session_state["focused_element"] = {"kind": "beam", "index": None}
            st.rerun()

    return {
        "theme": theme,
        "unit": unit,
        "cfg": cfg,
        "L": float(L),
        "E": float(E),
        "I": float(I),
        "supports": supports,
        "loads": points + udls,
        "bw": float(bw),
        "d": float(depth),
        "fc": float(fc),
        "phi": float(phi),
        "Av": float(Av),
        "fy": float(fy),
        "smax": float(smax),
        "smin": float(smin),
        "run": st.session_state["analysis_requested"],
        "started": st.session_state["model_started"],
    }


def sidebar_live():
    theme = THEMES["Dark"]
    apply_plot_style(theme)
    st.markdown(build_css(theme), unsafe_allow_html=True)

    if "analysis_requested" not in st.session_state:
        st.session_state["analysis_requested"] = False
    if "model_started" not in st.session_state:
        st.session_state["model_started"] = False
    if "editor_panel" not in st.session_state:
        st.session_state["editor_panel"] = "menu"
    if "unit_system_select" not in st.session_state:
        st.session_state["unit_system_select"] = "Imperial"
    if "model_unit" not in st.session_state:
        st.session_state["model_unit"] = st.session_state["unit_system_select"]
    if "focused_element" not in st.session_state:
        st.session_state["focused_element"] = {"kind": "beam", "index": None}
    seed_default_model_state(st.session_state["unit_system_select"], overwrite=False)

    with st.sidebar:
        editor_panel = st.session_state["editor_panel"]
        model_started = st.session_state["model_started"]
        back_requested = False

        sidebar_heading("Unit system")
        st.selectbox(
            "Unit system",
            ["Imperial", "SI"],
            format_func=lambda key: UNIT_SYSTEMS[key]["label"],
            key="unit_system_select",
            label_visibility="collapsed",
        )
        if st.session_state["unit_system_select"] != st.session_state.get("model_unit"):
            seed_default_model_state(st.session_state["unit_system_select"], overwrite=True)

        unit = st.session_state["unit_system_select"]
        cfg = UNIT_SYSTEMS[unit]
        d = cfg["defaults"]
        st.markdown("<div style='height:0.3rem;'></div>", unsafe_allow_html=True)

        if not model_started:
            st.markdown('<div class="sky-nav-title">Model</div>', unsafe_allow_html=True)
            st.markdown('<div class="muted" style="font-size:0.95rem; line-height:1.7; margin:0.35rem 0 0.8rem 0;">Press <strong>Start</strong> on the main page to load the default beam model and unlock the editing tools.</div>', unsafe_allow_html=True)
        elif editor_panel == "menu":
            st.markdown('<div class="sky-nav-title">Model</div>', unsafe_allow_html=True)
            if st.button("Beam", key="nav_beam", use_container_width=True, type="secondary"):
                st.session_state["editor_panel"] = "beam"
                st.rerun()
            if st.button("Supports", key="nav_supports", use_container_width=True, type="secondary"):
                st.session_state["editor_panel"] = "supports"
                st.rerun()
            if st.button("Section", key="nav_section", use_container_width=True, type="secondary"):
                st.session_state["editor_panel"] = "section"
                st.rerun()
            if st.button("Hinges", key="nav_hinges", use_container_width=True, type="secondary"):
                st.session_state["editor_panel"] = "hinges"
                st.rerun()

            st.markdown('<div class="sky-nav-title">Loads</div>', unsafe_allow_html=True)
            if st.button("Point Loads", key="nav_points", use_container_width=True, type="secondary"):
                st.session_state["editor_panel"] = "point_loads"
                st.rerun()
            if st.button("Moments", key="nav_moments", use_container_width=True, type="secondary"):
                st.session_state["editor_panel"] = "moments"
                st.rerun()
            if st.button("Distributed Loads", key="nav_udl", use_container_width=True, type="secondary"):
                st.session_state["editor_panel"] = "distributed_loads"
                st.rerun()
            if st.button("Load Combinations", key="nav_combos", use_container_width=True, type="secondary"):
                st.session_state["editor_panel"] = "load_combinations"
                st.rerun()
        else:
            back_requested = st.button("Back", key="nav_back_live", use_container_width=False, type="secondary")
            st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)

        L = st.session_state.get("beam_length", float(d["L"]))
        E = st.session_state.get("rel_e", 1.0)
        I = st.session_state.get("rel_i", 1.0)
        support_count = int(st.session_state.get("support_count", 2))
        point_count = int(st.session_state.get("point_count", 1))
        udl_count = int(st.session_state.get("udl_count", 1))
        bw = st.session_state.get("section_bw", float(d["bw"]))
        fc = st.session_state.get("section_fc", float(d["fc"]))
        Av = st.session_state.get("section_av", float(d["Av"]))
        smax = st.session_state.get("section_smax", float(d["smax"]))
        depth = st.session_state.get("section_d", float(d["d"]))
        phi = st.session_state.get("section_phi", float(d["phi"]))
        fy = st.session_state.get("section_fy", float(d["fy"]))
        smin = st.session_state.get("section_smin", float(d["smin"]))

        if not model_started:
            pass
        elif editor_panel == "beam":
            L = st.number_input(
                "Beam Length:",
                min_value=0.1,
                value=float(L),
                step=0.5,
                key=widget_key("beam_length"),
                on_change=sync_widget_to_state,
                args=("beam_length", float),
            )
            with st.expander("Advanced:", expanded=False):
                c1, c2 = st.columns(2)
                with c1:
                    E = st.number_input(
                        "Relative E",
                        min_value=0.0,
                        value=float(E),
                        step=1.0,
                        key=widget_key("rel_e"),
                        on_change=sync_widget_to_state,
                        args=("rel_e", float),
                    )
                with c2:
                    I = st.number_input(
                        "Relative I",
                        min_value=0.0,
                        value=float(I),
                        step=1.0,
                        key=widget_key("rel_i"),
                        on_change=sync_widget_to_state,
                        args=("rel_i", float),
                    )
        elif editor_panel == "supports":
            sidebar_heading("Support Type:")
            support_count = int(
                st.number_input(
                    "Number of supports",
                    2,
                    10,
                    support_count,
                    1,
                    key=widget_key("support_count"),
                    on_change=sync_widget_to_state,
                    args=("support_count", int),
                )
            )
        elif editor_panel == "point_loads":
            sidebar_heading("Position:")
            point_count = int(
                st.number_input(
                    "Point loads",
                    0,
                    20,
                    point_count,
                    1,
                    key=widget_key("point_count"),
                    on_change=sync_widget_to_state,
                    args=("point_count", int),
                )
            )
        elif editor_panel == "distributed_loads":
            sidebar_heading("Direction:")
            udl_count = int(
                st.number_input(
                    "UDL loads",
                    0,
                    20,
                    udl_count,
                    1,
                    key=widget_key("udl_count"),
                    on_change=sync_widget_to_state,
                    args=("udl_count", int),
                )
            )
        elif editor_panel == "section":
            sidebar_heading("Section:")
            k1, k2 = st.columns(2)
            with k1:
                bw = st.number_input(f"bw ({cfg['spacing']})", value=float(bw), step=1.0, key=widget_key("section_bw"), on_change=sync_widget_to_state, args=("section_bw", float))
                fc = st.number_input(f"fc' ({'psi' if unit == 'Imperial' else 'MPa'})", value=float(fc), step=100.0 if unit == "Imperial" else 1.0, key=widget_key("section_fc"), on_change=sync_widget_to_state, args=("section_fc", float))
                Av = st.number_input(f"Av ({cfg['spacing']}^2)", value=float(Av), step=0.05 if unit == "Imperial" else 10.0, key=widget_key("section_av"), on_change=sync_widget_to_state, args=("section_av", float))
                smax = st.number_input(f"smax ({cfg['spacing']})", value=float(smax), step=1.0, key=widget_key("section_smax"), on_change=sync_widget_to_state, args=("section_smax", float))
            with k2:
                depth = st.number_input(f"d ({cfg['spacing']})", value=float(depth), step=1.0, key=widget_key("section_d"), on_change=sync_widget_to_state, args=("section_d", float))
                phi = st.number_input("phi", min_value=0.0, max_value=1.0, value=float(phi), step=0.05, key=widget_key("section_phi"), on_change=sync_widget_to_state, args=("section_phi", float))
                fy = st.number_input(f"fy ({'psi' if unit == 'Imperial' else 'MPa'})", value=float(fy), step=10.0, key=widget_key("section_fy"), on_change=sync_widget_to_state, args=("section_fy", float))
                smin = st.number_input(f"smin ({cfg['spacing']})", value=float(smin), step=1.0, key=widget_key("section_smin"), on_change=sync_widget_to_state, args=("section_smin", float))
        elif editor_panel == "hinges":
            st.info("Hinges editor is not implemented yet in this version.")
        elif editor_panel == "moments":
            st.info("Moment editing is not implemented yet in this version.")
        elif editor_panel == "load_combinations":
            st.info("Load combinations are not implemented yet in this version.")

        supports = []
        focused = st.session_state.get("focused_element", {})
        if model_started and editor_panel == "supports":
            for idx in range(support_count):
                with st.container(border=True):
                    st.markdown(f"**Support {idx + 1}**")
                    x = st.number_input(
                        "Support Position",
                        0.0,
                        float(L),
                        float(st.session_state.get(f"sx_{idx}", min(L, L * idx / max(1, support_count - 1)))),
                        0.5,
                        key=widget_key(f"sx_{idx}"),
                        on_change=sync_widget_to_state,
                        args=(f"sx_{idx}", float),
                    )
                    support_type = st.selectbox(
                        "Support Type",
                        ["roller", "pin", "fixed"],
                        key=widget_key(f"st_{idx}"),
                        on_change=sync_widget_to_state,
                        args=(f"st_{idx}", str),
                    )
                    supports.append({"x": float(x), "type": support_type})
                if idx < support_count - 1:
                    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
        else:
            for idx in range(support_count):
                supports.append({"x": float(st.session_state.get(f"sx_{idx}", min(L, L * idx / max(1, support_count - 1)))), "type": st.session_state.get(f"st_{idx}", "roller")})

        points = []
        if model_started and editor_panel == "point_loads":
            for idx in range(point_count):
                with st.expander(f"Point load {idx + 1}", expanded=(focused.get("kind") == "point" and focused.get("index") == idx) or idx == 0):
                    p1, p2 = st.columns(2)
                    with p1:
                        magnitude = st.number_input(f"Magnitude ({cfg['force']})", value=float(st.session_state.get(f"pm_{idx}", d["P"])), step=1.0, key=widget_key(f"pm_{idx}"), on_change=sync_widget_to_state, args=(f"pm_{idx}", float))
                    with p2:
                        x = st.number_input("Position", 0.0, float(L), float(st.session_state.get(f"px_{idx}", L / 2)), 0.5, key=widget_key(f"px_{idx}"), on_change=sync_widget_to_state, args=(f"px_{idx}", float))
                    points.append({"type": "point", "P": -abs(float(magnitude)), "x": float(x)})
        else:
            for idx in range(point_count):
                points.append({"type": "point", "P": -abs(float(st.session_state.get(f"pm_{idx}", d["P"]))), "x": float(st.session_state.get(f"px_{idx}", L / 2))})

        udls = []
        if model_started and editor_panel == "distributed_loads":
            for idx in range(udl_count):
                with st.expander(f"UDL {idx + 1}", expanded=(focused.get("kind") == "udl" and focused.get("index") == idx) or idx == 0):
                    magnitude = st.number_input(f"Start Mag ({cfg['force']}/{cfg['length']})", value=float(st.session_state.get(f"uw_{idx}", d["w"])), step=0.5, key=widget_key(f"uw_{idx}"), on_change=sync_widget_to_state, args=(f"uw_{idx}", float))
                    pos1, pos2 = st.columns(2)
                    with pos1:
                        a = st.number_input("Start Pos", 0.0, float(L), float(st.session_state.get(f"ua_{idx}", 0.0)), 0.5, key=widget_key(f"ua_{idx}"), on_change=sync_widget_to_state, args=(f"ua_{idx}", float))
                    with pos2:
                        b = st.number_input("End Pos", 0.0, float(L), float(st.session_state.get(f"ub_{idx}", L)), 0.5, key=widget_key(f"ub_{idx}"), on_change=sync_widget_to_state, args=(f"ub_{idx}", float))
                    udls.append({"type": "udl", "w": -abs(float(magnitude)), "a": float(min(a, b)), "b": float(max(a, b))})
        else:
            for idx in range(udl_count):
                a = float(st.session_state.get(f"ua_{idx}", 0.0))
                b = float(st.session_state.get(f"ub_{idx}", L))
                udls.append({"type": "udl", "w": -abs(float(st.session_state.get(f"uw_{idx}", d["w"]))), "a": float(min(a, b)), "b": float(max(a, b))})

        if model_started and editor_panel != "menu":
            st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)
        if model_started and back_requested:
            st.session_state["editor_panel"] = "menu"
            st.rerun()
        if model_started and st.button("Analyze", use_container_width=True, type="primary", key="analyze_button_live"):
            st.session_state["analysis_requested"] = True
        if model_started and st.button("Reset", use_container_width=True, type="primary", key="reset_button_live"):
            seed_default_model_state(unit, overwrite=True)
            st.session_state["analysis_requested"] = False
            st.session_state["editor_panel"] = "menu"
            st.session_state["focused_element"] = {"kind": "beam", "index": None}
            st.rerun()

    return {
        "theme": theme,
        "unit": unit,
        "cfg": cfg,
        "L": float(L),
        "E": float(E),
        "I": float(I),
        "supports": supports,
        "loads": points + udls,
        "bw": float(bw),
        "d": float(depth),
        "fc": float(fc),
        "phi": float(phi),
        "Av": float(Av),
        "fy": float(fy),
        "smax": float(smax),
        "smin": float(smin),
        "run": st.session_state["analysis_requested"],
        "started": st.session_state["model_started"],
    }


def render_intro(started):
    st.markdown(
        """
        <div class="page-hero">
            <div class="page-title">RC Beam Shear Design</div>
            <div class="page-subtitle">
                Build the beam model in the sidebar, run the analysis, and review the shear diagram, critical sections,
                and stirrup spacing recommendation in one place.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if started:
        st.markdown(
            """
            <div class="muted" style="margin:-0.4rem 0 0.9rem 0;">
                Click the beam, a support, a point load, or a distributed load below to jump straight to that editor.
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_start_screen():
    left, right = st.columns([1.1, 1.55], gap="large")
    with left:
        st.markdown(
            """
            <div class="card" style="padding:1.45rem 1.45rem 1.35rem 1.45rem;">
                <div class="badge">Model Setup</div>
                <div class="title" style="font-size:1.55rem;">Start with a clean workspace</div>
                <div class="muted" style="margin-top:0.7rem;">
                    Load a default beam model, then edit supports, section inputs, and loads from the sidebar before running the analysis.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Start", key="start_model_button", type="primary"):
            seed_default_model_state(st.session_state["unit_system_select"], overwrite=True)
            st.session_state["model_started"] = True
            st.session_state["analysis_requested"] = False
            st.session_state["editor_panel"] = "menu"
            st.session_state["focused_element"] = {"kind": "beam", "index": None}
            st.rerun()
    with right:
        st.markdown(
            """
            <div class="card" style="min-height:420px; display:flex; align-items:center; justify-content:center; background:linear-gradient(180deg, rgba(15,31,49,0.72), rgba(17,37,59,0.88)); border:1px solid rgba(125,173,226,0.18);">
                <div style="text-align:center;">
                    <div style="font-size:1.25rem; font-weight:800; color:#eaf2fb; margin-bottom:0.45rem;">Workspace Ready</div>
                    <div class="muted" style="max-width:440px; margin:0 auto;">
                        The beam canvas will appear here after you press Start. This keeps the front page clean until you are ready to model.
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_results(data, warnings):
    loads = data["loads"]
    try:
        x_vals, v_vals, reactions = solve_beam(data["L"], data["E"], data["I"], data["supports"], loads)
    except np.linalg.LinAlgError:
        st.error("The beam could not be solved because the support setup still behaves like an unstable system.")
        return

    phi_vc = compute_phi_vc(data["unit"], data["phi"], data["fc"], data["bw"], data["d"])
    d_len = d_to_length(data["unit"], data["d"])
    vmax = float(np.max(np.abs(v_vals))) if len(v_vals) else 0.0
    dcr = vmax / phi_vc if phi_vc > 1e-9 else 0.0
    vs_req = max(0.0, vmax / max(data["phi"], 1e-9) - phi_vc / max(data["phi"], 1e-9))
    s_req = compute_spacing(data["Av"], data["fy"], data["d"], vs_req, data["smax"], data["smin"])

    for warning in warnings:
        st.warning(warning)
    if vs_req > 1e-9 and data["Av"] * data["fy"] * data["d"] / (1000.0 * vs_req) < data["smin"]:
        st.error("The stirrups would have to be closer than your minimum spacing. Use more stirrup area or a larger section.")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Max |V| ({data['cfg']['force']})", f"{vmax:.2f}")
    m2.metric(f"phiVc ({data['cfg']['force']})", f"{phi_vc:.2f}")
    m3.metric("Demand / capacity", f"{dcr:.3f}")
    m4.metric(f"Recommended spacing ({data['cfg']['spacing']})", f"{s_req:.1f}")

    status = "ok" if dcr <= 1.0 else "review"
    label = "Within phiVc capacity" if dcr <= 1.0 else "Review stirrup design"
    note = "Peak shear is within the concrete shear limit from the current inputs." if dcr <= 1.0 else "Peak shear exceeds phiVc, so the design depends on added shear reinforcement."
    st.markdown(f'<div class="card"><span class="pill {status}">{label}</span><div class="muted" style="margin-top:0.75rem;">{note}</div></div>', unsafe_allow_html=True)

    fig3, x1, x2, x3, vu1, vu2, vu3 = fig_design(data["L"], x_vals, v_vals, d_len, phi_vc, data["unit"], data["theme"])
    fig2 = build_plotly_sfd_figure(data["L"], x_vals, v_vals, data["unit"], data["theme"])
    fig4 = build_plotly_stirrups_figure(data["L"], data["unit"], x1, x2, x3, s_req, data["smax"], data["theme"])
    pdf_bytes = build_pdf_report(data, x_vals, v_vals, reactions, phi_vc, dcr, vs_req, s_req)

    export_left, export_right = st.columns([1.15, 1.85], gap="large")
    with export_left:
        st.download_button(
            "Download PDF report",
            data=pdf_bytes,
            file_name=f"rc_beam_report_{data['unit'].lower()}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    with export_right:
        st.caption("The PDF uses Matplotlib pages in a light, print-friendly theme so lines and text stay sharp when zoomed or printed.")

    tab1, tab2, tab3, tab4 = st.tabs(["Beam layout", "Shear diagram", "Design marks", "Stirrup layout"])
    with tab1:
        render_plotly_beam_editor(data["L"], data["supports"], loads, data["unit"], "beam_layout_after_run")
    with tab2:
        show_plotly_figure(fig2, "shear_force_diagram")
    with tab3:
        show_svg_figure(fig3, data["theme"], "critical_shear_sections")
        st.info(f"At one effective depth from the support face, the design shear is {vu1:.2f} {data['cfg']['force']}.")
        st.table(
            [
                {"Mark": "d", f"Position ({data['cfg']['length']})": round(x1, 3), f"Value ({data['cfg']['force']})": round(vu1, 3)},
                {"Mark": "x2", f"Position ({data['cfg']['length']})": None if x2 is None else round(x2, 3), f"Value ({data['cfg']['force']})": None if x2 is None else round(vu2, 3)},
                {"Mark": "x3", f"Position ({data['cfg']['length']})": None if x3 is None else round(x3, 3), f"Value ({data['cfg']['force']})": None if x3 is None else round(vu3, 3)},
            ]
        )
    with tab4:
        show_plotly_figure(fig4, "stirrup_layout")

    st.markdown("### Support reactions")
    st.table([{"Support": reaction["type"].title(), f"Position ({data['cfg']['length']})": round(reaction["x"], 3), f"Vertical reaction ({data['cfg']['force']})": round(reaction["vertical"], 3)} for reaction in reactions])

    with st.expander("What the spacing result means"):
        st.write("The app compares the peak shear from the diagram with phiVc.")
        st.write("If concrete alone is not enough, it calculates the extra shear that the stirrups must resist and converts that into a spacing recommendation.")
        st.write(f"For this run, Vs required = {vs_req:.2f} {data['cfg']['force']} and the suggested spacing is {s_req:.1f} {data['cfg']['spacing']}.")


def main():
    st.set_page_config(page_title="RC Beam Analysis", page_icon="RB", layout="wide", initial_sidebar_state="expanded")
    data = sidebar_live()
    render_intro(data["started"])
    if not data["started"]:
        render_start_screen()
        return
    data["loads"], load_warnings = sanitize_loads(data["loads"])
    errors, validation_warnings = validate(data)
    warnings = validation_warnings + load_warnings

    if errors:
        for error in errors:
            st.error(error)
        if data["run"]:
            st.markdown('<div class="card"><div class="muted">Fix the inputs above, then run the analysis again.</div></div>', unsafe_allow_html=True)
        return

    if data["run"]:
        render_results(data, warnings)
    else:
        for warning in warnings:
            st.warning(warning)
        render_plotly_beam_editor(data["L"], data["supports"], data["loads"], data["unit"], "beam_layout_before_run")


if __name__ == "__main__":
    main()
