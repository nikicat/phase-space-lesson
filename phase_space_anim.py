from manim import *
import numpy as np
from scipy.integrate import solve_ivp

# Lotka-Volterra parameters
LV_A, LV_B, LV_D, LV_G = 0.4, 0.04, 0.02, 0.6
X0, Y0 = 15, 4

RABBIT_CLR = "#66BB6A"
WOLF_CLR = "#EF5350"
CURVE_CLR = "#FFC107"

T_2D = 22       # when 3D transition begins
T_WINDOW = 20   # visible time window width

# Constant simulation rate: same as Phase 1 (22 t-units in 12s)
RATE = T_2D / 12.0  # ≈ 1.833 t-units per second of animation

# Phase durations (seconds) and computed t-endpoints
P1_DUR = 12;  P1_END = T_2D                       # 2D scrolling
P2_DUR = 5;   P2_END = P1_END + P2_DUR * RATE     # 3D transition + yellow
P3_DUR = 6;   P3_END = P2_END + P3_DUR * RATE     # all three curves
P4_DUR = 5;   P4_END = P3_END + P4_DUR * RATE     # fly to phase view
P5_DUR = 10;  P5_END = P4_END + P5_DUR * RATE     # linger on phase portrait

T_SIM = int(P5_END) + 5  # ODE solution length (enough headroom)


class PhaseSpaceLesson(ThreeDScene):
    def construct(self):
        # ── Solve ODE ──
        sol = solve_ivp(
            lambda t, y: [LV_A*y[0] - LV_B*y[0]*y[1],
                          LV_D*y[0]*y[1] - LV_G*y[1]],
            [0, T_SIM], [X0, Y0], dense_output=True, max_step=0.05,
        )
        R = lambda t: float(sol.sol(np.clip(t, 0, T_SIM - 1))[0])
        W = lambda t: float(sol.sol(np.clip(t, 0, T_SIM - 1))[1])

        ts = np.linspace(0, T_SIM - 1, 5000)
        r_max = float(np.max(sol.sol(ts)[0])) * 1.15
        w_max = float(np.max(sol.sol(ts)[1])) * 1.15

        T_TRIGGER = T_WINDOW * 2 / 3  # ~13.3: scrolling kicks in here

        # ── Trackers ──
        t_val = ValueTracker(0.01)       # current simulation time (runs entire video)
        wolf_blend = ValueTracker(0.0)   # 0 = XZ plane, 1 = XY plane (depth)
        curve3d_alpha = ValueTracker(0)  # yellow curve / grid opacity
        guides_alpha = ValueTracker(1)   # guide lines opacity (faded separately)
        fade_2d = ValueTracker(1.0)      # 2D labels/ticks opacity

        def t_start():
            return max(0.0, t_val.get_value() - T_TRIGGER)

        def dot_sx():
            return t_val.get_value() - t_start()

        # ── Axes ──
        # X = time, Z = population (vertical), Y = wolves depth (hidden initially)
        axes = ThreeDAxes(
            x_range=[0, T_WINDOW, 5], y_range=[0, w_max, 5], z_range=[0, r_max, 10],
            x_length=10, y_length=5, z_length=5,
            tips=False,
        )
        axes.y_axis.set_opacity(0)

        # Camera: front view, graph in lower half of screen
        # Large focal_distance = near-orthographic (no perspective distortion)
        self.set_camera_orientation(
            phi=90 * DEGREES, theta=-90 * DEGREES,
            frame_center=axes.c2p(T_WINDOW / 2, 0, r_max * 0.85),
            focal_distance=10000,
        )
        self.add(axes)

        # ── Helper: text in XZ plane facing the camera ──
        def xz_text(txt, font_size=18, **kw):
            t = Text(txt, font_size=font_size, **kw)
            t.rotate(PI / 2, axis=RIGHT)
            return t

        # Pre-render tick label templates
        tick_templates = {}
        for v in range(0, int(T_SIM) + 10, 5):
            tick_templates[v] = xz_text(str(v), font_size=14)

        # ── Axis labels ──
        t_label = xz_text("t", font_size=22)
        t_label.move_to(axes.x_axis.get_end() + np.array([0.4, 0, 0]))
        pop_label = xz_text("Популяция", font_size=16, color=GREY_B)
        pop_label.move_to(axes.z_axis.get_end() + np.array([0, 0, 0.5]))
        t_label.add_updater(lambda m: m.set_opacity(fade_2d.get_value()))
        pop_label.add_updater(lambda m: m.set_opacity(fade_2d.get_value()))

        r_badge = xz_text("Зайцы", font_size=16, color=RABBIT_CLR)
        r_badge.move_to(axes.c2p(1.5, 0, R(0) + 4))
        w_badge = xz_text("Волки", font_size=16, color=WOLF_CLR)
        w_badge.move_to(axes.c2p(1.5, 0, W(0) - 3))
        r_badge.add_updater(lambda m: m.set_opacity(fade_2d.get_value()))
        w_badge.add_updater(lambda m: m.set_opacity(fade_2d.get_value()))

        self.add(t_label, pop_label, r_badge, w_badge)

        # ── Always-redraw: RABBIT curve (always in XZ plane) ──
        def build_rabbit_curve():
            t = t_val.get_value()
            ts_ = t_start()
            if t - ts_ < 0.05:
                return VMobject()
            return ParametricFunction(
                lambda s: axes.c2p(s - ts_, 0, R(s)),
                t_range=[ts_, t, 0.05],
                color=RABBIT_CLR, stroke_width=3,
            )

        rabbit_curve = always_redraw(build_rabbit_curve)

        # ── Always-redraw: WOLF curve (blends XZ → XY) ──
        def build_wolf_curve():
            t = t_val.get_value()
            ts_ = t_start()
            b = wolf_blend.get_value()
            if t - ts_ < 0.05:
                return VMobject()
            return ParametricFunction(
                lambda s: axes.c2p(s - ts_, W(s) * b, W(s) * (1 - b)),
                t_range=[ts_, t, 0.05],
                color=WOLF_CLR, stroke_width=3,
            )

        wolf_curve = always_redraw(build_wolf_curve)

        # ── Always-redraw: DOTS at curve tips ──
        def build_r_dot():
            return Dot3D(axes.c2p(dot_sx(), 0, R(t_val.get_value())),
                         color=RABBIT_CLR, radius=0.08)

        def build_w_dot():
            t = t_val.get_value()
            b = wolf_blend.get_value()
            return Dot3D(axes.c2p(dot_sx(), W(t) * b, W(t) * (1 - b)),
                         color=WOLF_CLR, radius=0.08)

        r_dot = always_redraw(build_r_dot)
        w_dot = always_redraw(build_w_dot)

        # ── Always-redraw: YELLOW 3D curve + dot + guides ──
        def build_trace3d():
            a = curve3d_alpha.get_value()
            if a < 0.01:
                return VMobject()
            t = t_val.get_value()
            ts_ = t_start()
            if t - ts_ < 0.1:
                return VMobject()
            curve = ParametricFunction(
                lambda s: axes.c2p(s - ts_, W(s), R(s)),
                t_range=[ts_, t, 0.05],
                color=CURVE_CLR, stroke_width=3,
            )
            curve.set_stroke(opacity=a)
            return curve

        def build_dot3d():
            a = curve3d_alpha.get_value()
            if a < 0.01:
                return VMobject()
            t = t_val.get_value()
            d = Dot3D(axes.c2p(dot_sx(), W(t), R(t)), color=CURVE_CLR, radius=0.08)
            d.set_opacity(a)
            return d

        def build_guide(start_fn, end_fn):
            def builder():
                a = curve3d_alpha.get_value()
                if a < 0.01:
                    return VMobject()
                sx = dot_sx()
                t = t_val.get_value()
                line = DashedLine(
                    start_fn(sx, t), end_fn(sx, t),
                    color=WHITE, dash_length=0.1, stroke_width=1.5,
                )
                line.set_opacity(a * guides_alpha.get_value() * 0.5)
                return line
            return always_redraw(builder)

        guide_y = build_guide(
            lambda sx, t: axes.c2p(sx, 0, R(t)),
            lambda sx, t: axes.c2p(sx, W(t), R(t)),
        )
        guide_z = build_guide(
            lambda sx, t: axes.c2p(sx, W(t), 0),
            lambda sx, t: axes.c2p(sx, W(t), R(t)),
        )

        trace3d = always_redraw(build_trace3d)
        dot3d = always_redraw(build_dot3d)

        # ── Always-redraw: Phase grid (YZ plane at dot's X) ──
        def build_phase_grid():
            a = curve3d_alpha.get_value()
            if a < 0.01:
                return VMobject()
            sx = dot_sx()
            group = VGroup()
            # horizontal lines (constant Z = rabbit values)
            for zv in np.arange(0, r_max, 10):
                group.add(Line(
                    axes.c2p(sx, 0, zv), axes.c2p(sx, w_max, zv),
                    stroke_width=0.5, color=GREY_B,
                ))
            # vertical lines (constant Y = wolf values)
            for yv in np.arange(0, w_max, 5):
                group.add(Line(
                    axes.c2p(sx, yv, 0), axes.c2p(sx, yv, r_max),
                    stroke_width=0.5, color=GREY_B,
                ))
            group.set_opacity(a * 0.35)
            return group

        phase_grid = always_redraw(build_phase_grid)

        # ── Always-redraw: X-axis ticks ──
        def build_x_ticks():
            a = fade_2d.get_value()
            if a < 0.01:
                return VMobject()
            ts_ = t_start()
            group = VGroup()
            first = int(np.ceil(ts_ / 5)) * 5
            for tv in range(max(0, first), int(ts_ + T_WINDOW) + 1, 5):
                sx = tv - ts_
                if 0 <= sx <= T_WINDOW:
                    pos = axes.c2p(sx, 0, 0)
                    tick = Line(
                        pos + np.array([0, 0, -0.12]),
                        pos + np.array([0, 0, 0.12]),
                        color=WHITE, stroke_width=1,
                    )
                    lbl = tick_templates.get(tv, tick_templates[0]).copy()
                    lbl.move_to(pos + np.array([0, 0, -0.35]))
                    group.add(VGroup(tick, lbl))
            group.set_opacity(a)
            return group

        x_ticks = always_redraw(build_x_ticks)

        # ── Add everything to scene ──
        self.add(rabbit_curve, wolf_curve, r_dot, w_dot,
                 trace3d, dot3d, guide_y, guide_z, phase_grid, x_ticks)

        # ═══════════════════════════════════════════
        # Phase 1: 2D scrolling (12s)
        # ═══════════════════════════════════════════
        self.play(
            t_val.animate(rate_func=linear).set_value(P1_END),
            run_time=P1_DUR,
        )

        # ═══════════════════════════════════════════
        # Phase 2: 3D transition (5s)
        #   wolf folds into depth, camera tilts,
        #   yellow curve fades in, 2D labels fade
        # ═══════════════════════════════════════════
        w_depth_label = Text("Волки", font_size=18, color=WOLF_CLR)
        w_depth_label.move_to(axes.y_axis.get_end() + np.array([0, 0.5, 0.3]))
        w_depth_label.set_opacity(0)
        r_label_3d = Text("Зайцы", font_size=18, color=RABBIT_CLR)
        r_label_3d.move_to(axes.z_axis.get_end() + np.array([-0.3, 0, 0.5]))
        r_label_3d.set_opacity(0)
        self.add(w_depth_label, r_label_3d)

        self.move_camera(
            phi=80 * DEGREES, theta=-40 * DEGREES,
            frame_center=axes.c2p(T_TRIGGER * 0.5, w_max * 0.3, r_max * 0.6),
            zoom=0.6,
            added_anims=[
                t_val.animate(rate_func=linear).set_value(P2_END),
                wolf_blend.animate.set_value(1),
                curve3d_alpha.animate.set_value(1),
                fade_2d.animate.set_value(0),
                axes.y_axis.animate.set_opacity(1),
                w_depth_label.animate.set_opacity(1),
                r_label_3d.animate.set_opacity(1),
            ],
            run_time=P2_DUR,
        )

        # ═══════════════════════════════════════════
        # Phase 3: All three curves visible (6s)
        # ═══════════════════════════════════════════
        self.play(
            t_val.animate(rate_func=linear).set_value(P3_END),
            run_time=P3_DUR,
        )

        # ═══════════════════════════════════════════
        # Phase 4: Fly to phase-plane view (5s)
        #   Isometric along time axis (theta=0)
        # ═══════════════════════════════════════════
        self.move_camera(
            phi=90 * DEGREES, theta=0 * DEGREES,
            frame_center=axes.c2p(T_TRIGGER * 0.5, w_max * 0.45, r_max * 0.7),
            zoom=1.2,
            added_anims=[
                t_val.animate(rate_func=linear).set_value(P4_END),
                guides_alpha.animate.set_value(0),
                FadeOut(w_depth_label, r_label_3d),
                axes.animate.set_opacity(0.15),
            ],
            run_time=P4_DUR,
        )

        # ═══════════════════════════════════════════
        # Phase 5: Linger on phase portrait (10s)
        # ═══════════════════════════════════════════
        self.play(
            t_val.animate(rate_func=linear).set_value(P5_END),
            run_time=P5_DUR,
        )
