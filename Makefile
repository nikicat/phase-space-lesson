.PHONY: render render-hq

render:
	uv run manim render -ql phase_space_anim.py PhaseSpaceLesson

render-hq:
	uv run manim render -qh phase_space_anim.py PhaseSpaceLesson
