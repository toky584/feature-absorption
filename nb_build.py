"""Shared builder for the student/solutions Colab notebook pair.

Vendored and lightly adapted from the AIMS advanced-activities toolchain
(notebooks/builders/nb_build.py) so this ZIP is self-contained: the banner
and provenance text are generalised and the build date is a parameter.

From one ordered list of cells we emit BOTH notebooks:

  <slug>_solutions.ipynb  - every cell, fully worked, with a facilitator
                            banner prepended (never distribute to students)
  <slug>_student.ipynb    - the same notebook with each solution cell
                            replaced by its student scaffold and
                            facilitator-only cells removed entirely

One source of truth per lab is what prevents answer keys drifting onto
student-facing material.

Stdlib only: runnable with any Python >= 3.9, no Jupyter install needed.
Code licence: Apache 2.0.
"""

import json
from pathlib import Path

# Sentinel: cell exists only in the solutions notebook.
REMOVE = object()


def md(source, *, tags=None, student=None):
    """Markdown cell. student=REMOVE drops it from the student copy;
    student=<str> swaps in alternative student-facing text."""
    return {"kind": "markdown", "source": source, "tags": list(tags or []),
            "student": student}


def code(source, *, tags=None, student=None):
    """Code cell present identically in both notebooks (unless student=...)."""
    return {"kind": "code", "source": source, "tags": list(tags or []),
            "student": student}


def solution_code(source, student_scaffold, *, tags=None):
    """Code cell that is fully worked in the solutions notebook and replaced
    by a scaffold (signature + hints + '# YOUR CODE HERE') in the student
    copy. The scaffold MUST contain 'YOUR CODE HERE'."""
    assert "YOUR CODE HERE" in student_scaffold, (
        "student scaffold must contain the marker 'YOUR CODE HERE'")
    return {"kind": "code", "source": source,
            "tags": list(tags or []) + ["solution"], "student": student_scaffold}


def facilitator_md(source, *, tags=None):
    """Markdown cell that never reaches the student copy."""
    return {"kind": "markdown", "source": source,
            "tags": list(tags or []) + ["facilitator-only"], "student": REMOVE}


def facilitator_code(source, *, tags=None):
    """Code cell that never reaches the student copy."""
    return {"kind": "code", "source": source,
            "tags": list(tags or []) + ["facilitator-only"], "student": REMOVE}


def _mk_cell(kind, source, tags, cell_id):
    if not source.endswith("\n"):
        source += "\n"
    lines = source.splitlines(keepends=True)
    cell = {
        "cell_type": kind,
        "id": cell_id,
        "metadata": ({"tags": sorted(tags)} if tags else {}),
        "source": lines,
    }
    if kind == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def _notebook(cells, runtime):
    meta = {
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
        "colab": {"provenance": [], "toc_visible": True},
    }
    if runtime == "t4":
        meta["colab"]["gpuType"] = "T4"
        meta["accelerator"] = "GPU"
    return {"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}


def build_pair(cells, *, out_dir, slug, title, runtime="cpu",
               source_note, build_date, builder_script=None, banner_extra=""):
    """Emit <slug>_solutions.ipynb and <slug>_student.ipynb into out_dir.

    runtime: 'cpu' or 't4' (sets Colab GPU metadata).
    source_note: what this notebook was built from (shown in provenance).
    build_date: ISO date string stamped into the provenance cell.
    builder_script: actual builder filename for the regenerate command
    (defaults to build_<slug>.py, which may not match the real file).
    Returns (student_path, solutions_path).
    """
    builder_script = builder_script or f"build_{slug}.py"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    banner = (
        f"# SOLUTIONS: facilitator copy\n\n"
        f"**{title}**\n\n"
        f"This notebook contains full worked solutions and facilitator-only "
        f"notes. **It is not student-facing.** Answer keys leaking into "
        f"student materials is a recurring failure mode in course rollouts; "
        f"distribute only `{slug}_student.ipynb`.\n"
        + (("\n" + banner_extra + "\n") if banner_extra else "")
    )
    provenance = (
        f"---\n*Built from `{source_note}` on {build_date}. "
        f"Regenerate both copies with "
        f"`python3 {builder_script}`; never edit the student copy "
        f"by hand.*\n"
    )

    sol_cells, stu_cells = [], []
    n = 0
    sol_cells.append(_mk_cell("markdown", banner, ["facilitator-only"],
                              f"{slug}-banner"))
    for spec in cells:
        n += 1
        cid = f"{slug}-{n:03d}"
        sol_cells.append(_mk_cell(spec["kind"], spec["source"], spec["tags"], cid))
        student = spec["student"]
        if student is REMOVE:
            continue
        if student is None:
            stu_cells.append(_mk_cell(spec["kind"], spec["source"],
                                      [t for t in spec["tags"] if t != "solution"],
                                      cid + "-s"))
        else:
            stu_cells.append(_mk_cell(spec["kind"], student,
                                      [t for t in spec["tags"] if t != "solution"]
                                      + (["scaffold"] if spec["kind"] == "code" else []),
                                      cid + "-s"))
    sol_cells.append(_mk_cell("markdown", provenance, ["facilitator-only"],
                              f"{slug}-prov"))
    stu_cells.append(_mk_cell("markdown", provenance, [], f"{slug}-prov-s"))

    solutions_path = out_dir / f"{slug}_solutions.ipynb"
    student_path = out_dir / f"{slug}_student.ipynb"
    for path, cs in [(solutions_path, sol_cells), (student_path, stu_cells)]:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(_notebook(cs, runtime), fh, indent=1, ensure_ascii=False)
            fh.write("\n")
    return student_path, solutions_path
