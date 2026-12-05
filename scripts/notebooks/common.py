"""Shared notebook builder helpers; templates keep their phase-specific content."""

from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[2]


def notebook_cells():
    cells = []

    def markdown(text):
        cells.append(nbformat.v4.new_markdown_cell(text.strip()))

    def code(text):
        cells.append(nbformat.v4.new_code_cell(text.strip()))

    return cells, markdown, code
