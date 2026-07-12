"""
Étape 0 du projet RAG : récupération et nettoyage du corpus.

Ce script parcourt les fichiers "guide" de matplotlib (format
sphinx-gallery : un gros docstring de module avec du texte RST +
des cellules de code séparées par `# %%`), les nettoie un minimum,
et sauvegarde un fichier .md propre par guide dans data/.

Chaque fichier de sortie garde une trace de sa source (chemin d'origine)
en en-tête -> utile plus tard pour les citations du RAG.
"""

import re
import ast
from pathlib import Path

SRC_ROOT = Path("/matplotlib/galleries/users_explain")
OUT_DIR = Path("data")
OUT_DIR.mkdir(exist_ok=True)


def extract_module_docstring_and_code(py_file: Path) -> str:
    """Extrait le docstring principal (texte) et les blocs de code d'un
    fichier au format sphinx-gallery, et les recombine en Markdown lisible.
    """
    source = py_file.read_text(encoding="utf-8")
    tree = ast.parse(source)
    docstring = ast.get_docstring(tree) or ""

    # Le code "utile" est tout ce qui suit le docstring, avec les
    # séparateurs de cellules `# %%` qui deviennent des titres de section.
    # On coupe le docstring du reste du fichier.
    rest = source.split('"""', 2)
    code_part = rest[2] if len(rest) > 2 else ""

    # Découpe le code en cellules sur les marqueurs `# %%`
    cells = re.split(r"\n# %%\n?", code_part)
    code_md_blocks = []
    for cell in cells:
        cell = cell.strip("\n")
        if not cell.strip():
            continue
        # Les lignes de commentaire au début d'une cellule sont souvent
        # du texte explicatif (converti en prose), le reste est du code.
        lines = cell.split("\n")
        text_lines, code_lines = [], []
        in_text = True
        for line in lines:
            if in_text and (line.startswith("#") or line.strip() == ""):
                text_lines.append(line.lstrip("# ").rstrip())
            else:
                in_text = False
                code_lines.append(line)
        text_block = "\n".join(text_lines).strip()
        code_block = "\n".join(code_lines).strip()
        if text_block:
            code_md_blocks.append(text_block)
        if code_block:
            code_md_blocks.append(f"```python\n{code_block}\n```")

    return docstring.strip(), "\n\n".join(code_md_blocks)


def clean_rst_light(text: str) -> str:
    """Nettoyage léger du balisage Sphinx/RST le plus bruyant, sans
    viser la perfection (le RAG doit aussi apprendre à gérer du texte
    un peu imparfait, c'est réaliste)."""
    text = re.sub(r"^\.\. redirect-from::.*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\.\. currentmodule::.*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\.\. _[\w-]+:$", "", text, flags=re.MULTILINE)
    text = re.sub(r":func:`~?([\w.]+)`", r"`\1`", text)
    text = re.sub(r":meth:`~?([\w.]+)`", r"`\1`", text)
    text = re.sub(r":class:`~?([\w.]+)`", r"`\1`", text)
    text = re.sub(r":ref:`([\w.-]+)`", r"\1", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def main():
    py_files = sorted(SRC_ROOT.rglob("*.py"))
    print(f"{len(py_files)} fichiers guides trouvés.")

    count = 0
    for py_file in py_files:
        try:
            docstring, code_md = extract_module_docstring_and_code(py_file)
        except Exception as e:
            print(f"  [skip] {py_file.name}: {e}")
            continue

        docstring = clean_rst_light(docstring)
        if len(docstring) < 100:  # fichier trop pauvre, on ignore
            continue

        # Le titre RST est encadré par des lignes de "=====" ; on prend
        # la première ligne non vide et non composée seulement de "=".
        title = ""
        for line in docstring.split("\n"):
            line = line.strip()
            if line and not re.fullmatch(r"=+", line):
                title = line
                break
        source_rel = py_file.relative_to(SRC_ROOT.parent.parent)

        content = (
            f"# {title}\n\n"
            f"<!-- source: {source_rel} -->\n\n"
            f"{docstring}\n\n"
            f"{code_md}\n"
        )

        out_name = py_file.stem + ".md"
        (OUT_DIR / out_name).write_text(content, encoding="utf-8")
        count += 1

    print(f"{count} documents nettoyés et sauvegardés dans {OUT_DIR}/")


if __name__ == "__main__":
    main()

