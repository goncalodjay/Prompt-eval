import pytest

from src.loader import LoaderError, load_documents
from src.task import TaskError, load_task


def test_loader_sorts_handles_bom_and_nested_paths(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "b.md").write_bytes(b"\xef\xbb\xbfsecond")
    (tmp_path / "sub" / "c.md").write_text("third", encoding="utf-8")
    (tmp_path / "a.md").write_text("first", encoding="utf-8")
    (tmp_path / "ignored.txt").write_text("no", encoding="utf-8")

    docs = load_documents(tmp_path)

    assert [d.doc_id for d in docs] == ["a.md", "b.md", "sub/c.md"]
    assert docs[1].body == "second"
    assert [d.doc_id for d in load_documents(tmp_path, limit=2)] == ["a.md", "b.md"]


@pytest.mark.parametrize(
    "files, message",
    [
        ({}, "No \\*.md documents"),
        ({"a.md": b"  \n"}, "empty"),
        ({"a.md": b"\xff\xfe\x00"}, "UTF-8"),
    ],
)
def test_loader_errors(tmp_path, files, message):
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    with pytest.raises(LoaderError, match=message):
        load_documents(tmp_path)


def test_loader_missing_directory(tmp_path):
    with pytest.raises(LoaderError, match="not found"):
        load_documents(tmp_path / "nope")


def test_render_replaces_only_the_document_placeholder(task_dir):
    task = load_task(task_dir)
    rendered = task.render_user("body {x} {document}")
    assert rendered == 'Format {"a": 1}\nbody {x} {document}\n{other}'


@pytest.mark.parametrize(
    "file, content, message",
    [
        ("user.md", "no placeholder", "placeholder"),
        ("schema.json", "{not json", "Invalid JSON"),
        ("schema.json", '{"type": "object", "required": "x"}', "Invalid JSON Schema"),
        ("schema.json", '{"type": "array"}', "root must be an object"),
        (
            "schema.json",
            '{"type": "object", "properties": {"a": {"$ref": "#/$defs/missing"}}}',
            "ref",
        ),
        ("expected/a.json", '{"title": 3, "count": 1}', "violates schema"),
        ("expected/a.json", "[", "Invalid JSON"),
    ],
)
def test_invalid_task_files(task_dir, file, content, message):
    (task_dir / file).write_text(content, encoding="utf-8")
    with pytest.raises(TaskError, match=message):
        load_task(task_dir)


def test_example_task_is_valid():
    from conftest import ROOT

    task = load_task(ROOT / "tasks" / "example")
    docs = load_documents(task.docs_dir)
    assert len(docs) == 2
    assert all(task.expected_for(d)[0] for d in docs)
