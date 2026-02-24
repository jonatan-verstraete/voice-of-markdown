from interpreter import create_state, process_chunk


def render_chunks(chunks: list[str]) -> str:
    state = create_state()
    output = []
    for chunk in chunks:
        rendered = process_chunk(state, chunk)
        if rendered:
            output.append(rendered)
    return "".join(output)


def test_example_stream() -> None:
    stream = [
        "numbered list",
        "who is he?",
        "and then?",
        "end list",
        "newline header 3 apples",
    ]
    expected = "1. who is he?\n2. and then?\n### apples\n"
    assert render_chunks(stream) == expected


def test_header_levels() -> None:
    stream = [
        "newline header apples",
        "newline header 2 bananas",
        "newline header 5 cherries",
        "newline header 7 ignored-level",
    ]
    expected = "# apples\n## bananas\n##### cherries\n# 7 ignored-level\n"
    assert render_chunks(stream) == expected


def test_ordered_list_incrementing() -> None:
    stream = ["numbered list", "first", "second", "third"]
    expected = "1. first\n2. second\n3. third\n"
    assert render_chunks(stream) == expected


def test_unordered_list() -> None:
    stream = ["bullet list", "alpha", "beta", "gamma"]
    expected = "- alpha\n- beta\n- gamma\n"
    assert render_chunks(stream) == expected


def test_list_exit_behavior() -> None:
    stream = ["bullet list", "a", "end list", "plain sentence"]
    expected = "- a\nplain sentence\n"
    assert render_chunks(stream) == expected


if __name__ == "__main__":
    test_example_stream()
    test_header_levels()
    test_ordered_list_incrementing()
    test_unordered_list()
    test_list_exit_behavior()
    print("All tests passed.")
