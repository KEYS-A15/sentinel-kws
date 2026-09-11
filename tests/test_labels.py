from sentinel_kws import labels


def test_label_order_is_the_published_order():
    assert labels.LABELS == (
        "yes",
        "no",
        "up",
        "down",
        "left",
        "right",
        "on",
        "off",
        "stop",
        "go",
        "_unknown_",
        "_silence_",
    )
    assert labels.NUM_CLASSES == 12


def test_index_map_matches_label_order():
    assert all(labels.LABEL_TO_INDEX[name] == i for i, name in enumerate(labels.LABELS))
    assert labels.UNKNOWN_INDEX == 10
    assert labels.SILENCE_INDEX == 11


def test_index_map_is_read_only():
    try:
        labels.LABEL_TO_INDEX["yes"] = 99  # type: ignore[index]
    except TypeError:
        return
    raise AssertionError("LABEL_TO_INDEX must not be mutable")


def test_non_target_directories_map_to_unknown():
    for name in ("bed", "bird", "marvin", "sheila", "backward", "follow", "visual", "zero"):
        assert labels.label_for_directory(name) == labels.UNKNOWN_LABEL
        assert labels.index_for_directory(name) == labels.UNKNOWN_INDEX


def test_target_directories_map_to_themselves():
    for name in labels.TARGET_WORDS:
        assert labels.label_for_directory(name) == name


def test_is_command_rejects_unknown_and_silence():
    assert all(labels.is_command(i) for i in range(len(labels.TARGET_WORDS)))
    assert not labels.is_command(labels.UNKNOWN_INDEX)
    assert not labels.is_command(labels.SILENCE_INDEX)


def test_is_command_rejects_out_of_range():
    for bad in (-1, labels.NUM_CLASSES):
        try:
            labels.is_command(bad)
        except ValueError:
            continue
        raise AssertionError(f"is_command({bad}) must raise")
