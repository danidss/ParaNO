import pytest

from nl6.__main__ import main, parser


def exit_status(arguments: list[str]) -> int:
    try:
        return main(arguments)
    except SystemExit as stop:
        return stop.code


@pytest.mark.parametrize("option", ["--seed=1", "--samples=6", "--set=dt=0.1"])
def test_building_takes_no_options_beyond_the_published_recipe(option):
    with pytest.raises(SystemExit):
        parser().parse_args(["build", "sqg", "--out", "data", option])


@pytest.mark.parametrize("arguments, reason", [(["build", "SQG", "--out", "data"], "invalid choice"),
                                               (["check", "no-such-folder"], "Traceback")])
def test_a_command_that_cannot_run_as_asked_exits_2_and_says_why(arguments, reason, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert exit_status(arguments) == 2
    assert reason in capsys.readouterr().err
