from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.dependency import (
    DependencyManager,
)


def test_dependency_coalesces_repeated_source_growth():
    manager = DependencyManager()
    calls = []
    manager.subscribe("derived", ("left", "right"), lambda: calls.append("run"))

    manager.notify_growth("left")
    manager.notify_growth("left")
    manager.notify_growth("right")

    assert manager.has_pending()
    manager.run_next()
    assert calls == ["run"]
    assert not manager.has_pending()


def test_dependency_keys_deduplicate_subscriptions():
    manager = DependencyManager()

    assert manager.subscribe("same", ("source",), lambda: None)
    assert not manager.subscribe("same", ("source",), lambda: None)
    assert len(manager) == 1


def test_dependency_subscribe_once_nonempty_fires_once_across_sources():
    manager = DependencyManager()
    calls = []

    assert manager.subscribe_once_nonempty("once", ("left", "right"), lambda: calls.append("fired"))
    assert not manager.subscribe_once_nonempty("once", ("left",), lambda: calls.append("dup"))
    assert len(manager) == 1

    manager.notify_growth("left")
    assert manager.has_pending()
    manager.run_next()
    assert calls == ["fired"]
    assert not manager.has_pending()
    assert len(manager) == 0

    # Subsequent growth on either source does not re-trigger the one-shot callback.
    manager.notify_growth("left")
    manager.notify_growth("right")
    assert not manager.has_pending()
    assert not manager.subscribe_once_nonempty("once", ("right",), lambda: calls.append("again"))


def test_dependency_subscribe_once_nonempty_already_nonempty():
    manager = DependencyManager()
    calls = []

    assert manager.subscribe_once_nonempty(
        "ready",
        ("src",),
        lambda: calls.append("ready"),
        already_nonempty=True,
    )
    assert manager.has_pending()
    manager.run_next()
    assert calls == ["ready"]
    assert len(manager) == 0

    manager.notify_growth("src")
    assert not manager.has_pending()


def test_dependency_add_sources_monitors_newly_attached_keys():
    manager = DependencyManager()
    calls = []

    manager.subscribe("chain", ("a",), lambda: calls.append("tick"))
    assert manager.add_sources("chain", ("a", "b"))
    assert not manager.add_sources("chain", ("b",))

    manager.notify_growth("b")
    assert manager.has_pending()
    manager.run_next()
    assert calls == ["tick"]

    assert manager.add_sources("chain", ("c",), schedule=True)
    assert manager.has_pending()
    manager.run_next()
    assert calls == ["tick", "tick"]
